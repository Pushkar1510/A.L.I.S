"""Reminder service: stores reminders and the user-facing state changes (edit, cancel, snooze, dismiss).

Delivery itself (pending -> delivering -> delivered/failed/missed) is done only by
`app.scheduler.scheduler.ReminderScheduler`; this service never marks anything delivered.

State rules:
- editable (title, time, description, task): pending, missed, failed. Changing the time puts
  the reminder back to pending with fresh delivery state.
- cancel: from pending, missed or failed.
- snooze: from pending, delivered, missed or failed; it moves the time, keeps
  `original_scheduled_at`, and resets the attempt counter.
- dismiss: from delivered, missed or failed (a reminder that has not gone off yet is cancelled,
  not dismissed).
- a reminder in "delivering" is being shown right now and can't be changed for that moment.
Every user change is recorded in `operations` for undo, in the same transaction.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.clock import Clock
from app.db.models import DEFAULT_OWNER, Reminder, ReminderDelivery, ReminderStatus, Task
from app.db.session import Database
from app.services import history
from app.services.errors import ConflictError, InvalidOperationError, NotFoundError
from app.services.matching import best_matches
from app.services.schemas import ReminderCreate, ReminderDeliveryOut, ReminderOut, ReminderUpdate, to_utc

logger = logging.getLogger(__name__)

EDITABLE = {ReminderStatus.PENDING, ReminderStatus.MISSED, ReminderStatus.FAILED}
CANCELLABLE = EDITABLE
SNOOZABLE = {ReminderStatus.PENDING, ReminderStatus.DELIVERED, ReminderStatus.MISSED, ReminderStatus.FAILED}
DISMISSABLE = {ReminderStatus.DELIVERED, ReminderStatus.MISSED, ReminderStatus.FAILED}
# "What have I missed?": never confirmed as delivered.
UNSEEN = [ReminderStatus.MISSED, ReminderStatus.FAILED]
MAX_SNOOZE_MINUTES = 7 * 24 * 60


class ReminderResult:
    def __init__(self, reminder: ReminderOut, operation_id: int | None, created: bool = True):
        self.reminder, self.operation_id, self.created = reminder, operation_id, created


def reset_delivery(rem: Reminder) -> None:
    """Schedule `rem` afresh at its scheduled_at."""
    rem.status = ReminderStatus.PENDING
    rem.next_attempt_at = rem.scheduled_at
    rem.attempts = 0
    rem.last_error = None
    rem.claimed_at = None
    rem.dismissed_at = None


class ReminderService:
    def __init__(self, db: Database, clock: Clock, default_timezone: str, owner_id: str = DEFAULT_OWNER):
        self.db, self.clock, self.tz, self.owner = db, clock, default_timezone, owner_id
        # Called after a committed change that may alter the schedule (the scheduler's wake()).
        self.on_change: Callable[[], None] | None = None

    def changed(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:  # the schedule is re-read periodically anyway
                logger.exception("Scheduler wake-up failed")

    def _get(self, s: Session, reminder_id: int) -> Reminder:
        rem = s.get(Reminder, reminder_id)
        if rem is None or rem.owner_id != self.owner:
            raise NotFoundError(f"No reminder with id {reminder_id}.")
        return rem

    def _check_task(self, s: Session, task_id: int | None) -> None:
        if task_id is None:
            return
        task = s.get(Task, task_id)
        if task is None or task.owner_id != self.owner:
            raise InvalidOperationError(f"No task with id {task_id}.")

    def _future_utc(self, when: datetime, tz: str) -> datetime:
        try:
            utc = to_utc(when, tz)
        except ValueError as exc:
            raise InvalidOperationError(str(exc)) from exc
        if utc <= self.clock():
            raise InvalidOperationError("That time is in the past; reminders must be scheduled in the future.")
        return utc

    @staticmethod
    def _busy(rem: Reminder) -> None:
        if rem.status == ReminderStatus.DELIVERING:
            raise ConflictError(f"“{rem.title}” is being delivered right now; try again in a moment.")

    # ------------------------------------------------------------------ queries

    def get(self, reminder_id: int) -> ReminderOut:
        with self.db.session() as s:
            return ReminderOut.model_validate(self._get(s, reminder_id))

    def list(
        self, *, upcoming_only: bool = False, status: list[ReminderStatus] | None = None,
        since: datetime | None = None, until: datetime | None = None, limit: int = 100, newest_first: bool = False,
    ) -> list[ReminderOut]:  # fmt: skip
        with self.db.session() as s:
            q = select(Reminder).where(Reminder.owner_id == self.owner)
            if upcoming_only:
                q = q.where(Reminder.status == ReminderStatus.PENDING, Reminder.scheduled_at >= self.clock())
            if status:
                q = q.where(Reminder.status.in_([x.value for x in status]))
            if since is not None:
                q = q.where(Reminder.scheduled_at >= since)
            if until is not None:
                q = q.where(Reminder.scheduled_at <= until)
            order = (Reminder.scheduled_at.desc(), Reminder.id.desc()) if newest_first else (Reminder.scheduled_at, Reminder.id)
            q = q.order_by(*order).limit(limit)
            return [ReminderOut.model_validate(r) for r in s.scalars(q)]

    def missed(self, limit: int = 100) -> list[ReminderOut]:
        """Reminders never confirmed as shown: missed (too late) or failed (notification errors)."""
        return self.list(status=UNSEEN, limit=limit, newest_first=True)

    def find(self, reference: str, pending_only: bool = True, statuses=None) -> list[ReminderOut]:
        with self.db.session() as s:
            q = select(Reminder).where(Reminder.owner_id == self.owner)
            if statuses:
                q = q.where(Reminder.status.in_([x.value for x in statuses]))
            elif pending_only:
                q = q.where(Reminder.status == ReminderStatus.PENDING)
            items = list(s.scalars(q))
            return [ReminderOut.model_validate(r) for r in best_matches(reference, items, lambda r: r.title)]

    def deliveries(self, reminder_id: int, limit: int = 100) -> list[ReminderDeliveryOut]:
        with self.db.session() as s:
            self._get(s, reminder_id)
            q = (
                select(ReminderDelivery).where(ReminderDelivery.reminder_id == reminder_id)
                .order_by(ReminderDelivery.id.desc()).limit(limit)
            )  # fmt: skip
            return [ReminderDeliveryOut.model_validate(d) for d in s.scalars(q)]

    # ------------------------------------------------------------------ commands

    def create(self, data: ReminderCreate, conversation_id: str | None = None) -> ReminderResult:
        tz = data.timezone or self.tz
        if data.request_id:
            with self.db.session() as s:
                existing = s.scalars(
                    select(Reminder).where(Reminder.owner_id == self.owner, Reminder.request_id == data.request_id)
                ).first()
                if existing is not None:
                    return ReminderResult(ReminderOut.model_validate(existing), None, created=False)
        scheduled = self._future_utc(data.scheduled_at, tz)
        try:
            with self.db.session() as s:
                self._check_task(s, data.task_id)
                now = self.clock()
                rem = Reminder(
                    owner_id=self.owner, title=data.title, description=data.description, scheduled_at=scheduled,
                    original_scheduled_at=scheduled, next_attempt_at=scheduled, attempts=0,
                    timezone=tz, task_id=data.task_id, request_id=data.request_id, created_at=now, updated_at=now,
                )  # fmt: skip
                s.add(rem)
                op = history.record(
                    s, owner_id=self.owner, entity=rem, entity_type="reminder", action="create",
                    before=None, conversation_id=conversation_id,
                )  # fmt: skip
                result = ReminderResult(ReminderOut.model_validate(rem), op.id)
        except Exception as exc:
            if data.request_id and isinstance(exc.__cause__, IntegrityError):
                return self.create(data, conversation_id)
            raise
        self.changed()
        return result

    def update(self, reminder_id: int, data: ReminderUpdate, conversation_id: str | None = None) -> ReminderResult:
        with self.db.session() as s:
            rem = self._get(s, reminder_id)
            self._busy(rem)
            reactivating = data.status == ReminderStatus.PENDING and rem.status != ReminderStatus.PENDING
            if rem.status not in EDITABLE and not reactivating:
                raise ConflictError(f"“{rem.title}” is {rem.status}; it can't be edited.")
            if data.status == ReminderStatus.CANCELLED and rem.status not in CANCELLABLE:
                raise ConflictError(f"“{rem.title}” is {rem.status}; it can't be cancelled.")
            before = history.snapshot(rem)
            changes = data.model_dump(exclude_unset=True)
            tz = changes.pop("timezone", None) or rem.timezone
            new_time = "scheduled_at" in changes
            if new_time:
                rem.scheduled_at = self._future_utc(changes.pop("scheduled_at"), tz)
            rem.timezone = tz
            if "task_id" in changes:
                self._check_task(s, changes["task_id"])
            if changes.get("status") == ReminderStatus.PENDING and rem.scheduled_at <= self.clock():
                raise InvalidOperationError("Can't reactivate a reminder whose time has passed; give a new time.")
            status = changes.pop("status", None)
            for key, value in changes.items():
                setattr(rem, key, value)
            if status == ReminderStatus.CANCELLED:
                rem.status, rem.next_attempt_at, rem.claimed_at = ReminderStatus.CANCELLED, None, None
            elif new_time or status == ReminderStatus.PENDING:
                reset_delivery(rem)
            rem.updated_at = self.clock()
            if history._same(before, history.snapshot(rem)):
                return ReminderResult(ReminderOut.model_validate(rem), None)
            action = "cancel" if rem.status == ReminderStatus.CANCELLED else "update"
            op = history.record(
                s, owner_id=self.owner, entity=rem, entity_type="reminder", action=action,
                before=before, conversation_id=conversation_id,
            )  # fmt: skip
            result = ReminderResult(ReminderOut.model_validate(rem), op.id)
        self.changed()
        return result

    def cancel(self, reminder_id: int, conversation_id: str | None = None) -> ReminderResult:
        current = self.get(reminder_id)
        if current.status == ReminderStatus.CANCELLED:
            raise ConflictError(f"“{current.title}” is already cancelled.")
        return self.update(reminder_id, ReminderUpdate(status=ReminderStatus.CANCELLED), conversation_id)

    def snooze(self, reminder_id: int, minutes: int, conversation_id: str | None = None) -> ReminderResult:
        if not 1 <= minutes <= MAX_SNOOZE_MINUTES:
            raise InvalidOperationError("Snooze for between 1 minute and 7 days.")
        with self.db.session() as s:
            rem = self._get(s, reminder_id)
            self._busy(rem)
            if rem.status not in SNOOZABLE:
                raise ConflictError(f"“{rem.title}” is {rem.status}; it can't be snoozed.")
            before = history.snapshot(rem)
            now = self.clock()
            if rem.original_scheduled_at is None:
                rem.original_scheduled_at = rem.scheduled_at
            rem.scheduled_at = now + timedelta(minutes=minutes)
            reset_delivery(rem)
            rem.updated_at = now
            op = history.record(
                s, owner_id=self.owner, entity=rem, entity_type="reminder", action="snooze",
                before=before, conversation_id=conversation_id,
            )  # fmt: skip
            result = ReminderResult(ReminderOut.model_validate(rem), op.id)
        self.changed()
        return result

    def dismiss(self, reminder_id: int, conversation_id: str | None = None) -> ReminderResult:
        with self.db.session() as s:
            rem = self._get(s, reminder_id)
            self._busy(rem)
            if rem.status == ReminderStatus.DISMISSED:
                raise ConflictError(f"“{rem.title}” is already dismissed.")
            if rem.status == ReminderStatus.PENDING:
                raise InvalidOperationError(f"“{rem.title}” hasn't gone off yet; cancel it instead if you don't need it.")
            if rem.status not in DISMISSABLE:
                raise ConflictError(f"“{rem.title}” is {rem.status}; it can't be dismissed.")
            before = history.snapshot(rem)
            now = self.clock()
            rem.status, rem.dismissed_at, rem.next_attempt_at, rem.updated_at = ReminderStatus.DISMISSED, now, None, now
            op = history.record(
                s, owner_id=self.owner, entity=rem, entity_type="reminder", action="dismiss",
                before=before, conversation_id=conversation_id,
            )  # fmt: skip
            result = ReminderResult(ReminderOut.model_validate(rem), op.id)
        self.changed()
        return result

    def delete(self, reminder_id: int, conversation_id: str | None = None) -> ReminderResult:
        with self.db.session() as s:
            result = self.delete_in(s, reminder_id, conversation_id)
        self.changed()
        return result

    def delete_in(self, s: Session, reminder_id: int, conversation_id: str | None = None) -> ReminderResult:
        """Delete inside the caller's transaction (the caller wakes the scheduler after commit)."""
        rem = self._get(s, reminder_id)
        self._busy(rem)
        before = history.snapshot(rem)
        out = ReminderOut.model_validate(rem)
        s.delete(rem)
        op = history.record(
            s, owner_id=self.owner, entity=rem, entity_type="reminder", action="delete",
            before=before, conversation_id=conversation_id,
        )  # fmt: skip
        return ReminderResult(out, op.id)
