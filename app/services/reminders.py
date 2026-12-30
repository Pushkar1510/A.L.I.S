"""Reminder service. Stores and retrieves reminders; it does NOT deliver notifications.

A stored reminder with status "pending" has not been shown to anyone. Nothing in the
application sets "triggered" yet, because delivery does not exist.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.clock import Clock
from app.db.models import DEFAULT_OWNER, Reminder, ReminderStatus, Task
from app.db.session import Database
from app.services import history
from app.services.errors import ConflictError, InvalidOperationError, NotFoundError
from app.services.matching import best_matches
from app.services.schemas import ReminderCreate, ReminderOut, ReminderUpdate, to_utc


class ReminderResult:
    def __init__(self, reminder: ReminderOut, operation_id: int | None, created: bool = True):
        self.reminder, self.operation_id, self.created = reminder, operation_id, created


class ReminderService:
    def __init__(self, db: Database, clock: Clock, default_timezone: str, owner_id: str = DEFAULT_OWNER):
        self.db, self.clock, self.tz, self.owner = db, clock, default_timezone, owner_id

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

    # ------------------------------------------------------------------ queries

    def get(self, reminder_id: int) -> ReminderOut:
        with self.db.session() as s:
            return ReminderOut.model_validate(self._get(s, reminder_id))

    def list(
        self, *, upcoming_only: bool = False, status: list[ReminderStatus] | None = None,
        until: datetime | None = None, limit: int = 100,
    ) -> list[ReminderOut]:  # fmt: skip
        with self.db.session() as s:
            q = select(Reminder).where(Reminder.owner_id == self.owner)
            if upcoming_only:
                q = q.where(Reminder.status == ReminderStatus.PENDING, Reminder.scheduled_at >= self.clock())
            if status:
                q = q.where(Reminder.status.in_([x.value for x in status]))
            if until is not None:
                q = q.where(Reminder.scheduled_at <= until)
            q = q.order_by(Reminder.scheduled_at, Reminder.id).limit(limit)
            return [ReminderOut.model_validate(r) for r in s.scalars(q)]

    def find(self, reference: str, pending_only: bool = True) -> list[ReminderOut]:
        with self.db.session() as s:
            q = select(Reminder).where(Reminder.owner_id == self.owner)
            if pending_only:
                q = q.where(Reminder.status == ReminderStatus.PENDING)
            items = list(s.scalars(q))
            return [ReminderOut.model_validate(r) for r in best_matches(reference, items, lambda r: r.title)]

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
                    timezone=tz, task_id=data.task_id, request_id=data.request_id, created_at=now, updated_at=now,
                )  # fmt: skip
                s.add(rem)
                op = history.record(
                    s, owner_id=self.owner, entity=rem, entity_type="reminder", action="create",
                    before=None, conversation_id=conversation_id,
                )  # fmt: skip
                return ReminderResult(ReminderOut.model_validate(rem), op.id)
        except Exception as exc:
            if data.request_id and isinstance(exc.__cause__, IntegrityError):
                return self.create(data, conversation_id)
            raise

    def update(self, reminder_id: int, data: ReminderUpdate, conversation_id: str | None = None) -> ReminderResult:
        with self.db.session() as s:
            rem = self._get(s, reminder_id)
            if rem.status != ReminderStatus.PENDING and data.status != ReminderStatus.PENDING:
                raise ConflictError(f"“{rem.title}” is {rem.status}; it can't be edited.")
            before = history.snapshot(rem)
            changes = data.model_dump(exclude_unset=True)
            tz = changes.pop("timezone", None) or rem.timezone
            if "scheduled_at" in changes:
                rem.scheduled_at = self._future_utc(changes.pop("scheduled_at"), tz)
            rem.timezone = tz
            if "task_id" in changes:
                self._check_task(s, changes["task_id"])
            if changes.get("status") == ReminderStatus.PENDING and rem.scheduled_at <= self.clock():
                raise InvalidOperationError("Can't reactivate a reminder whose time has passed; give a new time.")
            for key, value in changes.items():
                setattr(rem, key, value)
            rem.updated_at = self.clock()
            if history._same(before, history.snapshot(rem)):
                return ReminderResult(ReminderOut.model_validate(rem), None)
            action = "cancel" if rem.status == ReminderStatus.CANCELLED else "update"
            op = history.record(
                s, owner_id=self.owner, entity=rem, entity_type="reminder", action=action,
                before=before, conversation_id=conversation_id,
            )  # fmt: skip
            return ReminderResult(ReminderOut.model_validate(rem), op.id)

    def cancel(self, reminder_id: int, conversation_id: str | None = None) -> ReminderResult:
        current = self.get(reminder_id)
        if current.status == ReminderStatus.CANCELLED:
            raise ConflictError(f"“{current.title}” is already cancelled.")
        return self.update(reminder_id, ReminderUpdate(status=ReminderStatus.CANCELLED), conversation_id)

    def delete(self, reminder_id: int, conversation_id: str | None = None) -> ReminderResult:
        with self.db.session() as s:
            rem = self._get(s, reminder_id)
            before = history.snapshot(rem)
            out = ReminderOut.model_validate(rem)
            s.delete(rem)
            op = history.record(
                s, owner_id=self.owner, entity=rem, entity_type="reminder", action="delete",
                before=before, conversation_id=conversation_id,
            )  # fmt: skip
            return ReminderResult(out, op.id)
