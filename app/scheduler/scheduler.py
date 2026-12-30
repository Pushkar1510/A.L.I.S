"""Persistent reminder scheduler, running as one asyncio task inside the FastAPI process.

The SQLite `reminders` table is the only source of truth; the scheduler keeps no schedule of
its own. Each cycle it reads the database, so restarts, edits, cancellations and deletions
are picked up without any rebuild step: "rebuilding the schedule" is simply the first cycle.

One cycle (`run_once`):
1. Recover stale claims: a reminder left in `delivering` (process crashed or hung mid-delivery)
   longer than the lease is recorded as `interrupted` and retried (or `failed` after the
   maximum attempts). On startup every `delivering` row is stale, since only one process runs.
2. Expire: a reminder never attempted whose time passed more than the recovery window ago
   (ALIS was off or the scheduler disabled) becomes `missed`, with a history row. It is not shown.
3. Deliver every due reminder, one at a time:
   claim  -> one UPDATE ... WHERE id=? AND status='pending' AND next_attempt_at<=now
             (pending -> delivering, attempts+1). Only the caller whose UPDATE changed the row
             may notify, so overlapping cycles can never deliver the same reminder twice.
   notify -> notify-send, outside any transaction.
   record -> one transaction, fenced on (status='delivering', attempts=n): delivered, or back to
             pending with a backoff, or failed after the last attempt; plus a reminder_deliveries row.
   A reminder is marked delivered only when the notifier confirmed it.
Then it sleeps until the next due time, the reconciliation interval, or a wake-up from a
service change, whichever is first.

Not multi-process safe: run exactly one ALIS process (uvicorn, one worker) per database.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import func, select, update

from app.core.clock import Clock
from app.db.models import DeliveryOutcome, Reminder, ReminderDelivery, ReminderStatus
from app.db.session import Database
from app.scheduler.notifier import Notifier, NotifyResult

logger = logging.getLogger(__name__)


@dataclass
class SchedulerConfig:
    recovery_window: timedelta = timedelta(minutes=120)
    retry_interval: timedelta = timedelta(seconds=60)
    retry_max_interval: timedelta = timedelta(minutes=30)
    max_attempts: int = 5
    reconcile_interval: timedelta = timedelta(seconds=60)
    claim_lease: timedelta = timedelta(seconds=120)
    urgency: str = "normal"

    @classmethod
    def from_settings(cls, s) -> SchedulerConfig:
        return cls(
            recovery_window=timedelta(minutes=s.reminder_recovery_window_minutes),
            retry_interval=timedelta(seconds=s.reminder_retry_interval_seconds),
            retry_max_interval=timedelta(seconds=s.reminder_retry_max_interval_seconds),
            max_attempts=s.reminder_max_attempts,
            reconcile_interval=timedelta(seconds=s.scheduler_reconcile_seconds),
            claim_lease=timedelta(seconds=max(s.reminder_claim_lease_seconds, s.notification_timeout_seconds * 2)),
            urgency=s.notification_urgency,
        )


@dataclass(frozen=True)
class Claim:
    id: int
    title: str
    description: str | None
    scheduled_at: datetime
    timezone: str
    attempt: int
    claimed_at: datetime


@dataclass
class CycleReport:
    delivered: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)  # this attempt failed (may be retried)
    missed: list[int] = field(default_factory=list)
    interrupted: list[int] = field(default_factory=list)


class ReminderScheduler:
    def __init__(self, db: Database, clock: Clock, notifier: Notifier, config: SchedulerConfig | None = None) -> None:
        self.db, self.clock, self.notifier = db, clock, notifier
        self.config = config or SchedulerConfig()
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._cycle_lock = asyncio.Lock()  # one cycle at a time in this process
        self._stopping = False
        self._first_cycle = True
        self.started_at: datetime | None = None
        self.last_cycle_at: datetime | None = None
        self.last_error: str | None = None
        self.cycles = 0
        self.totals = CycleReport()

    # ------------------------------------------------------------------ lifecycle

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        if self.running:
            return
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._stopping = False
        self._first_cycle = True
        self.started_at = self.clock()
        ok, reason = self.notifier.availability()
        if not ok:
            logger.warning("Desktop notifications unavailable: %s Reminders will be retried, then marked failed.", reason)
        self._task = asyncio.create_task(self._run(), name="alis-reminder-scheduler")
        logger.info("Reminder scheduler started (notifier=%s).", self.notifier.name)

    async def stop(self, timeout: float = 15.0) -> None:
        """Stop after the current delivery finishes (a delivery is never abandoned half-recorded)."""
        if self._task is None:
            return
        self._stopping = True
        self.wake()
        try:
            await asyncio.wait_for(asyncio.shield(self._task), timeout)
        except TimeoutError:
            logger.warning("Scheduler did not stop within %ss; cancelling.", timeout)
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        finally:
            self._task = None
            logger.info("Reminder scheduler stopped.")

    def wake(self) -> None:
        """Re-read the schedule now. Safe to call from any thread (services run in a threadpool)."""
        loop, event = self._loop, self._wake
        if loop is None or event is None or loop.is_closed():
            return
        try:
            if _in_loop(loop):
                event.set()
            else:
                loop.call_soon_threadsafe(event.set)
        except RuntimeError:  # loop closed while shutting down
            pass

    async def _run(self) -> None:
        while not self._stopping:
            delay = self.config.reconcile_interval.total_seconds()
            try:
                await self.run_once()
                nxt = await asyncio.to_thread(self._next_attempt_at)
                if nxt is not None:
                    delay = min(delay, max(0.0, (nxt - self.clock()).total_seconds()))
            except Exception as exc:  # never let the loop die; the database may come back
                self.last_error = f"{type(exc).__name__}: {exc}"[:500]
                logger.exception("Scheduler cycle failed; retrying in %.0fs", delay)
            if self._stopping:
                break
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=max(delay, 0.05))
            except TimeoutError:
                pass

    # ------------------------------------------------------------------ one cycle

    async def run_once(self) -> CycleReport:
        async with self._cycle_lock:
            report = CycleReport()
            startup, self._first_cycle = self._first_cycle, False
            report.interrupted = await asyncio.to_thread(self._recover_stale, startup)
            report.missed = await asyncio.to_thread(self._expire_missed)
            while not self._stopping:
                claim = await asyncio.to_thread(self._claim_next)
                if claim is None:
                    break
                result = await self._notify(claim)
                ok = await asyncio.to_thread(self._finish, claim, result)
                (report.delivered if ok else report.failed).append(claim.id)
            self.cycles += 1
            self.last_cycle_at = self.clock()
            self.last_error = None
            for name in ("delivered", "failed", "missed", "interrupted"):
                getattr(self.totals, name).extend(getattr(report, name))
            return report

    async def _notify(self, c: Claim) -> NotifyResult:
        title, body = self._message(c)
        try:
            return await self.notifier.notify(title, body, self.config.urgency)
        except Exception as exc:  # a broken notifier must not break the scheduler
            logger.exception("Notifier raised for reminder %s", c.id)
            return NotifyResult(False, error=f"{type(exc).__name__}: {exc}"[:500])

    def _message(self, c: Claim) -> tuple[str, str]:
        local = c.scheduled_at.astimezone(ZoneInfo(c.timezone))
        when = f"{local:%H:%M}" if local.date() == self.clock().astimezone(local.tzinfo).date() else f"{local:%H:%M, %a %-d %b}"
        late = self.clock() - c.scheduled_at
        lines = [c.description] if c.description else []
        if late > timedelta(minutes=2):
            lines.append(f"Late: this was due at {when}.")
        else:
            lines.append(f"Reminder for {when}.")
        lines.append("Snooze or dismiss it by asking ALIS.")
        return c.title, "\n".join(lines)

    # ------------------------------------------------------------------ database steps (run in a worker thread)

    def _recover_stale(self, startup: bool) -> list[int]:
        now = self.clock()
        cutoff = now if startup else now - self.config.claim_lease
        out: list[int] = []
        with self.db.session() as s:
            stale = s.scalars(
                select(Reminder).where(Reminder.status == ReminderStatus.DELIVERING, Reminder.claimed_at <= cutoff)
            ).all()
            for rem in stale:
                s.add(ReminderDelivery(
                    reminder_id=rem.id, attempt=rem.attempts, outcome=DeliveryOutcome.INTERRUPTED,
                    error="ALIS stopped or hung during delivery; the outcome is unknown, so it will be retried.",
                    due_at=rem.scheduled_at, started_at=rem.claimed_at or now, finished_at=now,
                ))  # fmt: skip
                rem.last_error = "Delivery was interrupted."
                rem.claimed_at = None
                self._after_failure(rem, now)
                out.append(rem.id)
        if out:
            logger.warning("Recovered %d interrupted deliveries: %s", len(out), out)
        return out

    def _expire_missed(self) -> list[int]:
        now = self.clock()
        cutoff = now - self.config.recovery_window
        out: list[int] = []
        with self.db.session() as s:
            old = s.scalars(
                select(Reminder).where(
                    Reminder.status == ReminderStatus.PENDING, Reminder.attempts == 0, Reminder.scheduled_at < cutoff
                )
            ).all()
            for rem in old:
                rem.status, rem.next_attempt_at, rem.updated_at = ReminderStatus.MISSED, None, now
                rem.last_error = f"Not shown: more than {_minutes(self.config.recovery_window)} late when ALIS checked."
                s.add(ReminderDelivery(
                    reminder_id=rem.id, attempt=0, outcome=DeliveryOutcome.MISSED, error=rem.last_error,
                    due_at=rem.scheduled_at, started_at=now, finished_at=now,
                ))  # fmt: skip
                out.append(rem.id)
        if out:
            logger.info("Marked %d reminders as missed (older than the recovery window): %s", len(out), out)
        return out

    def _claim_next(self) -> Claim | None:
        now = self.clock()
        with self.db.session() as s:
            candidates = s.scalars(
                select(Reminder.id).where(Reminder.status == ReminderStatus.PENDING, Reminder.next_attempt_at <= now)
                .order_by(Reminder.next_attempt_at, Reminder.id).limit(5)
            ).all()  # fmt: skip
            for rid in candidates:
                res = s.execute(
                    update(Reminder)
                    .where(Reminder.id == rid, Reminder.status == ReminderStatus.PENDING, Reminder.next_attempt_at <= now)
                    .values(status=ReminderStatus.DELIVERING, claimed_at=now, attempts=Reminder.attempts + 1)
                    .execution_options(synchronize_session=False)
                )
                if res.rowcount == 1:
                    rem = s.get(Reminder, rid, populate_existing=True)
                    return Claim(rem.id, rem.title, rem.description, rem.scheduled_at, rem.timezone, rem.attempts, now)
        return None

    def _finish(self, c: Claim, result: NotifyResult) -> bool:
        now = self.clock()
        with self.db.session() as s:
            rem = s.get(Reminder, c.id)
            if rem is None:
                logger.warning("Reminder %s was deleted during delivery (notification ok=%s).", c.id, result.ok)
                return result.ok
            fenced = rem.status == ReminderStatus.DELIVERING and rem.attempts == c.attempt
            s.add(ReminderDelivery(
                reminder_id=c.id, attempt=c.attempt,
                outcome=DeliveryOutcome.DELIVERED if result.ok else DeliveryOutcome.FAILED,
                error=result.error, notification_id=result.notification_id,
                due_at=c.scheduled_at, started_at=c.claimed_at, finished_at=now,
            ))  # fmt: skip
            if not fenced:
                # Someone recovered or changed it meanwhile; their state wins, only history is added.
                logger.warning("Reminder %s changed during delivery; recorded attempt %s only.", c.id, c.attempt)
                return result.ok
            rem.claimed_at, rem.updated_at = None, now
            if result.ok:
                rem.status, rem.delivered_at, rem.next_attempt_at, rem.last_error = (
                    ReminderStatus.DELIVERED, now, None, None,
                )
                logger.info("Delivered reminder %s (notification id %s).", c.id, result.notification_id)
            else:
                rem.last_error = result.error or "Notification failed."
                logger.warning("Reminder %s attempt %s failed: %s", c.id, c.attempt, rem.last_error)
                self._after_failure(rem, now)
            return result.ok

    def _after_failure(self, rem: Reminder, now: datetime) -> None:
        if rem.attempts >= self.config.max_attempts:
            rem.status, rem.next_attempt_at = ReminderStatus.FAILED, None
            logger.error("Reminder %s failed after %s attempts; giving up: %s", rem.id, rem.attempts, rem.last_error)
        else:
            rem.status, rem.next_attempt_at = ReminderStatus.PENDING, now + self.backoff(rem.attempts)
        rem.updated_at = now

    def backoff(self, attempts: int) -> timedelta:
        """Delay before the next attempt after `attempts` failures: interval * 2^(n-1), capped."""
        base = self.config.retry_interval.total_seconds()
        return timedelta(seconds=min(base * 2 ** max(attempts - 1, 0), self.config.retry_max_interval.total_seconds()))

    def _next_attempt_at(self) -> datetime | None:
        with self.db.session() as s:
            return s.scalar(select(func.min(Reminder.next_attempt_at)).where(Reminder.status == ReminderStatus.PENDING))

    # ------------------------------------------------------------------ health

    def health(self) -> dict:
        ok, reason = self.notifier.availability()
        counts: dict[str, int] = {}
        next_due = None
        db_ok, db_error = True, None
        try:
            with self.db.session() as s:
                counts = dict(s.execute(select(Reminder.status, func.count()).group_by(Reminder.status)).all())
                next_due = s.scalar(
                    select(func.min(Reminder.next_attempt_at)).where(Reminder.status == ReminderStatus.PENDING)
                )
        except Exception as exc:
            db_ok, db_error = False, str(exc)[:300]
        return {
            "enabled": True,
            "running": self.running,
            "started_at": self.started_at,
            "last_cycle_at": self.last_cycle_at,
            "cycles": self.cycles,
            "last_error": self.last_error,
            "next_attempt_at": next_due,
            "database_ok": db_ok,
            "database_error": db_error,
            "notifier": {"name": self.notifier.name, "available": ok, "reason": reason},
            "reminders_by_status": counts,
            "config": {
                "recovery_window_minutes": _minutes(self.config.recovery_window, raw=True),
                "retry_interval_seconds": self.config.retry_interval.total_seconds(),
                "retry_max_interval_seconds": self.config.retry_max_interval.total_seconds(),
                "max_attempts": self.config.max_attempts,
                "reconcile_seconds": self.config.reconcile_interval.total_seconds(),
                "claim_lease_seconds": self.config.claim_lease.total_seconds(),
                "urgency": self.config.urgency,
            },
        }


def _minutes(td: timedelta, raw: bool = False):
    m = td.total_seconds() / 60
    if raw:
        return m
    return f"{m:g} minutes"


def _in_loop(loop: asyncio.AbstractEventLoop) -> bool:
    try:
        return asyncio.get_running_loop() is loop
    except RuntimeError:
        return False
