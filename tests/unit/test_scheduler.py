"""Phase 5 scheduler: due times, delivery, retries, recovery, duplicates, snooze/dismiss, lifecycle.

Notifications are faked here (FakeNotifier); nothing reaches the real desktop.
"""

import asyncio
import threading
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select, text

from app.db.models import Reminder, ReminderDelivery, ReminderStatus
from app.db.session import Database, StorageError
from app.scheduler.notifier import NotifyResult
from app.scheduler.scheduler import ReminderScheduler, SchedulerConfig
from app.services.container import Services
from app.services.errors import ConflictError, InvalidOperationError
from app.services.schemas import ReminderCreate, ReminderUpdate

from .conftest import KOLKATA, NOW


class Clock:
    def __init__(self, t=NOW):
        self.now = t

    def __call__(self):
        return self.now

    def advance(self, **kw):
        self.now += timedelta(**kw)


class FakeNotifier:
    name = "fake"

    def __init__(self, outcomes=None, delay: float = 0.0, available: bool = True, raises: Exception | None = None):
        self.outcomes = list(outcomes or [])  # True/False per call; default success
        self.delay, self.available, self.raises = delay, available, raises
        self.sent: list[tuple[str, str, str]] = []
        self._n = 0

    def availability(self):
        return (True, None) if self.available else (False, "no session bus (test)")

    async def notify(self, title, body, urgency="normal"):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises:
            raise self.raises
        ok = self.outcomes.pop(0) if self.outcomes else True
        self.sent.append((title, body, urgency))
        self._n += 1
        return NotifyResult(True, notification_id=str(self._n)) if ok else NotifyResult(False, error="server said no")


@pytest.fixture
def db(_isolated_database):
    d = Database(_isolated_database)
    d.migrate()
    yield d
    d.dispose()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def svc(db, clock):
    return Services.build(db, clock, "Asia/Kolkata")


def make(db, clock, notifier=None, **cfg):
    return ReminderScheduler(db, clock, notifier or FakeNotifier(), SchedulerConfig(**cfg))


def add(svc, title="Check the deployment", minutes=30, **kw):
    when = (NOW + timedelta(minutes=minutes)).replace(tzinfo=None)
    return svc.reminders.create(ReminderCreate(title=title, scheduled_at=when, **kw)).reminder


def history(db, rid):
    with db.session() as s:
        return [(d.attempt, d.outcome) for d in s.scalars(select(ReminderDelivery).where(ReminderDelivery.reminder_id == rid).order_by(ReminderDelivery.id))]


# ------------------------------------------------------------------ due time and delivery


async def test_not_delivered_before_due_and_delivered_at_due(svc, db, clock):
    r = add(svc)
    n = FakeNotifier()
    sched = make(db, clock, n)
    clock.advance(minutes=29, seconds=59)
    assert (await sched.run_once()).delivered == []
    clock.advance(seconds=1)
    assert (await sched.run_once()).delivered == [r.id]
    got = svc.reminders.get(r.id)
    assert got.status == "delivered" and got.delivered_at == clock.now and got.attempts == 1
    assert n.sent[0][0] == "Check the deployment" and n.sent[0][2] == "normal"
    assert history(db, r.id) == [(1, "delivered")]
    assert svc.reminders.deliveries(r.id)[0].notification_id == "1"


async def test_delivered_once_only(svc, db, clock):
    add(svc)
    n = FakeNotifier()
    sched = make(db, clock, n)
    clock.advance(minutes=31)
    await sched.run_once()
    await sched.run_once()
    clock.advance(hours=1)
    await sched.run_once()
    assert len(n.sent) == 1


async def test_urgency_and_description_in_notification(svc, db, clock):
    add(svc, description="Look at the canary first")
    n = FakeNotifier()
    sched = make(db, clock, n, urgency="critical")
    clock.advance(minutes=30)
    await sched.run_once()
    title, body, urgency = n.sent[0]
    assert urgency == "critical" and "Look at the canary first" in body and "10:30" in body


async def test_timezone_of_reminder_respected(svc, db, clock):
    # 08:00 in New York on 30 Dec = 13:00 UTC = 18:30 in Kolkata.
    r = svc.reminders.create(ReminderCreate(title="NY call", scheduled_at=datetime(2026, 12, 30, 8), timezone="America/New_York")).reminder
    sched = make(db, clock)
    clock.now = datetime(2026, 12, 30, 18, 29, tzinfo=KOLKATA)
    assert (await sched.run_once()).delivered == []
    clock.now = datetime(2026, 12, 30, 18, 30, tzinfo=KOLKATA)
    assert (await sched.run_once()).delivered == [r.id]


async def test_dst_spring_forward_due_instant(svc, db, clock):
    # 14 March 2027, New York jumps 02:00 -> 03:00. 03:30 EDT = 07:30 UTC.
    clock.now = datetime(2027, 3, 13, 12, tzinfo=UTC)
    r = svc.reminders.create(ReminderCreate(title="After DST", scheduled_at=datetime(2027, 3, 14, 3, 30), timezone="America/New_York")).reminder
    assert r.scheduled_at == datetime(2027, 3, 14, 7, 30, tzinfo=UTC)
    sched = make(db, clock)
    clock.now = datetime(2027, 3, 14, 7, 29, 59, tzinfo=UTC)
    assert (await sched.run_once()).delivered == []
    clock.now = datetime(2027, 3, 14, 7, 30, tzinfo=UTC)
    assert (await sched.run_once()).delivered == [r.id]


async def test_dst_gap_time_rejected_not_scheduled(svc, clock):
    clock.now = datetime(2027, 3, 13, 12, tzinfo=UTC)
    with pytest.raises(InvalidOperationError, match="daylight-saving"):
        svc.reminders.create(ReminderCreate(title="Gap", scheduled_at=datetime(2027, 3, 14, 2, 30), timezone="America/New_York"))


# ------------------------------------------------------------------ failures and retries


async def test_failed_notification_is_never_marked_delivered(svc, db, clock):
    r = add(svc)
    sched = make(db, clock, FakeNotifier(outcomes=[False]), retry_interval=timedelta(seconds=60))
    clock.advance(minutes=30)
    report = await sched.run_once()
    assert report.delivered == [] and report.failed == [r.id]
    got = svc.reminders.get(r.id)
    assert got.status == "pending" and got.delivered_at is None
    assert got.attempts == 1 and got.last_error == "server said no"
    assert got.next_attempt_at == clock.now + timedelta(seconds=60)
    assert history(db, r.id) == [(1, "failed")]


async def test_retry_backoff_no_rapid_loop_then_failed(svc, db, clock):
    r = add(svc)
    n = FakeNotifier(outcomes=[False] * 10)
    sched = make(db, clock, n, retry_interval=timedelta(seconds=60), max_attempts=3)
    clock.advance(minutes=30)
    await sched.run_once()
    await sched.run_once()  # immediately again: must not retry yet
    assert len(n.sent) == 1
    clock.advance(seconds=59)
    await sched.run_once()
    assert len(n.sent) == 1
    clock.advance(seconds=1)
    await sched.run_once()  # attempt 2
    assert svc.reminders.get(r.id).next_attempt_at == clock.now + timedelta(seconds=120)  # doubled
    clock.advance(seconds=120)
    await sched.run_once()  # attempt 3 = last
    got = svc.reminders.get(r.id)
    assert len(n.sent) == 3 and got.status == "failed" and got.next_attempt_at is None
    clock.advance(hours=5)
    await sched.run_once()
    assert len(n.sent) == 3
    assert [x.id for x in svc.reminders.missed()] == [r.id]  # visible as not shown
    assert history(db, r.id) == [(1, "failed"), (2, "failed"), (3, "failed")]


def test_backoff_is_capped(db, clock):
    sched = make(db, clock, retry_interval=timedelta(seconds=60), retry_max_interval=timedelta(minutes=10))
    assert [sched.backoff(n).total_seconds() for n in (1, 2, 3, 4, 5, 10)] == [60, 120, 240, 480, 600, 600]


async def test_retry_succeeds_after_failure(svc, db, clock):
    r = add(svc)
    sched = make(db, clock, FakeNotifier(outcomes=[False, True]))
    clock.advance(minutes=30)
    await sched.run_once()
    clock.advance(minutes=1)
    await sched.run_once()
    got = svc.reminders.get(r.id)
    assert got.status == "delivered" and got.last_error is None and got.attempts == 2
    assert history(db, r.id) == [(1, "failed"), (2, "delivered")]


async def test_notifier_exception_is_a_failure_not_a_crash(svc, db, clock):
    r = add(svc)
    sched = make(db, clock, FakeNotifier(raises=RuntimeError("dbus exploded")))
    clock.advance(minutes=30)
    report = await sched.run_once()
    assert report.failed == [r.id]
    assert "dbus exploded" in svc.reminders.get(r.id).last_error


async def test_unavailable_notifier_records_reason(svc, db, clock):
    from app.scheduler.notifier import NotifySendNotifier

    r = add(svc)
    notifier = NotifySendNotifier(executable="definitely-not-installed-notify-send")
    sched = make(db, clock, notifier)
    clock.advance(minutes=30)
    await sched.run_once()
    got = svc.reminders.get(r.id)
    assert got.status == "pending" and "not installed" in got.last_error
    assert sched.health()["notifier"]["available"] is False


# ------------------------------------------------------------------ duplicates and concurrency


async def test_overlapping_cycles_deliver_once(svc, db, clock):
    add(svc)
    n = FakeNotifier(delay=0.05)
    sched = make(db, clock, n)
    clock.advance(minutes=30)
    await asyncio.gather(sched.run_once(), sched.run_once(), sched.run_once())
    assert len(n.sent) == 1


async def test_two_scheduler_instances_cannot_double_deliver(svc, db, clock, _isolated_database):
    """Not a supported deployment, but the atomic claim still prevents a duplicate."""
    r = add(svc)
    n1, n2 = FakeNotifier(delay=0.05), FakeNotifier(delay=0.05)
    other_db = Database(_isolated_database)
    try:
        a, b = make(db, clock, n1), make(other_db, clock, n2)
        a._first_cycle = b._first_cycle = False  # skip startup recovery: both are "running"
        clock.advance(minutes=30)
        await asyncio.gather(a.run_once(), b.run_once())
    finally:
        other_db.dispose()
    assert len(n1.sent) + len(n2.sent) == 1
    assert history(db, r.id) == [(1, "delivered")]


def test_concurrent_claims_from_threads_only_one_wins(svc, db, clock):
    for i in range(5):
        add(svc, title=f"R{i}")
    clock.advance(minutes=30)
    sched = make(db, clock)
    claims, barrier = [], threading.Barrier(8)

    def worker():
        barrier.wait()
        while (c := sched._claim_next()) is not None:
            claims.append(c.id)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(claims) == sorted(set(claims)) and len(claims) == 5


# ------------------------------------------------------------------ restart, recovery, missed


async def test_schedule_rebuilt_after_restart(svc, db, clock, _isolated_database):
    r = add(svc)
    first = make(db, clock)
    await first.start()
    await first.stop()
    db.dispose()
    # "Restart": a new database handle and a new scheduler see the same stored reminder.
    db2 = Database(_isolated_database)
    try:
        n = FakeNotifier()
        second = make(db2, clock, n)
        clock.advance(minutes=30)
        assert (await second.run_once()).delivered == [r.id]
    finally:
        db2.dispose()


async def test_recent_missed_delivered_right_after_startup(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=30 + 45)  # ALIS was off; 45 minutes late, window 120
    n = FakeNotifier()
    sched = make(db, clock, n, recovery_window=timedelta(minutes=120))
    assert (await sched.run_once()).delivered == [r.id]
    assert "Late: this was due at 10:30" in n.sent[0][1]


async def test_old_missed_marked_missed_not_shown(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=30, hours=3)
    n = FakeNotifier()
    report = await make(db, clock, n, recovery_window=timedelta(minutes=120)).run_once()
    assert report.missed == [r.id] and n.sent == []
    got = svc.reminders.get(r.id)
    assert got.status == "missed" and "120 minutes late" in got.last_error
    assert history(db, r.id) == [(0, "missed")]
    assert [x.id for x in svc.reminders.missed()] == [r.id]


async def test_recovery_window_is_configurable(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=40)
    report = await make(db, clock, recovery_window=timedelta(minutes=5)).run_once()
    assert report.missed == [r.id]


async def test_cancelled_and_dismissed_never_delivered_on_recovery(svc, db, clock):
    a, b = add(svc, title="A"), add(svc, title="B", minutes=31)
    svc.reminders.cancel(a.id)
    n = FakeNotifier()
    sched = make(db, clock, n)
    clock.advance(minutes=31)
    await sched.run_once()
    svc.reminders.dismiss(b.id)
    clock.advance(minutes=30)
    await make(db, clock, n).run_once()  # "restart"
    assert [t for t, _, _ in n.sent] == ["B"]
    assert svc.reminders.get(a.id).status == "cancelled" and svc.reminders.get(b.id).status == "dismissed"


async def test_interrupted_delivery_recovered_on_startup(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=30)
    crashed = make(db, clock)
    assert crashed._claim_next().id == r.id  # claimed, then the process "died" before notifying
    assert svc.reminders.get(r.id).status == "delivering"
    n = FakeNotifier()
    report = await make(db, clock, n).run_once()
    assert report.interrupted == [r.id]
    # Backoff after the interrupted attempt; delivered on the next try.
    clock.advance(minutes=1)
    await make(db, clock, n).run_once()
    assert svc.reminders.get(r.id).status == "delivered"
    assert history(db, r.id) == [(1, "interrupted"), (2, "delivered")]


async def test_stale_claim_recovered_after_lease_while_running(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=30)
    sched = make(db, clock, claim_lease=timedelta(seconds=120))
    sched._first_cycle = False
    sched._claim_next()  # stuck
    clock.advance(seconds=60)
    assert (await sched.run_once()).interrupted == []  # still within the lease
    clock.advance(seconds=61)
    assert (await sched.run_once()).interrupted == [r.id]


async def test_late_finish_after_recovery_does_not_overwrite(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=30)
    sched = make(db, clock, claim_lease=timedelta(seconds=10))
    claim = sched._claim_next()
    clock.advance(seconds=11)
    sched._recover_stale(False)  # lease expired: back to pending with a retry time
    assert sched._finish(claim, NotifyResult(True, "9")) is True  # the hung notify finally returned
    got = svc.reminders.get(r.id)
    assert got.status == "pending"  # recovery's state wins; only history is added
    assert history(db, r.id) == [(1, "interrupted"), (1, "delivered")]


# ------------------------------------------------------------------ create / edit / cancel / delete


async def test_edit_time_moves_delivery(svc, db, clock):
    r = add(svc)
    svc.reminders.update(r.id, ReminderUpdate(scheduled_at=(NOW + timedelta(hours=2)).replace(tzinfo=None)))
    sched = make(db, clock)
    clock.advance(minutes=31)
    assert (await sched.run_once()).delivered == []
    clock.advance(hours=2)
    assert (await sched.run_once()).delivered == [r.id]


async def test_cancel_and_delete_prevent_delivery(svc, db, clock):
    a, b = add(svc, title="A"), add(svc, title="B")
    svc.reminders.cancel(a.id)
    svc.reminders.delete(b.id)
    n = FakeNotifier()
    clock.advance(hours=1)
    await make(db, clock, n).run_once()
    assert n.sent == []


async def test_reminder_cannot_change_while_delivering(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=30)
    make(db, clock)._claim_next()
    for action in (lambda: svc.reminders.cancel(r.id), lambda: svc.reminders.snooze(r.id, 5),
                   lambda: svc.reminders.delete(r.id), lambda: svc.reminders.update(r.id, ReminderUpdate(title="x"))):
        with pytest.raises(ConflictError, match="being delivered"):
            action()


async def test_failed_reminder_can_be_rescheduled(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=30)
    await make(db, clock, FakeNotifier(outcomes=[False]), max_attempts=1).run_once()
    assert svc.reminders.get(r.id).status == "failed"
    out = svc.reminders.update(r.id, ReminderUpdate(scheduled_at=(clock.now + timedelta(minutes=5)).replace(tzinfo=None))).reminder
    assert out.status == "pending" and out.attempts == 0 and out.last_error is None


async def test_create_wakes_scheduler(svc):
    calls = []
    svc.reminders.on_change = lambda: calls.append(1)
    r = add(svc)
    svc.reminders.snooze(r.id, 5)
    svc.reminders.cancel(r.id)
    svc.tasks.undo_last(None)
    assert len(calls) == 4


# ------------------------------------------------------------------ snooze and dismiss


async def delivered(svc, db, clock, **kw):
    r = add(svc, **kw)
    clock.advance(minutes=30)
    await make(db, clock).run_once()
    return r


async def test_snooze_after_delivery(svc, db, clock):
    r = await delivered(svc, db, clock)
    out = svc.reminders.snooze(r.id, 15)
    assert out.operation_id
    got = out.reminder
    assert got.status == "pending" and got.scheduled_at == clock.now + timedelta(minutes=15)
    assert got.original_scheduled_at == r.scheduled_at and got.attempts == 0
    n = FakeNotifier()
    clock.advance(minutes=14)
    await make(db, clock, n).run_once()
    assert n.sent == []
    clock.advance(minutes=1)
    await make(db, clock, n).run_once()
    assert len(n.sent) == 1 and svc.reminders.get(r.id).status == "delivered"


@pytest.mark.parametrize("minutes", [5, 15, 30, 90])
async def test_snooze_durations(svc, db, clock, minutes):
    r = await delivered(svc, db, clock)
    assert svc.reminders.snooze(r.id, minutes).reminder.scheduled_at == clock.now + timedelta(minutes=minutes)


async def test_snooze_validation(svc, db, clock):
    r = await delivered(svc, db, clock)
    for bad in (0, -5, 7 * 24 * 60 + 1):
        with pytest.raises(InvalidOperationError):
            svc.reminders.snooze(r.id, bad)
    svc.reminders.dismiss(r.id)
    with pytest.raises(ConflictError):
        svc.reminders.snooze(r.id, 5)


async def test_snooze_missed_and_pending(svc, db, clock):
    pending = add(svc, title="P", minutes=60)
    assert svc.reminders.snooze(pending.id, 30).reminder.scheduled_at == clock.now + timedelta(minutes=30)
    m = add(svc, title="M")
    clock.advance(hours=4)
    await make(db, clock).run_once()
    assert svc.reminders.get(m.id).status == "missed"
    assert svc.reminders.snooze(m.id, 5).reminder.status == "pending"


async def test_dismiss_rules(svc, db, clock):
    r = await delivered(svc, db, clock)
    out = svc.reminders.dismiss(r.id).reminder
    assert out.status == "dismissed" and out.dismissed_at == clock.now
    with pytest.raises(ConflictError, match="already dismissed"):
        svc.reminders.dismiss(r.id)
    p = add(svc, title="Later", minutes=300)
    with pytest.raises(InvalidOperationError, match="hasn't gone off"):
        svc.reminders.dismiss(p.id)


async def test_undo_snooze_and_dismiss_restore_history(svc, db, clock):
    r = await delivered(svc, db, clock)
    svc.reminders.snooze(r.id, 15)
    svc.tasks.undo_last(None)
    back = svc.reminders.get(r.id)
    assert back.status == "delivered" and back.scheduled_at == r.scheduled_at
    svc.reminders.dismiss(r.id)
    svc.tasks.undo_last(None)
    assert svc.reminders.get(r.id).status == "delivered"
    assert history(db, r.id) == [(1, "delivered")]  # delivery history untouched by undo


async def test_undo_create_refused_after_delivery(svc, db, clock):
    r = await delivered(svc, db, clock)
    with pytest.raises(ConflictError, match="changed since"):
        svc.tasks.undo_last(None)
    assert svc.reminders.get(r.id).status == "delivered"


async def test_undo_cancel_reschedules(svc, db, clock):
    r = add(svc)
    svc.reminders.cancel(r.id)
    svc.tasks.undo_last(None)
    clock.advance(minutes=30)
    assert (await make(db, clock).run_once()).delivered == [r.id]


# ------------------------------------------------------------------ database failures and lifecycle


async def test_database_failure_does_not_kill_scheduler(svc, db, clock, monkeypatch):
    r = add(svc)
    sched = make(db, clock, reconcile_interval=timedelta(seconds=0.05))
    real = db.session
    broken = {"on": True}

    def flaky():
        if broken["on"]:
            raise StorageError("database is locked")
        return real()

    monkeypatch.setattr(db, "session", flaky)
    clock.advance(minutes=30)
    await sched.start()
    try:
        for _ in range(50):
            await asyncio.sleep(0.02)
            if sched.last_error:
                break
        assert "database is locked" in sched.last_error and sched.running
        assert sched.health()["database_ok"] is False
        broken["on"] = False
        for _ in range(100):
            await asyncio.sleep(0.02)
            if svc.reminders.get(r.id).status == "delivered":
                break
        assert svc.reminders.get(r.id).status == "delivered"
    finally:
        await sched.stop()


async def test_failed_record_after_notify_leaves_claim_for_recovery(svc, db, clock, monkeypatch):
    """If recording the result fails, the reminder stays 'delivering' and is recovered as interrupted."""
    r = add(svc)
    clock.advance(minutes=30)
    sched = make(db, clock)
    sched._first_cycle = False

    def boom(*a):
        raise StorageError("disk full")

    monkeypatch.setattr(sched, "_finish", boom)
    with pytest.raises(StorageError):
        await sched.run_once()
    assert svc.reminders.get(r.id).status == "delivering"
    monkeypatch.undo()
    assert (await make(db, clock).run_once()).interrupted == [r.id]


def _real_clock():
    return datetime.now(UTC)


def add_soon(svc, title, seconds=0.3):
    when = datetime.now(UTC) + timedelta(seconds=seconds)
    return svc.reminders.create(ReminderCreate(title=title, scheduled_at=when)).reminder


async def wait_for(cond, timeout=3.0):
    for _ in range(int(timeout / 0.01)):
        if cond():
            return True
        await asyncio.sleep(0.01)
    return cond()


async def test_start_wake_stop(db):
    """Real clock: the create wakes the sleeping scheduler, which then sleeps exactly until due."""
    svc = Services.build(db, _real_clock, "Asia/Kolkata")
    n = FakeNotifier()
    sched = make(db, _real_clock, n, reconcile_interval=timedelta(seconds=30))
    svc.reminders.on_change = sched.wake
    await sched.start()
    assert sched.running
    await asyncio.sleep(0.05)  # first cycle done; now sleeping up to 30 s
    r = add_soon(svc, "Soon")
    assert await wait_for(lambda: n.sent)
    assert [t for t, _, _ in n.sent] == [r.title]
    await sched.stop()
    assert not sched.running
    sched.wake()  # harmless after stop


async def test_wake_from_worker_thread(db):
    svc = Services.build(db, _real_clock, "Asia/Kolkata")
    n = FakeNotifier()
    sched = make(db, _real_clock, n, reconcile_interval=timedelta(seconds=30))
    svc.reminders.on_change = sched.wake
    await sched.start()
    try:
        await asyncio.sleep(0.05)
        await asyncio.to_thread(add_soon, svc, "From a thread", 0.1)  # like a sync FastAPI route
        assert await wait_for(lambda: n.sent)
        assert n.sent[0][0] == "From a thread"
    finally:
        await sched.stop()


async def test_stop_waits_for_inflight_delivery(svc, db, clock):
    r = add(svc)
    clock.advance(minutes=30)
    n = FakeNotifier(delay=0.2)
    sched = make(db, clock, n)
    await sched.start()
    await asyncio.sleep(0.05)  # delivery in progress
    await sched.stop()
    assert svc.reminders.get(r.id).status == "delivered"


async def test_health_report(svc, db, clock):
    add(svc)
    sched = make(db, clock)
    h = sched.health()
    assert h["enabled"] and not h["running"] and h["notifier"]["available"]
    assert h["reminders_by_status"] == {"pending": 1}
    assert h["next_attempt_at"] == NOW + timedelta(minutes=30)
    assert h["config"]["recovery_window_minutes"] == 120


def test_check_constraint_rejects_unknown_status(db, svc):
    r = add(svc)
    from sqlalchemy.exc import IntegrityError

    with pytest.raises((IntegrityError, StorageError)):
        with db.session() as s:
            s.execute(text("UPDATE reminders SET status='triggered' WHERE id=:i"), {"i": r.id})
