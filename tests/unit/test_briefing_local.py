"""Phase 10.1: briefing models, task and reminder selectors, and ranking. Database only; no Google,
no model. Read-only: the service never changes a task or reminder."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import func, select, update

from app.core.clock import fixed_clock
from app.db.models import (
    Operation,
    Reminder,
    ReminderStatus,
    Task,
    TaskPriority,
    TaskStatus,
)
from app.db.session import Database
from app.services import briefing as B
from app.services.briefing import BriefingItem, BriefingService, Kind, Source, Tier
from app.services.reminders import ReminderService
from app.services.schemas import ReminderCreate, ReminderOut, TaskCreate, TaskOut
from app.services.tasks import TaskService

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")
NOW = datetime(2027, 1, 4, 10, 0, tzinfo=IST)  # Monday 10:00 in Kolkata
TODAY = NOW.date()
_T0 = datetime(2027, 1, 1, tzinfo=UTC)


def task(id_, *, status=TaskStatus.PENDING, priority=TaskPriority.NORMAL, due_date=None, due_time=None, tz="Asia/Kolkata"):
    due_at = datetime.combine(due_date, due_time, ZoneInfo(tz)).astimezone(UTC) if due_date and due_time else None
    return TaskOut(id=id_, title=f"Task {id_}", description=None, status=status, priority=priority, due_date=due_date,
                   due_time=due_time, due_at=due_at, timezone=tz, created_at=_T0, updated_at=_T0, completed_at=None)  # fmt: skip


def reminder(id_, at: datetime, status=ReminderStatus.PENDING, tz="Asia/Kolkata"):
    return ReminderOut(id=id_, task_id=None, title=f"Reminder {id_}", description=None, scheduled_at=at.astimezone(UTC),
                       timezone=tz, status=status, created_at=_T0, updated_at=_T0)  # fmt: skip


def kinds(items):
    return {i.ref_id: i.kind for i in items}


# ---------------------------------------------------------------------------- task selectors


def test_task_selectors_and_sections():
    tasks = [
        task(1, due_date=TODAY - timedelta(days=1)),                              # date-only, yesterday: overdue
        task(2, due_date=TODAY, due_time=time(9, 0)),                             # timed, earlier today: overdue
        task(3, due_date=TODAY, due_time=time(17, 0)),                            # timed, later today: due today
        task(4, due_date=TODAY),                                                  # date-only today: due today
        task(5, due_date=TODAY + timedelta(days=1)),                              # tomorrow: not shown
        task(6, priority=TaskPriority.HIGH),                                      # undated high
        task(7, priority=TaskPriority.URGENT),                                    # undated urgent
        task(8),                                                                  # undated normal: not shown
        task(9, priority=TaskPriority.LOW),
        task(10, status=TaskStatus.IN_PROGRESS, due_date=TODAY - timedelta(days=3)),  # in progress counts
    ]  # fmt: skip
    got = kinds(B.select_tasks(tasks, NOW, IST))
    assert got == {"1": Kind.TASK_OVERDUE, "2": Kind.TASK_OVERDUE, "10": Kind.TASK_OVERDUE,
                   "3": Kind.TASK_DUE_TODAY, "4": Kind.TASK_DUE_TODAY,
                   "6": Kind.TASK_IMPORTANT_UNDATED, "7": Kind.TASK_IMPORTANT_UNDATED}  # fmt: skip


@pytest.mark.parametrize("status", [TaskStatus.COMPLETED, TaskStatus.CANCELLED])
def test_completed_and_cancelled_tasks_never_appear(status):
    tasks = [task(1, status=status, due_date=TODAY - timedelta(days=1), priority=TaskPriority.URGENT),
             task(2, status=status, due_date=TODAY), task(3, status=status, priority=TaskPriority.URGENT)]  # fmt: skip
    assert B.select_tasks(tasks, NOW, IST) == []


def test_timed_task_due_exactly_now_is_overdue_and_one_minute_later_is_today():
    assert B.classify_task(task(1, due_date=TODAY, due_time=time(10, 0)), NOW, IST) is Kind.TASK_OVERDUE
    assert B.classify_task(task(1, due_date=TODAY, due_time=time(10, 1)), NOW, IST) is Kind.TASK_DUE_TODAY


def test_timed_task_at_2359_is_today_and_midnight_is_not():
    assert B.classify_task(task(1, due_date=TODAY, due_time=time(23, 59)), NOW, IST) is Kind.TASK_DUE_TODAY
    assert B.classify_task(task(1, due_date=TODAY + timedelta(days=1), due_time=time(0, 0)), NOW, IST) is None


def test_date_only_task_is_not_overdue_until_its_day_ends():
    late = datetime(2027, 1, 4, 23, 59, 59, tzinfo=IST)
    assert B.classify_task(task(1, due_date=TODAY), late, IST) is Kind.TASK_DUE_TODAY
    assert B.classify_task(task(1, due_date=TODAY), late + timedelta(seconds=1), IST) is Kind.TASK_OVERDUE


def test_date_only_task_set_behind_is_judged_by_the_briefing_calendar():
    # 10:00 Monday in Kolkata is still 23:30 Sunday in New York; the briefing's calendar decides.
    sunday_ny = task(1, due_date=date(2027, 1, 3), tz="America/New_York")
    assert B.classify_task(sunday_ny, NOW, IST) is Kind.TASK_OVERDUE  # Sunday is before Monday (IST)
    monday_ny = task(2, due_date=TODAY, tz="America/New_York")
    assert B.classify_task(monday_ny, NOW, IST) is Kind.TASK_DUE_TODAY  # although it's Sunday there


def test_date_only_task_set_ahead_is_judged_by_the_briefing_calendar():
    # 22:00 Monday in Kolkata is already 05:30 Tuesday in Auckland.
    late_monday = datetime(2027, 1, 4, 22, 0, tzinfo=IST)
    tuesday_nz = task(1, due_date=date(2027, 1, 5), tz="Pacific/Auckland")
    assert B.classify_task(tuesday_nz, late_monday, IST) is None  # tomorrow in the briefing's calendar
    monday_nz = task(2, due_date=TODAY, tz="Pacific/Auckland")
    assert B.classify_task(monday_nz, late_monday, IST) is Kind.TASK_DUE_TODAY  # over in Auckland, not here


@pytest.mark.parametrize("tz", ["Asia/Kolkata", "America/New_York", "Pacific/Auckland"])
def test_date_only_boundary_is_the_briefing_midnight(tz):
    before = datetime(2027, 1, 4, 23, 59, 59, tzinfo=IST)
    after = datetime(2027, 1, 5, 0, 0, 0, tzinfo=IST)
    t = task(1, due_date=TODAY, tz=tz)
    assert B.classify_task(t, before, IST) is Kind.TASK_DUE_TODAY
    assert B.classify_task(t, after, IST) is Kind.TASK_OVERDUE
    tomorrow = task(2, due_date=TODAY + timedelta(days=1), tz=tz)
    assert B.classify_task(tomorrow, before, IST) is None
    assert B.classify_task(tomorrow, after, IST) is Kind.TASK_DUE_TODAY


@pytest.mark.parametrize("tz", ["Asia/Kolkata", "America/New_York", "Pacific/Auckland"])
def test_classification_and_ranking_share_the_briefing_day(tz):
    # A date-only task due today ranks at the end of today in the briefing's zone, whatever its zone:
    # after a timed task at 23:59 IST and before one at 00:00 IST tomorrow (which isn't listed).
    items = B.select_tasks([task(1, due_date=TODAY, tz=tz, priority=TaskPriority.HIGH),
                            task(2, due_date=TODAY, due_time=time(23, 59), priority=TaskPriority.HIGH)], NOW, IST)  # fmt: skip
    assert [i.kind for i in items] == [Kind.TASK_DUE_TODAY, Kind.TASK_DUE_TODAY]
    assert [i.id for i in B.rank(items, IST)] == ["task:2", "task:1"]
    assert B._time_key(next(i for i in items if i.id == "task:1"), IST) == (0, B.end_of_day(TODAY, IST).timestamp())


def test_timezone_label_only_when_zones_differ():
    by = {i.id: i for i in B.select_tasks([task(1, due_date=TODAY), task(2, due_date=TODAY, tz="America/New_York"),
                                           task(3, due_date=TODAY, due_time=time(5, 30), tz="America/New_York")], NOW, IST)}  # fmt: skip
    assert by["task:1"].labels == ["date only"]
    assert by["task:2"].labels == ["date only", "set in America/New_York"]
    assert by["task:3"].labels == []  # timed: an exact moment, shown in the briefing's zone
    assert by["task:2"].due_date == TODAY  # the task itself is unchanged


def test_timed_tasks_are_unaffected_by_the_date_only_rule():
    # Due 05:30 Monday New York = 16:00 Monday IST: due today. Due 22:00 Monday New York = 08:30 Tuesday IST: not.
    assert B.classify_task(task(1, due_date=TODAY, due_time=time(5, 30), tz="America/New_York"), NOW, IST) is Kind.TASK_DUE_TODAY
    assert B.classify_task(task(2, due_date=TODAY, due_time=time(22, 0), tz="America/New_York"), NOW, IST) is None
    # Due 23:00 Sunday New York = 09:30 Monday IST: already passed, so overdue.
    assert B.classify_task(task(3, due_date=date(2027, 1, 3), due_time=time(23, 0), tz="America/New_York"), NOW, IST) is Kind.TASK_OVERDUE


def test_timed_task_in_other_zone_is_judged_by_its_instant():
    # Due 22:00 New York on Monday = 08:30 Tuesday in Kolkata: not due "today" in the briefing's zone.
    t = task(1, due_date=TODAY, due_time=time(22, 0), tz="America/New_York")
    assert B.classify_task(t, NOW, IST) is None
    item = B.select_tasks([task(2, due_date=TODAY, due_time=time(5, 30), tz="America/New_York")], NOW, IST)[0]
    assert item.kind is Kind.TASK_DUE_TODAY and item.when == datetime(2027, 1, 4, 16, 0, tzinfo=IST)
    assert item.when.utcoffset() == timedelta(hours=5, minutes=30)  # shown in the briefing's zone


def test_dst_day_end_in_new_york():
    # 2027-03-14: New York springs forward (23-hour day). End of day is local midnight, not +24h.
    day = date(2027, 3, 14)
    assert B.end_of_day(day, NY) == datetime(2027, 3, 15, 0, 0, tzinfo=NY)
    now = datetime(2027, 3, 14, 23, 30, tzinfo=NY)
    assert B.classify_task(task(1, due_date=day, due_time=time(23, 45), tz="America/New_York"), now, NY) is Kind.TASK_DUE_TODAY
    assert B.classify_task(task(1, due_date=day + timedelta(days=1), due_time=time(0, 15), tz="America/New_York"), now, NY) is None


def test_task_items_have_stable_ids_and_labels():
    items = B.select_tasks([task(4, due_date=TODAY), task(3, due_date=TODAY, due_time=time(17, 0))], NOW, IST)
    by = {i.id: i for i in items}
    assert set(by) == {"task:3", "task:4"}
    assert by["task:4"].labels == ["date only"] and by["task:4"].due_date == TODAY and by["task:4"].when is None
    assert by["task:3"].labels == [] and by["task:3"].due_date is None and by["task:3"].source is Source.TASK


def test_duplicate_task_rows_appear_once():
    t = task(1, due_date=TODAY)
    assert [i.id for i in B.select_tasks([t, t], NOW, IST)] == ["task:1"]


@pytest.mark.parametrize(("kind", "priority", "tier"), [
    (Kind.TASK_OVERDUE, TaskPriority.URGENT, Tier.NOW),
    (Kind.TASK_OVERDUE, TaskPriority.HIGH, Tier.TODAY),
    (Kind.TASK_OVERDUE, TaskPriority.LOW, Tier.TODAY),
    (Kind.TASK_DUE_TODAY, TaskPriority.URGENT, Tier.TODAY),
    (Kind.TASK_DUE_TODAY, TaskPriority.HIGH, Tier.TODAY),
    (Kind.TASK_DUE_TODAY, TaskPriority.NORMAL, Tier.CONTEXT),
    (Kind.TASK_IMPORTANT_UNDATED, TaskPriority.URGENT, Tier.CONTEXT),
])  # fmt: skip
def test_task_tiers(kind, priority, tier):
    assert B.task_tier(kind, priority) is tier


# ---------------------------------------------------------------------------- reminder selectors


def test_reminder_selectors():
    rems = [
        reminder(1, NOW - timedelta(days=2), ReminderStatus.MISSED),
        reminder(2, NOW - timedelta(hours=1), ReminderStatus.FAILED),
        reminder(3, NOW - timedelta(days=8), ReminderStatus.MISSED),      # outside the 7-day window
        reminder(4, NOW + timedelta(hours=2)),                            # today
        reminder(5, datetime(2027, 1, 4, 23, 59, tzinfo=IST)),             # today, last minute
        reminder(6, datetime(2027, 1, 5, 0, 0, tzinfo=IST)),               # tomorrow: upcoming
        reminder(7, NOW + timedelta(days=8)),                              # beyond the upcoming window
        reminder(13, datetime(2027, 1, 11, 23, 59, tzinfo=IST)),           # last minute of day +7: upcoming
        reminder(8, NOW + timedelta(hours=1), ReminderStatus.DELIVERING),  # being delivered: still today
        reminder(9, NOW - timedelta(hours=1), ReminderStatus.DELIVERED),   # shown already: not listed
        reminder(10, NOW - timedelta(hours=1), ReminderStatus.DISMISSED),
        reminder(11, NOW + timedelta(hours=1), ReminderStatus.CANCELLED),
        reminder(12, NOW - timedelta(minutes=1)),                          # pending but past: not "today"
    ]  # fmt: skip
    got = kinds(B.select_reminders(rems, NOW, IST, 7))
    assert got == {"1": Kind.REMINDER_MISSED, "2": Kind.REMINDER_MISSED, "4": Kind.REMINDER_TODAY,
                   "5": Kind.REMINDER_TODAY, "8": Kind.REMINDER_TODAY, "6": Kind.REMINDER_UPCOMING,
                   "13": Kind.REMINDER_UPCOMING}  # fmt: skip


def test_missed_window_is_configurable_and_inclusive():
    r = reminder(1, NOW - timedelta(days=3), ReminderStatus.MISSED)
    assert B.classify_reminder(r, NOW, IST, 3) is Kind.REMINDER_MISSED
    assert B.classify_reminder(r, NOW + timedelta(seconds=1), IST, 3) is None
    assert B.classify_reminder(r, NOW, IST, 2) is None


def test_reminder_order_labels_and_local_times():
    rems = [reminder(1, NOW - timedelta(days=2), ReminderStatus.MISSED), reminder(2, NOW - timedelta(hours=1), ReminderStatus.FAILED),
            reminder(4, NOW + timedelta(hours=5)), reminder(3, NOW + timedelta(hours=2), tz="America/New_York")]  # fmt: skip
    items = B.select_reminders(rems, NOW, IST, 7)
    assert [i.id for i in items] == ["reminder:2", "reminder:1", "reminder:3", "reminder:4"]  # missed newest first
    assert items[0].labels == ["failed"] and items[1].labels == []
    assert all(i.when.utcoffset() == timedelta(hours=5, minutes=30) for i in items)  # stored UTC, shown in IST
    assert items[2].when == NOW + timedelta(hours=2)


def test_duplicate_reminder_rows_appear_once_in_one_section():
    r = reminder(1, NOW + timedelta(hours=1))
    items = B.select_reminders([r, r, r], NOW, IST, 7)
    assert [i.id for i in items] == ["reminder:1"] and items[0].kind is Kind.REMINDER_TODAY


def test_reminder_tiers():
    assert B.REMINDER_TIERS == {Kind.REMINDER_MISSED: Tier.NOW, Kind.REMINDER_TODAY: Tier.TODAY, Kind.REMINDER_UPCOMING: None}


# ---------------------------------------------------------------------------- ranking


def item(id_, tier, when=None, source=Source.TASK, kind=Kind.TASK_DUE_TODAY, due_date=None):
    s, ref = id_.split(":")
    return BriefingItem(id=id_, source=Source(s) if s in Source._value2member_map_ else source, kind=kind, ref_id=ref,
                        title=id_, when=when, due_date=due_date, tier=tier)  # fmt: skip


def test_rank_orders_by_tier_then_time_then_source_then_id():
    t = NOW + timedelta(hours=1)
    items = [
        item("task:20", Tier.TODAY, t),
        item("task:3", Tier.CONTEXT, None),
        item("reminder:9", Tier.NOW, t, kind=Kind.REMINDER_MISSED),
        item("task:11", Tier.NOW, t, kind=Kind.TASK_OVERDUE),
        item("task:2", Tier.NOW, t, kind=Kind.TASK_OVERDUE),
        item("task:5", Tier.NOW, NOW, kind=Kind.TASK_OVERDUE),
        item("task:1", Tier.NOW, None, kind=Kind.TASK_OVERDUE),   # no time: last within its tier
        item("task:7", Tier.TODAY, None, due_date=TODAY),         # date-only: end of its day
    ]  # fmt: skip
    got = [i.id for i in B.rank(items, IST)]
    assert got == ["task:5", "reminder:9", "task:2", "task:11", "task:1", "task:20", "task:7", "task:3"]
    assert [i.id for i in B.rank(list(reversed(items)), IST)] == got  # input order doesn't matter


def test_top_three_and_attention():
    items = [item(f"task:{n}", Tier.NOW if n < 3 else Tier.TODAY, NOW + timedelta(minutes=n)) for n in range(1, 7)]
    assert [i.id for i in B.priorities(items, IST)] == ["task:1", "task:2", "task:3"]
    assert [i.id for i in B.attention(items, IST)] == ["task:1", "task:2"]
    assert len(B.priorities(items[:2], IST)) == 2  # fewer than three is fine


def test_fyi_and_untiered_items_are_never_priorities():
    fyi = BriefingItem(id="email:t1", source=Source.EMAIL, kind=Kind.EMAIL_FYI, ref_id="t1", title="x", tier=Tier.NOW)
    upcoming = item("reminder:4", None, NOW + timedelta(days=1), kind=Kind.REMINDER_UPCOMING)
    ranked = B.rank([fyi, upcoming, item("task:1", Tier.CONTEXT)], IST)
    assert [i.id for i in ranked] == ["task:1"]
    assert B.attention([fyi], IST) == [] and B.priorities([fyi], IST) == []


def test_rank_drops_duplicate_ids():
    a = item("task:1", Tier.NOW, NOW)
    assert [i.id for i in B.rank([a, a.model_copy(), item("task:2", Tier.NOW, NOW)], IST)] == ["task:1", "task:2"]


def test_non_numeric_ref_ids_sort_stably():
    a = item("email:b", Tier.TODAY, NOW, kind=Kind.EMAIL_REPLY)
    b = item("email:a", Tier.TODAY, NOW, kind=Kind.EMAIL_REPLY)
    assert [i.id for i in B.rank([a, b], IST)] == ["email:a", "email:b"]


# ---------------------------------------------------------------------------- service on a real database


@pytest.fixture
def svc(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'b.db'}")
    db.migrate(backup=False)
    clock = fixed_clock(NOW)
    tasks, rems = TaskService(db, clock, "Asia/Kolkata"), ReminderService(db, clock, "Asia/Kolkata")
    settings = SimpleNamespace(timezone="Asia/Kolkata", briefing_missed_reminder_days=7)
    return SimpleNamespace(db=db, tasks=tasks, rems=rems, b=BriefingService(tasks, rems, clock, settings))


def counts(db):
    with db.session() as s:
        return tuple(s.scalar(select(func.count()).select_from(m)) for m in (Task, Reminder, Operation))


def test_build_local_end_to_end_and_read_only(svc):
    T = svc.tasks
    T.create(TaskCreate(title="Overdue urgent", priority=TaskPriority.URGENT, due_date=TODAY - timedelta(days=1)))
    T.create(TaskCreate(title="Due today high", priority=TaskPriority.HIGH, due_date=TODAY, due_time=time(15, 0)))
    T.create(TaskCreate(title="Undated urgent", priority=TaskPriority.URGENT))
    done = T.create(TaskCreate(title="Done", due_date=TODAY)).task
    T.complete(done.id)
    cancelled = T.create(TaskCreate(title="Cancelled", due_date=TODAY)).task
    T.cancel(cancelled.id)
    svc.rems.create(ReminderCreate(title="Call", scheduled_at=NOW + timedelta(hours=3)))
    missed = svc.rems.create(ReminderCreate(title="Missed", scheduled_at=NOW + timedelta(hours=4))).reminder
    with svc.db.session() as s:  # as the scheduler would mark it after the laptop was off
        s.execute(update(Reminder).where(Reminder.id == missed.id).values(
            status=ReminderStatus.MISSED, scheduled_at=(NOW - timedelta(days=1)).astimezone(UTC)))  # fmt: skip
    before = counts(svc.db)
    b = svc.b.build_local()
    assert counts(svc.db) == before  # nothing created, changed or logged as an operation
    assert b.date == TODAY and b.timezone == "Asia/Kolkata" and b.generated_at == NOW
    assert b.calendar.status == "disabled" and b.email.status == "disabled"  # not built in 10.1
    assert [i.title for i in b.tasks.items] == ["Overdue urgent", "Due today high", "Undated urgent"]
    assert [i.title for i in b.reminders.items] == ["Missed", "Call"]
    assert [i.title for i in b.attention] == ["Missed", "Overdue urgent"]
    # Tier 1 first; then tier 2 by time: the 13:00 reminder before the 15:00 task.
    assert [i.title for i in b.priorities] == ["Missed", "Overdue urgent", "Call"]
    assert b.summary_source == "none"
    B.DailyBriefing.model_validate_json(b.model_dump_json())  # the schema round-trips


def test_build_local_empty(svc):
    b = svc.b.build_local()
    assert b.tasks.status == b.reminders.status == "ok"
    assert b.tasks.items == b.reminders.items == b.priorities == b.attention == []
