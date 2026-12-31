"""Phase 10.4: the unified briefing (calendar, Gmail, tasks, reminders) built in one read-only pass."""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import func, inspect, select

from app.db.models import Operation, Reminder, Task
from app.services import briefing as briefing_mod
from app.services.briefing import BriefingService, Kind, Source, Tier, rank
from app.services.schemas import ReminderCreate, TaskCreate
from tests.unit.fake_google import all_day, gmail_message, timed
from tests.unit.test_gmail_integration import (  # noqa: F401  (fixtures)
    _flow,
    clock,
    connect_both,
    env,
    google,
    tokens,
)
from tests.unit.test_google_integration import NOW, PERSONAL, WORK, make_client

IST = ZoneInfo("Asia/Kolkata")
NOW_IST = NOW.astimezone(IST)  # Wednesday 30 December 2026, 09:30
TODAY = NOW_IST.date()
H, D = timedelta(hours=1), timedelta(days=1)
ME = f"Me <{WORK}>"


def T(hm, day=30, off="+05:30"):
    return f"2026-12-{day:02d}T{hm}:00{off}"


def service(c):
    st = c.app.state
    return BriefingService(st.services.tasks, st.services.reminders, st.calendar.clock, st.calendar.settings,
                           st.calendar, st.gmail)  # fmt: skip


def build(c):
    return c.portal.call(service(c).build)


def add_local(c):
    st = c.app.state.services
    st.tasks.create(TaskCreate(title="Overdue urgent", priority="urgent", due_date=TODAY, due_time=time(9, 0)))
    st.tasks.create(TaskCreate(title="Report", priority="high", due_date=TODAY))  # date only
    st.tasks.create(TaskCreate(title="NY call prep", priority="high", due_date=TODAY, due_time=time(1, 0),
                               timezone="America/New_York"))  # 11:30 IST  # fmt: skip
    st.reminders.create(ReminderCreate(title="Pay rent", scheduled_at=NOW + 2 * H))


def statuses(b):
    return {x.source.value: (x.status, x.reason) for x in b.sources}


def counts(c):
    with c.app.state.services.db.session() as s:
        return tuple(s.scalar(select(func.count()).select_from(m)) for m in (Task, Reminder, Operation))


@pytest.fixture
def allow_personal(monkeypatch):
    monkeypatch.setenv("ALIS_GOOGLE_ALLOWED_LABELS", '["work", "personal"]')
    from app.core.config import get_settings

    get_settings.cache_clear()


# ------------------------------------------------------------------ everything succeeds


def test_all_four_sources(env, google, clock, tokens):
    google.mailboxes[WORK].append(gmail_message("old", "t-old", ME, "Vendor <v@supplier.example>", "Quote",
                                                "Could you send the revised quote?", NOW - 10 * D, labels=("SENT",)))  # fmt: skip
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        add_local(c)
        db = c.app.state.services.db
        tables, before = set(inspect(db.engine).get_table_names()), counts(c)
        b = build(c)
        assert counts(c) == before and set(inspect(db.engine).get_table_names()) == tables
    assert b.complete and b.timezone == "Asia/Kolkata" and b.date == TODAY
    assert b.generated_at == NOW_IST and b.generated_at.utcoffset() == timedelta(hours=5, minutes=30)
    assert statuses(b) == {s: ("ok", None) for s in ("calendar", "reminder", "task", "email")}
    by = {x.source: x for x in b.sources}
    assert by[Source.TASK].items == 3 and by[Source.REMINDER].items == 1 and by[Source.EMAIL].items >= 5
    assert sum(x.ranked for x in b.sources) == len(rank(b.tasks.items + b.reminders.items + b.calendar.items + b.email.items, IST))
    # Waiting: 30-day look-back finds a 10-day-old question; the 7-day threshold makes it overdue.
    old = next(i for i in b.email.items if i.ref_id == "t-old")
    assert old.kind is Kind.EMAIL_WAITING and old.email.waiting_overdue and old.tier is Tier.CONTEXT
    assert google.writes() == [] and not google.sent and not any(google.drafts.values())


def test_priorities_and_attention(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        add_local(c)
        b = build(c)
    # Tier 1, by time: urgent email at 08:30, overdue urgent task at 09:00, stand-up at 10:00, ...
    assert [i.title for i in b.priorities] == ["Server down", "Overdue urgent", "Stand-up"]
    assert all(i.tier is Tier.NOW for i in b.attention)
    assert [i.id for i in b.priorities] == [i.id for i in b.attention][:3]
    ranked = rank(b.tasks.items + b.reminders.items + b.calendar.items + b.email.items, IST)
    assert b.attention == [i for i in ranked if i.tier is Tier.NOW]
    assert all(i.kind is not Kind.EMAIL_FYI for i in ranked)


def test_times_in_briefing_zone_and_date_semantics(allow_personal, env, google, clock, tokens):
    google.calendars[PERSONAL]["events"] = [
        timed("lon", "London sync", "2026-12-30T08:00:00+00:00", "2026-12-30T09:00:00+00:00"),  # 13:30 IST
        all_day("hol", "Holiday", "2026-12-31", "2027-01-01"),
    ]
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        _flow(c, google, PERSONAL, "personal")
        add_local(c)
        b = build(c)
    lon = next(i for i in b.calendar.items if i.ref_id == "personal:lon")
    assert lon.when == datetime(2026, 12, 30, 13, 30, tzinfo=IST) and lon.when.utcoffset() == timedelta(hours=5, minutes=30)
    hol = next(i for i in b.calendar.items if i.ref_id == "personal:hol")
    assert (hol.kind, hol.when, hol.calendar.start_date, hol.calendar.end_date) == (
        Kind.MEETING_ALL_DAY, None, date(2026, 12, 31), date(2026, 12, 31))  # fmt: skip
    tasks = {i.title: i for i in b.tasks.items}
    assert tasks["Report"].when is None and tasks["Report"].due_date == TODAY and "date only" in tasks["Report"].labels
    assert tasks["NY call prep"].when == datetime(2026, 12, 30, 11, 30, tzinfo=IST)
    assert tasks["NY call prep"].labels == []  # a timed task is an instant: no zone label needed
    for sec in (b.calendar, b.email, b.tasks, b.reminders):
        for i in sec.items:
            assert i.when is None or i.when.utcoffset() == timedelta(hours=5, minutes=30), i.id


# ------------------------------------------------------------------ failures


def fail_tasks(c, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("database is locked at /secret/path")

    monkeypatch.setattr(c.app.state.services.tasks, "list", boom)


def fail_reminders(c, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk I/O error")

    monkeypatch.setattr(c.app.state.services.reminders, "list", boom)


@pytest.mark.parametrize("broken", ["calendar", "email", "task", "reminder"])
def test_each_source_failing_alone(env, google, clock, tokens, monkeypatch, broken):
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        add_local(c)
        if broken == "calendar":
            google.fail_calendar[WORK] = httpx.Response(500, json={"error": {"code": 500, "message": f"secret {WORK}"}})
        elif broken == "email":
            google.fail_gmail[WORK] = httpx.Response(500, json={"error": {"code": 500, "message": f"secret {WORK}"}})
        elif broken == "task":
            fail_tasks(c, monkeypatch)
        else:
            fail_reminders(c, monkeypatch)
        b = build(c)
    st = statuses(b)
    expected_reason = "all_accounts_unavailable" if broken == "calendar" else ("unavailable" if broken == "email" else "error")
    assert st.pop(broken) == ("unavailable", expected_reason)
    assert all(v == ("ok", None) for v in st.values()), st
    assert not b.complete
    sec = {"calendar": b.calendar, "email": b.email, "task": b.tasks, "reminder": b.reminders}
    assert sec.pop(broken).items == []
    assert all(s.items for s in sec.values())  # the others kept their data
    assert all(i.source != broken for i in b.priorities + b.attention)
    out = b.model_dump_json()
    assert "secret" not in out and WORK not in out and "disk I/O" not in out


def test_several_sources_failing_together(env, google, clock, tokens, monkeypatch):
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        add_local(c)
        google.fail_calendar[WORK] = httpx.Response(503, json={"error": {"code": 503, "message": "down"}})
        google.fail_gmail[WORK] = httpx.Response(503, json={"error": {"code": 503, "message": "down"}})
        fail_tasks(c, monkeypatch)
        b = build(c)
    assert statuses(b) == {"calendar": ("unavailable", "all_accounts_unavailable"), "reminder": ("ok", None),
                           "task": ("unavailable", "error"), "email": ("unavailable", "unavailable")}  # fmt: skip
    assert [i.title for i in b.priorities] == ["Pay rent"]
    assert not b.complete


def test_everything_failing_still_builds(env, google, clock, tokens, monkeypatch):
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        google.fail_calendar[WORK] = httpx.Response(503, json={"error": {"code": 503, "message": "down"}})
        google.fail_gmail[WORK] = httpx.Response(503, json={"error": {"code": 503, "message": "down"}})
        fail_tasks(c, monkeypatch)
        fail_reminders(c, monkeypatch)
        b = build(c)
    assert all(x.status == "unavailable" for x in b.sources) and b.priorities == [] and b.attention == []
    assert not b.complete


def test_unexpected_calendar_crash_is_contained(env, google, clock, tokens, monkeypatch):
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        add_local(c)

        def boom():
            raise RuntimeError("account store broke")

        monkeypatch.setattr(c.app.state.calendar, "connected", boom)
        b = build(c)
    assert statuses(b)["calendar"] == ("unavailable", "error") and b.tasks.items and b.email.items


def test_nothing_connected(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        add_local(c)
        b = build(c)
    assert statuses(b) == {"calendar": ("not_connected", "not_connected"), "reminder": ("ok", None),
                           "task": ("ok", None), "email": ("not_connected", "not_connected")}  # fmt: skip
    assert b.calendar.items == [] and b.email.items == [] and not b.complete


def test_no_work_gmail(allow_personal, env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        _flow(c, google, PERSONAL, "personal")  # calendar only, and not the work account
        b = build(c)
    assert statuses(b)["email"] == ("not_connected", "not_connected")
    assert statuses(b)["calendar"] == ("ok", None) and b.calendar.items


def test_empty_tasks_and_reminders_are_ok_not_missing(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        b = build(c)
    assert (b.tasks.status, b.tasks.items, b.reminders.status, b.reminders.items) == ("ok", [], "ok", [])
    assert b.complete


def test_task_limit_reached_is_partial(env, google, clock, tokens, monkeypatch):
    monkeypatch.setattr(briefing_mod, "_TASK_LIMIT", 2)
    with make_client(google, clock, tokens) as c:
        add_local(c)
        b = build(c)
    assert (b.tasks.status, b.tasks.reason) == ("partial", "truncated")


def test_partial_calendar(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        c.app.state.calendar.settings.calendar_max_events = 1
        try:
            b = build(c)
        finally:
            c.app.state.calendar.settings.calendar_max_events = 250
    assert statuses(b)["calendar"] == ("partial", "some_accounts_incomplete")
    assert b.calendar.accounts[0].reason == "truncated" and not b.complete


def test_truncated_waiting_lookup(env, google, clock, tokens, monkeypatch):
    for n in range(3):
        google.mailboxes[WORK].append(gmail_message(f"w{n}", f"tw{n}", ME, "V <v@supplier.example>", "Q",
                                                    "Could you confirm?", NOW - (n + 2) * D, labels=("SENT",)))  # fmt: skip
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        monkeypatch.setattr(c.app.state.gmail.settings, "gmail_waiting_scan", 1)
        b = build(c)
    assert statuses(b)["email"] == ("partial", "truncated") and not b.complete


# ------------------------------------------------------------------ duplicates and stability


def test_no_duplicates_anywhere(allow_personal, env, google, clock, tokens):
    shared = {"iCalUID": "same-meeting"}
    google.calendars[WORK]["events"].append(timed("wdup", "Board", T("15:00"), T("16:00"), **shared))
    google.calendars[PERSONAL]["events"] = [timed("pdup", "Board", T("15:00"), T("16:00"), **shared)]
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        _flow(c, google, PERSONAL, "personal")
        add_local(c)
        b = build(c)
    all_ids = [i.id for sec in (b.calendar, b.email, b.tasks, b.reminders) for i in sec.items]
    assert len(all_ids) == len(set(all_ids))
    assert len([i for i in b.calendar.items if i.title == "Board"]) == 1
    for lst in (b.priorities, b.attention):
        assert len({i.id for i in lst}) == len(lst)


def test_stable_regardless_of_source_order(env, google, clock, tokens):
    results = set()
    for seed in range(3):
        random.Random(seed).shuffle(google.mailboxes[WORK])
        random.Random(seed).shuffle(google.calendars[WORK]["events"])
        with make_client(google, clock, tokens) as c:
            if seed == 0:
                connect_both(c, google)
                add_local(c)
            b = build(c)
        results.add((tuple(i.id for i in b.priorities), tuple(i.id for i in b.attention),
                     tuple(i.id for i in b.email.items), tuple(i.id for i in b.calendar.items)))  # fmt: skip
    assert len(results) == 1


def test_tie_break_is_source_then_id():
    # Same tier and time: calendar before reminder before task before email, then numeric ids in number order.
    from app.services.briefing import BriefingItem

    when = NOW_IST + H
    items = [BriefingItem(id=f"{s}:{n}", source=s, kind=k, ref_id=str(n), title="x", when=when, tier=Tier.NOW)
             for s, k in [(Source.EMAIL, Kind.EMAIL_URGENT), (Source.TASK, Kind.TASK_OVERDUE),
                          (Source.REMINDER, Kind.REMINDER_MISSED), (Source.CALENDAR, Kind.MEETING)]
             for n in (2, 10)]  # fmt: skip
    for seed in range(4):
        random.Random(seed).shuffle(items)
        assert [i.id for i in rank(items, IST)] == ["calendar:2", "calendar:10", "reminder:2", "reminder:10",
                                                    "task:2", "task:10", "email:2", "email:10"]  # fmt: skip


def test_build_matches_individual_sections(env, google, clock, tokens):
    """Regression: aggregation doesn't change any section's own items or ranking."""
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        add_local(c)
        svc = service(c)
        b = c.portal.call(svc.build)
        local = svc.build_local()
        cal, conflicts = c.portal.call(svc.calendar_section, NOW_IST)
        email = c.portal.call(svc.email_section, NOW_IST)
    assert (b.tasks, b.reminders, b.calendar, b.conflicts, b.email) == (local.tasks, local.reminders, cal, conflicts, email)
    assert [i.id for i in rank(local.tasks.items + local.reminders.items, IST)] == [
        i.id for i in rank(b.tasks.items + b.reminders.items + b.calendar.items + b.email.items, IST)
        if i.source in (Source.TASK, Source.REMINDER)]  # fmt: skip
