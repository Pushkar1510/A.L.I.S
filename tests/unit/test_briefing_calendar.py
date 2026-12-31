"""Phase 10.2: calendar in the daily briefing (read-only), conflict detection and calendar ranking."""

from __future__ import annotations

import random
from datetime import UTC, date, datetime, time, timedelta
from functools import partial
from zoneinfo import ZoneInfo

import httpx
import pytest
from sqlalchemy import func, inspect, select

from app.db.models import Operation, Reminder, Task
from app.services import calendar as calendar_mod
from app.services.briefing import (
    BriefingService,
    Kind,
    Tier,
    blocks_time,
    calendar_item,
    dedupe_events,
    detect_conflicts,
    meeting_tier,
)
from app.services.calendar import CalendarEvent, parse_event
from tests.unit.fake_google import all_day, timed
from tests.unit.test_google_integration import (  # noqa: F401
    NOW,
    PERSONAL,
    WORK,
    clock,
    connect,
    env,
    google,
    make_client,
    tokens,
)

IST = ZoneInfo("Asia/Kolkata")
SOON = timedelta(minutes=60)
NOW_IST = NOW.astimezone(IST)  # Wednesday 30 December 2026, 09:30


def T(hm: str, day: int = 30, off: str = "+05:30") -> str:
    return f"2026-12-{day:02d}T{hm}{off}"


def ev(id_, start, end, **extra) -> CalendarEvent:
    out = parse_event(timed(id_, id_, start, end, **extra), IST)
    assert out is not None
    return out


def item(e: CalendarEvent, label="work", now=NOW_IST):
    return calendar_item(label, e, [], now, IST, SOON)


def pairs(items):
    return {(c.first.split(":")[-1], c.second.split(":")[-1]) for c in detect_conflicts(items)}


# ------------------------------------------------------------------ transparency


@pytest.mark.parametrize(("raw", "expected"), [("opaque", "opaque"), ("transparent", "transparent"), (None, "opaque")])
def test_transparency_parsing(raw, expected):
    extra = {"transparency": raw} if raw else {}
    e = ev("a", T("10:00:00"), T("11:00:00"), **extra)
    assert e.transparency == expected
    assert blocks_time(item(e)) is (expected == "opaque")


def test_unknown_transparency_is_opaque():
    assert ev("a", T("10:00:00"), T("11:00:00"), transparency="weird").transparency == "opaque"


# ------------------------------------------------------------------ conflicts


@pytest.mark.parametrize(
    ("a", "b", "conflict"),
    [
        (("10:00:00", "11:00:00"), ("10:30:00", "11:30:00"), True),
        (("10:00:00", "11:00:00"), ("11:00:00", "12:00:00"), False),  # touching: half-open
        (("10:00:00", "11:00:00"), ("10:59:00", "12:00:00"), True),  # exactly one minute
        (("10:00:00", "11:00:00"), ("10:59:30", "12:00:00"), False),  # thirty seconds
        (("10:00:00", "12:00:00"), ("10:30:00", "11:00:00"), True),  # contained
    ],
)
def test_conflict_boundaries(a, b, conflict):
    items = [item(ev("a", T(a[0]), T(a[1]))), item(ev("b", T(b[0]), T(b[1])))]
    assert bool(detect_conflicts(items)) is conflict


def test_conflict_reports_both_events_and_overlap():
    (c,) = detect_conflicts([item(ev("a", T("10:00:00"), T("11:00:00"))), item(ev("b", T("10:30:00"), T("11:30:00")))])
    assert (c.first, c.second) == ("calendar:work:a", "calendar:work:b")
    assert c.overlap_minutes == 30 and c.start == datetime(2026, 12, 30, 10, 30, tzinfo=IST)
    assert c.end == datetime(2026, 12, 30, 11, 0, tzinfo=IST) and not c.tentative
    assert c.id == "conflict:calendar:work:a|calendar:work:b"


def test_conflict_across_timezone_offsets():
    # 10:00-11:00 IST is 04:30-05:30 UTC; 05:00 UTC overlaps by 30 minutes; 15:30 Tokyo touches.
    a = item(ev("a", T("10:00:00"), T("11:00:00")))
    b = item(ev("b", T("05:00:00", off="+00:00"), T("06:00:00", off="+00:00")))
    c = item(ev("c", T("14:00:00", off="+09:00"), T("15:00:00", off="+09:00")))  # 10:30-11:30 IST
    d = item(ev("d", T("00:00:00", off="-05:00"), T("01:00:00", off="-05:00")))  # 05:00 UTC = 10:30 IST
    assert ("a", "b") in pairs([a, b])
    assert ("a", "c") in pairs([a, c])
    assert b.calendar.start.tzinfo == IST and b.calendar.start.hour == 10 and b.calendar.start.minute == 30
    assert ("a", "d") in pairs([a, d])
    touching = item(ev("e", T("15:00:00", off="+09:00"), T("16:00:00", off="+09:00")))  # 11:30 IST
    assert pairs([a, touching]) == set()


@pytest.mark.parametrize(
    "extra",
    [{"transparency": "transparent"}, {"attendees": [{"email": WORK, "self": True, "responseStatus": "declined"}]}],
)
def test_free_and_declined_never_conflict(extra):
    items = [item(ev("a", T("10:00:00"), T("11:00:00"))), item(ev("b", T("10:00:00"), T("11:00:00"), **extra))]
    assert detect_conflicts(items) == []


def test_cancelled_and_all_day_never_conflict():
    assert parse_event(timed("x", "x", T("10:00:00"), T("11:00:00"), status="cancelled"), IST) is None
    cancelled = item(ev("x", T("10:00:00"), T("11:00:00"))).model_copy(deep=True)
    cancelled.calendar.status = "cancelled"
    whole = parse_event(all_day("d", "Holiday", "2026-12-30", "2026-12-31"), IST)
    items = [item(ev("a", T("10:00:00"), T("11:00:00"))), cancelled, item(whole)]
    assert detect_conflicts(items) == []


@pytest.mark.parametrize(
    "extra",
    [{"status": "tentative"}, {"attendees": [{"email": WORK, "self": True, "responseStatus": "tentative"}]}],
)
def test_tentative_conflicts_and_is_labelled(extra):
    b = item(ev("b", T("10:30:00"), T("11:30:00"), **extra))
    (c,) = detect_conflicts([item(ev("a", T("10:00:00"), T("11:00:00"))), b])
    assert c.tentative and "tentative" in b.labels and b.calendar.tentative


def test_three_way_overlap_has_no_duplicate_pairs_and_ignores_order():
    evs = [item(ev(n, T(s), T(e))) for n, s, e in
           [("a", "10:00:00", "12:00:00"), ("b", "10:30:00", "11:30:00"), ("c", "11:00:00", "13:00:00"),
            ("d", "13:00:00", "14:00:00")]]  # fmt: skip
    want = detect_conflicts(evs)
    assert {(c.first[-1], c.second[-1]) for c in want} == {("a", "b"), ("a", "c"), ("b", "c")}
    assert len({c.id for c in want}) == len(want) == 3
    for seed in range(5):
        shuffled = evs[:]
        random.Random(seed).shuffle(shuffled)
        assert detect_conflicts(shuffled + shuffled) == want  # duplicates and order don't matter


def test_events_spanning_midnight():
    late = item(ev("late", T("23:00:00"), T("01:00:00", day=31)))
    early = item(ev("early", T("00:30:00", day=31), T("02:00:00", day=31)))
    (c,) = detect_conflicts([early, late])
    assert c.overlap_minutes == 30 and (c.first, c.second) == (late.id, early.id)


def test_dedupe_same_meeting_across_accounts_but_not_same_title():
    shared = {"iCalUID": "uid-1@google.com"}
    w = ev("w-copy", T("10:00:00"), T("11:00:00"), **shared)
    p = ev("p-copy", T("10:00:00"), T("11:00:00"), **shared)
    other = ev("p-other", T("10:00:00"), T("11:00:00"), iCalUID="uid-2@google.com")
    w.title = p.title = other.title = "Sync"
    out = dedupe_events([("personal", p), ("work", w), ("personal", other)])
    assert [(label, e.id, also) for label, e, also in out] == [("personal", "p-copy", ["work"]), ("personal", "p-other", [])]
    items = [calendar_item(label, e, also, NOW_IST, IST, SOON) for label, e, also in out]
    assert items[0].calendar.also_in == ["work"]
    assert len(detect_conflicts(items)) == 1  # the two different "Sync" meetings, not the copy


def test_recurring_instances_with_one_uid_stay_separate():
    a = ev("r_1", T("10:00:00"), T("11:00:00"), iCalUID="r@x")
    b = ev("r_2", T("10:00:00", day=31), T("11:00:00", day=31), iCalUID="r@x")
    assert len(dedupe_events([("work", a), ("work", b)])) == 2


# ------------------------------------------------------------------ meeting tiers


def test_meeting_tiers():
    now = NOW_IST
    at = lambda m: now + timedelta(minutes=m)  # noqa: E731
    assert meeting_tier(at(0), at(30), False, now, SOON) is Tier.NOW
    assert meeting_tier(at(60), at(90), False, now, SOON) is Tier.NOW
    assert meeting_tier(at(61), at(90), False, now, SOON) is Tier.CONTEXT
    assert meeting_tier(at(-10), at(20), False, now, SOON) is Tier.CONTEXT  # under way
    assert meeting_tier(at(-60), at(0), False, now, SOON) is None  # over
    assert meeting_tier(at(10), at(30), True, now, SOON) is None  # declined


def test_upcoming_and_all_day_are_listed_not_ranked():
    up = item(ev("u", T("10:00:00", day=31), T("11:00:00", day=31)))
    whole = item(parse_event(all_day("d", "Holiday", "2026-12-30", "2026-12-31"), IST))
    assert (up.kind, up.tier) == (Kind.MEETING_UPCOMING, None)
    assert (whole.kind, whole.tier, whole.calendar.start_date, whole.calendar.end_date) == (
        Kind.MEETING_ALL_DAY, None, date(2026, 12, 30), date(2026, 12, 30))  # fmt: skip


# ------------------------------------------------------------------ integration (FakeGoogle)


@pytest.fixture
def multi(env, monkeypatch):
    monkeypatch.setenv("ALIS_GOOGLE_ALLOWED_LABELS", '["work", "personal"]')
    from app.core.config import get_settings

    get_settings.cache_clear()


def service(c):
    st = c.app.state
    return BriefingService(st.services.tasks, st.services.reminders, st.calendar.clock, st.calendar.settings, st.calendar)


def build(c):
    return c.portal.call(service(c).build)


def section(c, now=None):
    return c.portal.call(partial(service(c).calendar_section, now))


def counts(c):
    with c.app.state.services.db.session() as s:
        return tuple(s.scalar(select(func.count()).select_from(m)) for m in (Task, Reminder, Operation))


def test_none_connected(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        sec, conflicts = section(c)
    assert (sec.status, sec.reason, sec.items, sec.accounts, conflicts) == ("not_connected", "not_connected", [], [], [])


def test_one_account(env, google, clock, tokens):
    google.calendars[WORK]["events"] = [
        timed("m1", "Planning", T("10:00:00"), T("10:45:00"), transparency="opaque", location="Room 4"),
        timed("m2", "Review", T("10:30:00"), T("11:30:00"), status="tentative"),
        timed("m3", "Focus", T("10:00:00"), T("12:00:00"), transparency="transparent"),
        timed("m4", "Done", T("08:00:00"), T("09:00:00")),
        timed("m5", "Lunch", T("13:00:00"), T("14:00:00")),
        timed("m6", "Tomorrow", T("10:00:00", day=31), T("11:00:00", day=31)),
        all_day("d1", "Offsite", "2026-12-30", "2026-12-31"),
        timed("x", "Gone", T("15:00:00"), T("16:00:00"), status="cancelled"),
    ]
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK)
        before = counts(c)
        b = build(c)
        assert counts(c) == before
    sec = b.calendar
    assert sec.status == "ok" and [a.model_dump() for a in sec.accounts] == [{"account": "work", "status": "ok", "reason": None}]
    meetings = {i.ref_id: i for i in sec.items if i.kind is not Kind.CONFLICT}
    assert "work:x" not in meetings
    assert meetings["work:m1"].calendar.location == "Room 4" and meetings["work:m1"].tier is Tier.NOW
    assert meetings["work:m2"].labels == ["tentative"] and meetings["work:m2"].tier is Tier.NOW
    assert meetings["work:m3"].labels == ["free"] and meetings["work:m3"].calendar.transparency == "transparent"
    assert meetings["work:m4"].tier is None and meetings["work:m5"].tier is Tier.CONTEXT
    assert meetings["work:m6"].kind is Kind.MEETING_UPCOMING and meetings["work:d1"].kind is Kind.MEETING_ALL_DAY
    assert [(c.first, c.second, c.overlap_minutes, c.tentative) for c in b.conflicts] == [
        ("calendar:work:m1", "calendar:work:m2", 15, True)]  # fmt: skip
    # Attention is by time: m1 and m3 (free, but not declined) at 10:00, then the clash and m2 at 10:30.
    assert [i.id for i in b.attention] == ["calendar:work:m1", "calendar:work:m3", "conflict:calendar:work:m1|calendar:work:m2",
                                           "calendar:work:m2"]  # fmt: skip
    assert "token" not in b.model_dump_json().lower() and WORK not in b.model_dump_json()
    assert google.writes() == []


def test_multiple_accounts_combined_and_deduplicated(multi, google, clock, tokens):
    google.calendars[WORK]["events"] = [timed("w1", "Sync", T("12:00:00"), T("13:00:00"), iCalUID="u1")]
    google.calendars[PERSONAL]["events"] = [
        timed("p1", "Sync", T("06:30:00", off="+00:00"), T("07:30:00", off="+00:00"), iCalUID="u1"),  # the same meeting
        timed("p2", "Sync", T("12:30:00"), T("13:30:00"), iCalUID="u2"),  # same title, different meeting
    ]
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK)
        connect(c, google, PERSONAL, "personal")
        sec, conflicts = section(c)
    assert sec.status == "ok" and [a.account for a in sec.accounts] == ["personal", "work"]
    meetings = [i for i in sec.items if i.kind is Kind.MEETING]
    assert [(i.id, i.calendar.also_in) for i in meetings] == [("calendar:personal:p1", ["work"]), ("calendar:personal:p2", [])]
    assert meetings[0].calendar.start == datetime(2026, 12, 30, 12, 0, tzinfo=IST)  # London event, briefing zone
    assert [(c.first, c.second) for c in conflicts] == [("calendar:personal:p1", "calendar:personal:p2")]


def test_one_account_unavailable(multi, google, clock, tokens):
    google.calendars[WORK]["events"] = [timed("w1", "Stand-up", T("10:00:00"), T("10:15:00"))]
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK)
        connect(c, google, PERSONAL, "personal")
        google.fail_calendar[PERSONAL] = httpx.Response(500, json={"error": {"code": 500, "message": "secret detail me@gmail.example"}})
        sec, _ = section(c)
    assert sec.status == "partial" and sec.reason == "some_accounts_incomplete"
    assert [(a.account, a.status, a.reason) for a in sec.accounts] == [("personal", "unavailable", "unavailable"), ("work", "ok", None)]
    assert [i.ref_id for i in sec.items] == ["work:w1"]
    dumped = sec.model_dump_json()
    assert "secret" not in dumped and PERSONAL not in dumped


def test_all_unavailable(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK)
        google.fail_calendar[WORK] = httpx.Response(503, json={"error": {"code": 503, "message": "down"}})
        b = build(c)
    assert (b.calendar.status, b.calendar.reason, b.calendar.items) == ("unavailable", "all_accounts_unavailable", [])
    assert b.calendar.accounts[0].reason == "unavailable"


def test_reconnect_needed_is_a_code(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK)
        acc = c.app.state.google.accounts.list("google")[0]
        c.app.state.google.accounts.set_status(acc.id, "revoked")
        sec, _ = section(c)
    assert (sec.status, sec.accounts[0].reason) == ("unavailable", "reconnect_needed")


def test_pagination_and_truncation(env, google, clock, tokens, monkeypatch):
    monkeypatch.setattr(calendar_mod, "PAGE_SIZE", 2)
    google.calendars[WORK]["events"] = [timed(f"e{n}", f"E{n}", T(f"{10 + n}:00:00"), T(f"{10 + n}:30:00")) for n in range(5)]
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK)
        sec, _ = section(c)
        assert sec.status == "ok" and [i.ref_id for i in sec.items] == [f"work:e{n}" for n in range(5)]
        pages = [u for m, u in google.requests if u.endswith("/events")]
        assert len(pages) >= 3
        c.app.state.calendar.settings.calendar_max_events = 3
        try:
            sec, _ = section(c)
        finally:
            c.app.state.calendar.settings.calendar_max_events = 250
    assert sec.status == "partial" and sec.accounts[0].model_dump() == {"account": "work", "status": "partial", "reason": "truncated"}


def test_ordering_is_deterministic(env, google, clock, tokens):
    evs = [timed("b", "B", T("11:00:00"), T("12:00:00")), all_day("d", "D", "2026-12-30", "2026-12-31"),
           timed("a", "A", T("11:00:00"), T("11:30:00")), timed("c", "C", T("10:00:00", day=31), T("11:00:00", day=31))]  # fmt: skip
    results = []
    for seed in range(3):
        random.Random(seed).shuffle(evs)
        google.calendars[WORK]["events"] = evs[:]
        with make_client(google, clock, tokens) as c:
            if seed == 0:
                connect(c, google, WORK)
            sec, _ = section(c)
        results.append([i.id for i in sec.items])
    assert results[0] == results[1] == results[2]
    assert results[0][:2] == ["calendar:work:a", "calendar:work:b"]


def test_conflict_today_ahead_versus_already_started(env, google, clock, tokens):
    google.calendars[WORK]["events"] = [
        timed("s1", "Early", T("09:00:00"), T("10:00:00")), timed("s2", "Overlap", T("09:15:00"), T("09:45:00")),  # started
        timed("f1", "Later", T("15:00:00"), T("16:00:00")), timed("f2", "Clash", T("15:30:00"), T("16:30:00")),  # ahead
        timed("t1", "Tmrw", T("10:00:00", day=31), T("11:00:00", day=31)),
        timed("t2", "Tmrw2", T("10:30:00", day=31), T("11:00:00", day=31)),
    ]
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK)
        b = build(c)
    tiers = {i.id: i.tier for i in b.calendar.items if i.kind is Kind.CONFLICT}
    assert tiers == {"conflict:calendar:work:s1|calendar:work:s2": None,
                     "conflict:calendar:work:f1|calendar:work:f2": Tier.NOW,
                     "conflict:calendar:work:t1|calendar:work:t2": None}  # fmt: skip
    assert len(b.conflicts) == 3
    assert [i.id for i in b.attention] == ["conflict:calendar:work:f1|calendar:work:f2"]


def test_task_and_reminder_ranking_unchanged_by_calendar(env, google, clock, tokens):
    google.calendars[WORK]["events"] = [timed("m", "Soon", T("10:00:00"), T("10:30:00")),
                                        timed("l", "Later", T("17:00:00"), T("18:00:00"))]  # fmt: skip
    with make_client(google, clock, tokens) as c:
        st = c.app.state.services
        from app.services.schemas import TaskCreate

        st.tasks.create(TaskCreate(title="Overdue urgent", priority="urgent", due_date=date(2026, 12, 30), due_time=time(9, 0)))
        st.tasks.create(TaskCreate(title="Today high", priority="high", due_date=date(2026, 12, 30), due_time=time(13, 0)))
        local = service(c).build_local()
        connect(c, google, WORK)
        full = build(c)
    tasks = [i.id for i in full.priorities if i.source != "calendar"]
    assert tasks == [i.id for i in local.priorities]
    assert full.tasks == local.tasks and full.reminders == local.reminders
    assert [i.title for i in full.priorities] == ["Overdue urgent", "Soon", "Today high"]
    assert full.calendar.items[1].tier is Tier.CONTEXT


def test_disabled_without_calendar_service(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        st = c.app.state
        b = c.portal.call(BriefingService(st.services.tasks, st.services.reminders, st.calendar.clock, st.calendar.settings).build)
    assert (b.calendar.status, b.conflicts) == ("disabled", [])


def test_read_only_no_new_tables(env, google, clock, tokens):
    google.calendars[WORK]["events"] = [timed("m", "M", T("10:00:00"), T("10:30:00"))]
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK)
        db = c.app.state.services.db
        tables = set(inspect(db.engine).get_table_names())
        before = counts(c)
        build(c)
        assert counts(c) == before and set(inspect(db.engine).get_table_names()) == tables
    assert google.writes() == [] and all(m == "GET" for m, u in google.requests if "googleapis" in u and "oauth2" not in u)


def test_utc_clock_is_shown_in_briefing_zone():
    e = ev("a", "2026-12-30T05:00:00+00:00", "2026-12-30T06:00:00+00:00")
    i = calendar_item("work", e, [], NOW.astimezone(UTC), IST, SOON)
    assert i.when == datetime(2026, 12, 30, 10, 30, tzinfo=IST) and i.when.utcoffset() == timedelta(hours=5, minutes=30)
