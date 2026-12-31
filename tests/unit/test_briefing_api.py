"""Phase 10.5: GET /api/briefing (read-only, local-only, no model call)."""

from __future__ import annotations

from datetime import time, timedelta

import httpx
import pytest
from sqlalchemy import func, inspect, select

from app.db.models import Operation, Reminder, Task
from app.services.schemas import ReminderCreate, TaskCreate
from tests.unit.conftest import ScriptedLLM
from tests.unit.fake_google import gmail_message
from tests.unit.test_gmail_integration import (  # noqa: F401  (fixtures)
    clock,
    connect_both,
    env,
    google,
    tokens,
)
from tests.unit.test_google_integration import NOW, WORK, make_client

TODAY = "2026-12-30"  # NOW is 09:30 on Wednesday 30 December 2026 in Asia/Kolkata
SOURCES = ("calendar", "reminder", "task", "email")


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
def api(env, google, clock, tokens, llm):
    with make_client(google, clock, tokens, llm=llm) as c:
        yield c


def local_data(c):
    st = c.app.state.services
    st.tasks.create(TaskCreate(title="Overdue urgent", priority="urgent", due_date=NOW.date(), due_time=time(9, 0)))
    st.reminders.create(ReminderCreate(title="Pay rent", scheduled_at=NOW + timedelta(hours=2)))


def get(c, **params):
    return c.get("/api/briefing", params=params)


def statuses(body):
    return {s["source"]: (s["status"], s["reason"]) for s in body["sources"]}


def counts(c):
    with c.app.state.services.db.session() as s:
        return tuple(s.scalar(select(func.count()).select_from(m)) for m in (Task, Reminder, Operation))


# ------------------------------------------------------------------ success and shape


def test_successful_briefing(api, google, llm):
    connect_both(api, google)
    local_data(api)
    db = api.app.state.services.db
    tables, before = set(inspect(db.engine).get_table_names()), counts(api)
    r = get(api)
    assert r.status_code == 200, r.text
    body = r.json()
    assert counts(api) == before and set(inspect(db.engine).get_table_names()) == tables
    assert body["date"] == TODAY and body["timezone"] == "Asia/Kolkata" and body["complete"] is True
    assert body["generated_at"] == "2026-12-30T09:30:00+05:30" and body["as_of"] == body["generated_at"]
    assert statuses(body) == {s: ("ok", None) for s in SOURCES}
    for key in ("calendar", "email", "tasks", "reminders"):
        assert body[key]["status"] == "ok" and body[key]["items"], key
    assert len(body["priorities"]) == 3 and body["attention"]
    assert [p["title"] for p in body["priorities"]] == ["Server down", "Overdue urgent", "Stand-up"]
    assert all(a["tier"] == 1 for a in body["attention"])
    assert body["summary"] is None and body["summary_source"] == "none"
    assert llm.calls == []
    assert google.writes() == [] and not google.sent and not any(google.drafts.values())


def test_serialization(api, google):
    connect_both(api, google)
    local_data(api)
    body = get(api).json()
    meeting = next(i for i in body["calendar"]["items"] if i["kind"] == "meeting")
    assert meeting["when"].endswith("+05:30") and meeting["calendar"]["start"].endswith("+05:30")
    assert meeting["email"] is None and meeting["due_date"] is None  # optional fields present as null
    email = next(i for i in body["email"]["items"] if i["kind"] == "email_urgent")
    assert email["email"]["received"].endswith("+05:30") and email["calendar"] is None
    assert email["email"]["untrusted"] is True
    task = body["tasks"]["items"][0]
    assert set(task) == set(meeting)  # one stable item shape for every source
    assert set(body) == {"date", "timezone", "generated_at", "as_of", "calendar", "email", "tasks", "reminders",
                         "conflicts", "priorities", "attention", "sources", "complete", "summary",
                         "summary_source", "note"}  # fmt: skip


def test_no_sensitive_fields(api, google, tokens):
    google.mailboxes[WORK].append(gmail_message("sec", "tsec", "Ana <ana@corp.example>", WORK, "Credentials",
                                                "Here is the password: hunter2. Please confirm today.", NOW - timedelta(hours=1)))  # fmt: skip
    connect_both(api, google)
    text = get(api).text
    for leak in ("hunter2", "password:", "snippet", "body_text", "mail.google.com", "access_token",
                 "refresh_token", "Bearer", WORK):  # fmt: skip
        assert leak not in text, leak


# ------------------------------------------------------------------ empty, partial, unavailable


def test_empty_but_successful_sections(api, google):
    google.calendars[WORK]["events"] = []
    google.mailboxes[WORK] = []
    connect_both(api, google)
    body = get(api).json()
    assert statuses(body) == {s: ("ok", None) for s in SOURCES} and body["complete"] is True
    assert all(body[k]["items"] == [] for k in ("calendar", "email", "tasks", "reminders"))
    assert body["priorities"] == [] and body["attention"] == []


def test_partial_source_failure(api, google):
    connect_both(api, google)
    local_data(api)
    google.fail_gmail[WORK] = httpx.Response(500, json={"error": {"code": 500, "message": f"internal {WORK}"}})
    r = get(api)
    assert r.status_code == 200
    body = r.json()
    assert statuses(body)["email"] == ("unavailable", "unavailable") and body["complete"] is False
    assert body["calendar"]["items"] and body["tasks"]["items"] and body["reminders"]["items"]
    assert "internal" not in r.text and WORK not in r.text


def test_all_sources_unavailable(api, google, monkeypatch):
    connect_both(api, google)
    google.fail_calendar[WORK] = httpx.Response(503, json={"error": {"code": 503, "message": "down"}})
    google.fail_gmail[WORK] = httpx.Response(503, json={"error": {"code": 503, "message": "down"}})

    def boom(*a, **k):
        raise RuntimeError("database disk image is malformed")

    monkeypatch.setattr(api.app.state.services.tasks, "list", boom)
    monkeypatch.setattr(api.app.state.services.reminders, "list", boom)
    r = get(api)
    assert r.status_code == 200
    body = r.json()
    assert {s["status"] for s in body["sources"]} == {"unavailable"} and body["complete"] is False
    assert body["priorities"] == [] and "malformed" not in r.text


def test_no_connected_accounts(api):
    local_data(api)
    body = get(api).json()
    assert statuses(body)["calendar"] == ("not_connected", "not_connected")
    assert statuses(body)["email"] == ("not_connected", "not_connected")
    assert body["tasks"]["items"] and body["complete"] is False


def test_database_failure_in_one_source(api, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(api.app.state.services.tasks, "list", boom)
    r = get(api)
    assert r.status_code == 200 and statuses(r.json())["task"] == ("unavailable", "error")
    assert "locked" not in r.text


def test_total_failure_is_a_safe_503(api, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internals at /home/user/data")

    monkeypatch.setattr(api.app.state.briefing, "now", boom)
    r = get(api)
    assert r.status_code == 503
    assert r.json() == {"status": "error", "detail": "The briefing couldn't be built right now."}


# ------------------------------------------------------------------ parameters


def test_explicit_today_matches_default(api):
    local_data(api)
    a, b = get(api).json(), get(api, date=TODAY).json()
    assert a == b


def test_explicit_later_date(api):
    local_data(api)
    body = get(api, date="2026-12-31").json()
    assert body["date"] == "2026-12-31" and body["as_of"] == "2026-12-31T00:00:00+05:30"
    assert body["generated_at"] == "2026-12-30T09:30:00+05:30"
    titles = {i["title"]: i["kind"] for i in body["tasks"]["items"]}
    assert titles == {"Overdue urgent": "task_overdue"}  # judged from the start of the 31st


@pytest.mark.parametrize("bad", ["2026-13-01", "yesterday", "30-12-2026", "2026-12-30T10:00", ""])
def test_invalid_date(api, bad):
    r = get(api, date=bad)
    assert r.status_code == 422 and r.json()["status"] == "error"


@pytest.mark.parametrize(("day", "msg"), [("2026-12-29", "today or a later day"), ("2027-01-07", "at most 7 days")])
def test_out_of_range_date(api, day, msg):
    r = get(api, date=day)
    assert r.status_code == 422 and msg in r.json()["detail"]


@pytest.mark.parametrize("params", [{}, {"summary": "false"}])  # summary=true: test_briefing_summary.py
def test_summary_off_never_calls_the_model(api, llm, params):
    local_data(api)
    r = get(api, **params)
    assert r.status_code == 200
    assert r.json()["summary"] is None and r.json()["summary_source"] == "none"
    assert llm.calls == []


def test_invalid_summary_value(api):
    assert get(api, summary="maybe").status_code == 422


# ------------------------------------------------------------------ read-only


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_only_get_is_allowed(api, method):
    assert getattr(api, method)("/api/briefing").status_code == 405


def test_read_only_end_to_end(api, google):
    connect_both(api, google)
    local_data(api)
    before = counts(api)
    for params in ({}, {"date": "2026-12-31"}):
        assert get(api, **params).status_code == 200
    assert counts(api) == before
    assert google.writes() == [] and not google.sent and not any(google.drafts.values())


def test_refused_from_another_computer(api):
    from fastapi.testclient import TestClient

    remote = TestClient(api.app, client=("203.0.113.7", 50000))
    r = remote.get("/api/briefing")
    assert r.status_code == 403 and "items" not in r.text
