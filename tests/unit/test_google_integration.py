"""Phase 6 mocked integration: the full app + the fake Google. No real credentials or network.

Covers: OAuth connect via the API, account isolation, token refresh/revocation, disconnect,
calendar endpoints, failures that must not produce answers, read-only enforcement, and chat.
"""

import logging
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.integrations.google.tokens import MemoryTokenStore
from app.main import create_app

from .conftest import ScriptedLLM
from .fake_google import CLIENT_ID, CLIENT_SECRET, FakeGoogle, all_day, timed

WORK, PERSONAL = "me@corp.example", "me@gmail.example"
# Wednesday 30 December 2026, 09:30 IST
NOW = datetime(2026, 12, 30, 4, 0, tzinfo=UTC)


class Clock:
    def __init__(self, t=NOW):
        self.now = t

    def __call__(self):
        return self.now


def work_events():
    return [
        timed("w1", "Stand-up", "2026-12-30T10:00:00+05:30", "2026-12-30T10:15:00+05:30",
              attendees=[{"email": WORK, "self": True, "responseStatus": "accepted"},
                         {"email": "ana@corp.example", "displayName": "Ana"}],
              hangoutLink="https://meet.google.com/aaa-bbbb-ccc"),
        timed("w2", "Engineering team sync", "2026-12-30T14:00:00+05:30", "2026-12-30T15:00:00+05:30", location="Room 4"),
        timed("w3", "Late deploy watch", "2026-12-30T23:00:00+05:30", "2026-12-31T01:00:00+05:30"),
        all_day("w4", "Quarter close", "2026-12-30", "2026-12-31"),
        timed("w5", "Engineering team retro", "2027-01-01T11:00:00+05:30", "2027-01-01T12:00:00+05:30"),
        timed("w6", "Old meeting", "2026-11-02T11:00:00+05:30", "2026-11-02T12:00:00+05:30"),
    ]


def personal_events():
    return [timed("p1", "Dentist", "2026-12-30T11:00:00+05:30", "2026-12-30T12:00:00+05:30")]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("ALIS_GOOGLE_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("ALIS_GOOGLE_CLIENT_SECRET", CLIENT_SECRET)
    get_settings.cache_clear()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def google(clock):
    g = FakeGoogle(clock)
    g.add_calendar(WORK, "Asia/Kolkata", work_events())
    g.add_calendar(PERSONAL, "Europe/London", personal_events())
    return g


@pytest.fixture
def tokens():
    return MemoryTokenStore()


def make_client(google, clock, tokens, llm=None):
    app = create_app(llm=llm or ScriptedLLM(), clock=clock, google_transport=google.transport(), token_store=tokens)
    return TestClient(app)


@pytest.fixture
def client(env, google, clock, tokens):
    with make_client(google, clock, tokens) as c:
        yield c


def connect(c, google, email, label="work"):
    r = c.post("/api/accounts/google/connect", json={"label": label})
    assert r.status_code == 200, r.text
    state, code = google.authorize(r.json()["authorization_url"], email)
    cb = c.get("/api/accounts/google/callback", params={"state": state, "code": code})
    assert cb.status_code == 200, cb.text
    return next(a for a in c.get("/api/accounts").json() if a["label"] == label)


# ------------------------------------------------------------------ connecting


def test_connect_work_account(client, google, tokens):
    acc = connect(client, google, WORK)
    assert acc["email"] == WORK and acc["status"] == "connected" and acc["provider"] == "google"
    assert acc["timezone"] == "Asia/Kolkata" and acc["has_credentials"] and acc["last_connected_at"]
    assert acc["scopes"] == ["https://www.googleapis.com/auth/calendar.readonly"]
    # No secret anywhere in the API output.
    blob = client.get("/api/accounts").text + client.get(f"/api/accounts/{acc['id']}").text
    for secret in ("at-", "rt-", CLIENT_SECRET, "code-"):
        assert secret not in blob
    assert tokens.get(f"google/{acc['id']}").refresh_token.startswith("rt-")


def test_get_redirect_goes_to_google(client):
    r = client.get("/api/accounts/google/connect?label=work", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("https://accounts.google.com/o/oauth2/v2/auth?")


def test_callback_with_forged_state_rejected(client, google):
    r = client.post("/api/accounts/google/connect", json={"label": "work"})
    _, code = google.authorize(r.json()["authorization_url"], WORK)
    cb = client.get("/api/accounts/google/callback", params={"state": "forged", "code": code})
    assert cb.status_code == 400 and "start again" in cb.text.lower()
    assert client.get("/api/accounts").json() == []
    assert code not in cb.text


def test_callback_state_cannot_be_replayed(client, google):
    r = client.post("/api/accounts/google/connect", json={"label": "work"})
    state, code = google.authorize(r.json()["authorization_url"], WORK)
    assert client.get("/api/accounts/google/callback", params={"state": state, "code": code}).status_code == 200
    assert client.get("/api/accounts/google/callback", params={"state": state, "code": code}).status_code == 400


def test_pkce_verifier_is_checked(client, google):
    r = client.post("/api/accounts/google/connect", json={"label": "work"})
    state, code = google.authorize(r.json()["authorization_url"], WORK)
    google.codes[code] = (WORK, "a-different-challenge")
    cb = client.get("/api/accounts/google/callback", params={"state": state, "code": code})
    assert cb.status_code == 400 and client.get("/api/accounts").json() == []


def test_admin_policy_error_reported_verbatim(client):
    r = client.post("/api/accounts/google/connect", json={"label": "work"})
    state = r.json()["authorization_url"].split("state=")[1].split("&")[0]
    cb = client.get("/api/accounts/google/callback", params={"state": state, "error": "admin_policy_enforced"})
    assert cb.status_code == 400 and "admin_policy_enforced" in cb.text and "administrator" in cb.text


def test_unticked_calendar_scope_not_connected(client, google):
    google.granted_scope = "openid"
    r = client.post("/api/accounts/google/connect", json={"label": "work"})
    state, code = google.authorize(r.json()["authorization_url"], WORK)
    cb = client.get("/api/accounts/google/callback", params={"state": state, "code": code})
    assert cb.status_code == 400 and "wasn" in cb.text and client.get("/api/accounts").json() == []


def test_personal_label_not_enabled_yet(client):
    r = client.post("/api/accounts/google/connect", json={"label": "personal"})
    assert r.status_code == 422 and "personal" in r.json()["detail"]


def test_not_configured_is_503(google, clock, tokens):
    with make_client(google, clock, tokens) as c:  # no client id/secret in this test
        r = c.post("/api/accounts/google/connect", json={"label": "work"})
        assert r.status_code == 503 and "ALIS_GOOGLE_CLIENT_ID" in r.json()["detail"]


def test_same_label_different_email_conflicts(client, google):
    connect(client, google, WORK)
    google.add_calendar("other@corp.example")
    r = client.post("/api/accounts/google/connect", json={"label": "work"})
    state, code = google.authorize(r.json()["authorization_url"], "other@corp.example")
    cb = client.get("/api/accounts/google/callback", params={"state": state, "code": code})
    assert cb.status_code == 400 and "Disconnect it" in cb.text
    assert google.revoked  # the unused new grant was revoked again
    assert [a["email"] for a in client.get("/api/accounts").json()] == [WORK]


def test_reconnect_same_account_keeps_id(client, google):
    first = connect(client, google, WORK)
    again = connect(client, google, WORK)
    assert again["id"] == first["id"] and len(client.get("/api/accounts").json()) == 1


def test_account_routes_refuse_non_local_clients(env, google, clock, tokens):
    app = create_app(llm=ScriptedLLM(), clock=clock, google_transport=google.transport(), token_store=tokens)
    with TestClient(app, client=("192.168.1.20", 5555)) as c:
        assert c.get("/api/accounts").status_code == 403
        assert c.get("/api/accounts/google/callback?state=x&code=y").status_code == 403


# ------------------------------------------------------------------ calendar endpoints


def test_today_events(client, google):
    acc = connect(client, google, WORK)
    r = client.get("/api/calendar/work/today")
    assert r.status_code == 200
    body = r.json()
    assert body["account"] == {"id": acc["id"], "label": "work", "email": WORK} and body["timezone"] == "Asia/Kolkata"
    titles = [e["title"] for e in body["events"]]
    assert titles == ["Quarter close", "Stand-up", "Engineering team sync", "Late deploy watch"]
    standup = body["events"][1]
    assert standup["meeting_link"] == "https://meet.google.com/aaa-bbbb-ccc" and standup["attendees"][1]["name"] == "Ana"
    assert body["events"][0]["all_day"] and body["events"][0]["end_date"] == "2026-12-30"
    assert body["events"][3]["end"].startswith("2026-12-31T01:00:00+05:30")  # crosses midnight
    assert "w6" not in r.text  # no unrelated history


def test_event_continuing_from_previous_day_included(client, google, clock):
    connect(client, google, WORK)
    clock.now = datetime(2026, 12, 31, 3, 0, tzinfo=UTC)  # 08:30 IST on 31 Dec
    titles = [e["title"] for e in client.get("/api/calendar/work/today").json()["events"]]
    assert titles == ["Late deploy watch"]


def test_selecting_by_id_and_unknown_account(client, google):
    acc = connect(client, google, WORK)
    assert client.get(f"/api/calendar/{acc['id']}/today").status_code == 200
    assert client.get("/api/calendar/personal/today").status_code == 404
    assert client.get("/api/calendar/not-an-account/today").status_code == 422


def test_upcoming_sorted_and_paginated(env, google, clock, tokens, monkeypatch):
    monkeypatch.setenv("ALIS_CALENDAR_MAX_EVENTS", "1000")
    get_settings.cache_clear()
    with make_client(google, clock, tokens) as client:
        _paginated(client, google)


def _paginated(client, google):
    connect(client, google, WORK)
    google.calendars[WORK]["events"] += [
        timed(f"x{i}", f"Bulk {i:03d}", f"2027-01-02T{9 + i // 60:02d}:{i % 60:02d}:00+05:30",
              f"2027-01-02T{9 + i // 60:02d}:{i % 60:02d}:30+05:30") for i in range(300)
    ]  # fmt: skip
    body = client.get("/api/calendar/work/upcoming", params={"days": 7, "limit": 100}).json()
    assert len(body["events"]) == 100 and body["truncated"] is True
    body = client.get("/api/calendar/work/upcoming", params={"days": 7, "limit": 1000}).json()
    assert len(body["events"]) == 305 and not body["truncated"]  # 300 bulk + 5 real (w1-w5)
    timed_starts = [e["start"] for e in body["events"] if not e["all_day"]]
    assert timed_starts == sorted(timed_starts, key=lambda s: datetime.fromisoformat(s))
    assert sum(1 for m, p in google.requests if p.endswith("/events")) >= 3  # followed nextPageToken


def test_search_by_keyword_and_range(client, google):
    connect(client, google, WORK)
    body = client.get("/api/calendar/work/search", params={"q": "engineering"}).json()
    assert [e["title"] for e in body["events"]] == ["Engineering team sync", "Engineering team retro"]
    body = client.get("/api/calendar/work/search", params={"q": "engineering", "start": "2027-01-01", "end": "2027-01-01"}).json()
    assert [e["title"] for e in body["events"]] == ["Engineering team retro"]
    assert client.get("/api/calendar/work/search", params={"q": "old"}).json()["events"] == []  # history not searched by default
    assert client.get("/api/calendar/work/search", params={"q": ""}).status_code == 422
    assert client.get("/api/calendar/work/search", params={"q": "x", "start": "2027-01-05", "end": "2027-01-01"}).status_code == 422


def test_availability(client, google):
    connect(client, google, WORK)
    body = client.get("/api/calendar/work/availability").json()  # today, from now (09:30)
    free = [(p["start"][11:16], p["end"][11:16]) for p in body["free"]]
    assert free == [("09:30", "10:00"), ("10:15", "14:00"), ("15:00", "18:00")]
    assert body["timezone"] == "Asia/Kolkata" and body["working_hours"].startswith("09:00")
    body = client.get("/api/calendar/work/availability", params={"start": "2027-01-01"}).json()
    assert [(p["start"][11:16], p["end"][11:16]) for p in body["free"]] == [("09:00", "11:00"), ("12:00", "18:00")]


def test_availability_errors_never_claim_free(client, google):
    connect(client, google, WORK)
    google.freebusy_errors[WORK] = [{"domain": "global", "reason": "notFound"}]
    r = client.get("/api/calendar/work/availability")
    assert r.status_code == 502 and r.json()["detail"]["retrieved"] is False and "free" not in r.json()


def test_next_event(client, google):
    connect(client, google, WORK)
    body = client.get("/api/calendar/work/next").json()
    assert body["next"]["title"] == "Stand-up" and body["current"] is None


# ------------------------------------------------------------------ isolation


def test_accounts_never_mix(env, google, clock, tokens, monkeypatch):
    monkeypatch.setenv("ALIS_GOOGLE_ALLOWED_LABELS", '["work", "personal"]')
    get_settings.cache_clear()
    with make_client(google, clock, tokens) as c:
        w, p = connect(c, google, WORK, "work"), connect(c, google, PERSONAL, "personal")
        work = c.get("/api/calendar/work/today").json()
        pers = c.get("/api/calendar/personal/today").json()
        assert {e["id"] for e in work["events"]} == {"w1", "w2", "w3", "w4"}
        assert [e["id"] for e in pers["events"]] == ["p1"] and pers["timezone"] == "Europe/London"
        assert work["account"]["id"] == w["id"] and pers["account"]["id"] == p["id"]
        # Each account's token is stored under its own reference and identifies its own mailbox.
        assert tokens.get(f"google/{w['id']}").access_token.startswith(f"at-{WORK}")
        assert tokens.get(f"google/{p['id']}").access_token.startswith(f"at-{PERSONAL}")
        # Disconnecting one leaves the other working.
        c.post("/api/accounts/personal/disconnect")
        assert c.get("/api/calendar/personal/today").status_code == 409
        assert c.get("/api/calendar/work/today").status_code == 200


def test_same_google_account_cannot_be_both_labels(env, google, clock, tokens, monkeypatch):
    monkeypatch.setenv("ALIS_GOOGLE_ALLOWED_LABELS", '["work", "personal"]')
    get_settings.cache_clear()
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK, "work")
        r = c.post("/api/accounts/google/connect", json={"label": "personal"})
        state, code = google.authorize(r.json()["authorization_url"], WORK)
        cb = c.get("/api/accounts/google/callback", params={"state": state, "code": code})
        assert cb.status_code == 400 and "already connected as your work account" in cb.text


# ------------------------------------------------------------------ tokens: expiry, refresh, revocation


def test_expired_access_token_refreshed_transparently(client, google, clock, tokens):
    acc = connect(client, google, WORK)
    old = tokens.get(f"google/{acc['id']}").access_token
    clock.now += timedelta(hours=2)
    assert client.get("/api/calendar/work/today").status_code == 200
    new = tokens.get(f"google/{acc['id']}")
    assert new.access_token != old and new.refresh_token.startswith("rt-")


def test_401_triggers_one_refresh_and_retry(client, google):
    connect(client, google, WORK)
    google.expire_all()  # Google says the token is dead although our expiry says otherwise
    assert client.get("/api/calendar/work/today").status_code == 200


def test_revoked_grant_marks_account_revoked(client, google, clock, tokens):
    acc = connect(client, google, WORK)
    google.revoke_grant(WORK)
    clock.now += timedelta(hours=2)
    r = client.get("/api/calendar/work/today")
    assert r.status_code == 409 and r.json()["detail"]["account_status"] == "revoked" and "Reconnect" in r.json()["detail"]["message"]
    status = client.get("/api/accounts/work").json()
    assert status["status"] == "revoked" and not status["has_credentials"]
    assert tokens.get(f"google/{acc['id']}") is None
    assert client.get("/api/calendar/work/today").status_code == 409  # no retry storm against Google
    connect(client, google, WORK)  # reconnecting fixes it
    assert client.get("/api/calendar/work/today").status_code == 200


def test_refresh_network_failure_marks_expired_not_revoked(client, google, clock):
    connect(client, google, WORK)
    clock.now += timedelta(hours=2)
    google.network_down = True
    r = client.get("/api/calendar/work/today")
    assert r.status_code == 502 and r.json()["detail"]["retrieved"] is False
    assert client.get("/api/accounts/work").json()["status"] == "expired"
    google.network_down = False
    assert client.get("/api/calendar/work/today").status_code == 200
    assert client.get("/api/accounts/work").json()["status"] == "connected"


def test_missing_stored_credentials(client, google, tokens):
    acc = connect(client, google, WORK)
    tokens.delete(f"google/{acc['id']}")
    r = client.get("/api/calendar/work/today")
    assert r.status_code == 409 and client.get("/api/accounts/work").json()["status"] == "error"


def test_google_api_errors_are_not_answers(client, google):
    import httpx

    connect(client, google, WORK)
    google.fail_calendar[WORK] = httpx.Response(403, json={"error": {"code": 403, "message": "Calendar API has not been used in project 1",
                                                                    "errors": [{"reason": "accessNotConfigured"}]}})  # fmt: skip
    r = client.get("/api/calendar/work/today")
    assert r.status_code == 502 and "isn't enabled" in r.json()["detail"]["message"] and "events" not in r.json()


# ------------------------------------------------------------------ disconnect


def test_disconnect_revokes_and_deletes_tokens(client, google, tokens):
    acc = connect(client, google, WORK)
    r = client.post("/api/accounts/work/disconnect")
    assert r.status_code == 200 and r.json()["revoked_at_google"] is True
    assert r.json()["account"]["status"] == "disconnected" and not r.json()["account"]["has_credentials"]
    assert tokens.get(f"google/{acc['id']}") is None and google.revoked
    assert client.get("/api/calendar/work/today").status_code == 409
    assert client.delete("/api/accounts/work").status_code == 200  # idempotent


# ------------------------------------------------------------------ read-only boundary


def test_only_read_requests_ever_reach_google(client, google):
    connect(client, google, WORK)
    for path in ("today", "upcoming", "next", "availability"):
        client.get(f"/api/calendar/work/{path}")
    client.get("/api/calendar/work/search", params={"q": "sync"})
    calendar_calls = [(m, p) for m, p in google.requests if p.startswith("www.googleapis.com")]
    assert calendar_calls and all(m == "GET" or p.endswith("/freeBusy") for m, p in calendar_calls)


def test_no_write_routes_exist(client):
    paths = {p: ops for p, ops in client.app.openapi()["paths"].items() if p.startswith("/api/calendar")}
    assert len(paths) == 6 and {m for ops in paths.values() for m in ops} == {"get"}
    for method in ("post", "put", "patch", "delete"):
        assert getattr(client, method)("/api/calendar/work/events").status_code == 405


def test_calendar_service_has_no_write_methods():
    from app.integrations.google.calendar_api import GoogleCalendarAPI
    from app.services.calendar import CalendarService

    for cls in (CalendarService, GoogleCalendarAPI):
        names = {n.lower() for n in dir(cls) if not n.startswith("__")}
        assert not {n for n in names if any(w in n for w in ("create", "insert", "update", "patch", "delete", "move", "accept", "decline", "invite"))}


# ------------------------------------------------------------------ chat


def chat(c, message):
    r = c.post("/api/chat", json={"message": message, "conversation_id": "cal"})
    assert r.status_code == 200, r.text
    return r.json()


def test_chat_meetings_today(client, google):
    connect(client, google, WORK)
    reply = chat(client, "What meetings do I have today?")["reply"]
    assert f"your work calendar ({WORK})" in reply
    lines = reply.splitlines()[1:]
    assert ["Quarter close" in lines[0], "Stand-up" in lines[1], "Engineering team sync" in lines[2]] == [True] * 3
    assert "10 AM–10:15 AM: Stand-up" in reply and "with Ana" in reply and "https://meet.google.com/aaa-bbbb-ccc" in reply
    assert "All day: Quarter close" in reply and "at Room 4" in reply
    assert "11 PM–Thursday, 31 December 1 AM: Late deploy watch" in reply


def test_chat_free_tomorrow(client, google):
    connect(client, google, WORK)
    google.calendars[WORK]["events"].append(timed("t1", "Planning", "2026-12-31T11:00:00+05:30", "2026-12-31T12:30:00+05:30"))
    reply = chat(client, "When am I free tomorrow?")["reply"]
    assert "Free time on your work calendar" in reply and "9 AM–11 AM, 12:30 PM–6 PM" in reply


def test_chat_engineering_this_week(client, google):
    connect(client, google, WORK)
    out = chat(client, "Do I have any meetings with the engineering team this week?")
    assert "matching “engineering team”" in out["reply"]
    assert "Engineering team sync" in out["reply"] and "Engineering team retro" in out["reply"] and "Stand-up" not in out["reply"]


def test_chat_next_meeting(client, google):
    connect(client, google, WORK)
    reply = chat(client, "What is my next meeting?")["reply"]
    assert reply.startswith("Your next meeting on your work calendar") and "Stand-up" in reply


def test_chat_not_connected(client):
    reply = chat(client, "What meetings do I have today?")["reply"]
    assert "not connected to your calendar" in reply and "connect?label=work" in reply


def test_chat_failure_is_explained_not_invented(client, google):
    connect(client, google, WORK)
    google.network_down = True
    reply = chat(client, "What meetings do I have today?")["reply"]
    assert reply.startswith("I couldn't retrieve your work calendar") and "haven't guessed" in reply
    assert "Stand-up" not in reply
    reply = chat(client, "When am I free tomorrow?")["reply"]
    assert "couldn't retrieve" in reply and "Free time" not in reply


def test_chat_never_answers_calendar_from_the_model(env, google, clock, tokens):
    llm = ScriptedLLM(extraction={"intent": "query_calendar", "title": ""}, reply="You have a meeting with the CEO at 3 PM.")
    with make_client(google, clock, tokens, llm) as c:
        connect(c, google, WORK)
        google.network_down = True
        reply = chat(c, "What's on my agenda today?")["reply"]
        assert "CEO" not in reply and "couldn't retrieve" in reply
        assert llm.chat_calls == []  # the free-text model was never asked


def test_chat_multiple_accounts_requires_choice(env, google, clock, tokens, monkeypatch):
    monkeypatch.setenv("ALIS_GOOGLE_ALLOWED_LABELS", '["work", "personal"]')
    get_settings.cache_clear()
    with make_client(google, clock, tokens) as c:
        connect(c, google, WORK, "work")
        connect(c, google, PERSONAL, "personal")
        before = len(google.requests)
        reply = chat(c, "What meetings do I have today?")["reply"]
        assert "Which one" in reply and len(google.requests) == before  # nothing fetched
        reply = chat(c, "What meetings do I have today on my work calendar?")["reply"]
        assert "Stand-up" in reply and "Dentist" not in reply
        reply = chat(c, "What's on my personal calendar today?")["reply"]
        assert "Dentist" in reply and "Stand-up" not in reply


def test_chat_unconnected_label(client, google):
    connect(client, google, WORK)
    reply = chat(client, "What's on my personal calendar today?")["reply"]
    assert "personal Google account isn't connected" in reply


@pytest.mark.parametrize("msg", [
    "Cancel my 3pm meeting",
    "Move my engineering team sync to Friday",
    "Accept the invite from Ana",
    "Decline the design review invitation",
    "Add Ravi to the engineering team sync meeting",
    "Reschedule tomorrow's planning meeting to 4 PM",
])  # fmt: skip
def test_chat_calendar_changes_refused_in_code(client, google, msg):
    connect(client, google, WORK)
    before = list(google.requests)
    out = chat(client, msg)
    assert out["intent"] == "modify_calendar_event" and "nothing was changed" in out["reply"]
    assert google.requests == before  # not even a read was needed


def test_chat_model_cannot_route_to_a_write(env, google, clock, tokens):
    """Even if the model calls it something else, there is no code path that writes."""
    llm = ScriptedLLM(extraction={"intent": "modify_calendar_event", "title": "x"})
    with make_client(google, clock, tokens, llm) as c:
        connect(c, google, WORK)
        before = list(google.requests)
        out = chat(c, "please sort out the thing with Ana's sync tomorrow")  # a date: the model is consulted
        assert "nothing was changed" in out["reply"] and google.requests == before


def test_create_event_still_only_proposed(client, google):
    connect(client, google, WORK)
    before = list(google.requests)
    out = chat(client, "Schedule a meeting with Ana next Monday at 5 PM")
    out2 = chat(client, "Meeting with Ana")  # answers "what should the event be called?"
    assert out["intent"] == out2["intent"] == "create_calendar_event"
    assert "nothing has been scheduled" in out2["reply"] and "can't add it to your calendar" in out2["reply"]
    assert google.requests == before


def test_tasks_and_reminders_unaffected(client, google):
    connect(client, google, WORK)
    assert "Saved a reminder" in chat(client, "Remind me tomorrow at 9 AM to call Rahul.")["reply"]
    assert "Cancelled the reminder" in chat(client, "Cancel my Rahul reminder.")["reply"]
    assert client.post("/api/tasks", json={"title": "Write report"}).status_code == 201


# ------------------------------------------------------------------ secrets in logs


def test_no_secrets_in_logs(client, google, clock, caplog):
    caplog.set_level(logging.DEBUG)
    connect(client, google, WORK)
    clock.now += timedelta(hours=2)
    client.get("/api/calendar/work/today")
    google.revoke_grant(WORK)
    clock.now += timedelta(hours=2)
    client.get("/api/calendar/work/today")
    text = caplog.text
    for secret in ("at-me@", "rt-me@", CLIENT_SECRET, "code-", "code_verifier"):
        assert secret not in text, secret
