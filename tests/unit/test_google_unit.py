"""Phase 6 unit tests: OAuth state/PKCE, token storage, config, event parsing, availability, query parsing."""

import base64
import hashlib
import os
import stat
from datetime import UTC, date, datetime, time, timedelta
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.core.config import PROJECT_ROOT, Settings
from app.integrations.google.calendar_api import check_read_only
from app.integrations.google.errors import GoogleNotConfigured, InvalidGrant, OAuthFlowError, ReadOnlyViolation
from app.integrations.google.oauth import (
    SCOPE_CALENDAR_READONLY,
    ClientConfig,
    GoogleOAuth,
    OAuthStateStore,
    load_client_config,
    pkce_pair,
)
from app.integrations.google.tokens import FileTokenStore, GoogleTokens, MemoryTokenStore, make_token_store
from app.nlu.calendar_query import parse_calendar_query
from app.nlu.dates import resolve
from app.services.calendar import free_periods, merge, parse_event, working_windows

from .conftest import KOLKATA, NOW

T0 = datetime(2026, 12, 30, 4, 0, tzinfo=UTC)


class Clock:
    def __init__(self, t=T0):
        self.now = t

    def __call__(self):
        return self.now


# ------------------------------------------------------------------ OAuth state + PKCE


def test_pkce_pair_is_s256_and_valid_length():
    v, c = pkce_pair()
    assert 43 <= len(v) <= 128 and set(v) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
    assert c == base64.urlsafe_b64encode(hashlib.sha256(v.encode()).digest()).rstrip(b"=").decode()
    assert pkce_pair()[0] != v


def test_state_is_single_use():
    store = OAuthStateStore(Clock())
    p, _ = store.create("work")
    assert store.consume(p.state).label == "work"
    with pytest.raises(OAuthFlowError, match="already used or expired"):
        store.consume(p.state)


@pytest.mark.parametrize("bad", [None, "", "forged-state", "x" * 500])
def test_unknown_or_missing_state_rejected(bad):
    store = OAuthStateStore(Clock())
    store.create("work")
    with pytest.raises(OAuthFlowError) as e:
        store.consume(bad)
    assert e.value.code == "invalid_state"


def test_state_expires_after_ttl():
    clock = Clock()
    store = OAuthStateStore(clock)
    p, _ = store.create("work")
    clock.now += timedelta(minutes=10, seconds=1)
    with pytest.raises(OAuthFlowError):
        store.consume(p.state)


def test_state_store_is_bounded():
    store = OAuthStateStore(Clock())
    for _ in range(50):
        store.create("work")
    assert len(store) == OAuthStateStore.MAX_PENDING


def test_authorization_url_requests_only_calendar_readonly():
    oauth = GoogleOAuth(ClientConfig("cid", "secret"), "http://127.0.0.1:8000/cb", httpx.AsyncClient())
    q = {k: v[0] for k, v in parse_qs(urlsplit(oauth.authorization_url("st", "ch")).query).items()}
    assert q["scope"] == SCOPE_CALENDAR_READONLY
    assert q["code_challenge"] == "ch" and q["code_challenge_method"] == "S256" and q["state"] == "st"
    assert q["access_type"] == "offline" and q["redirect_uri"] == "http://127.0.0.1:8000/cb"
    assert "secret" not in oauth.authorization_url("st", "ch")  # the client secret never goes in a URL
    assert "gmail" not in q["scope"]


def _oauth_with(handler):
    return GoogleOAuth(ClientConfig("cid", "secret"), "http://127.0.0.1:8000/cb",
                       httpx.AsyncClient(transport=httpx.MockTransport(handler)), Clock())  # fmt: skip


async def test_exchange_validates_granted_scope():
    oauth = _oauth_with(lambda r: httpx.Response(200, json={
        "access_token": "a", "token_type": "Bearer", "expires_in": 3600, "refresh_token": "r", "scope": "openid"}))  # fmt: skip
    with pytest.raises(OAuthFlowError) as e:
        await oauth.exchange_code("code", "verifier")
    assert e.value.code == "scope_not_granted"


@pytest.mark.parametrize("body", [
    {"token_type": "Bearer", "expires_in": 3600},  # no access token
    {"access_token": "a", "token_type": "mac", "expires_in": 3600},
    {"access_token": "a", "token_type": "Bearer", "expires_in": -1},
    {"access_token": "a", "token_type": "Bearer"},
])  # fmt: skip
async def test_exchange_rejects_malformed_token_responses(body):
    oauth = _oauth_with(lambda r: httpx.Response(200, json={**body, "scope": SCOPE_CALENDAR_READONLY, "refresh_token": "r"}))
    with pytest.raises(OAuthFlowError, match="token response"):
        await oauth.exchange_code("code", "v")


async def test_exchange_requires_refresh_token():
    oauth = _oauth_with(lambda r: httpx.Response(200, json={
        "access_token": "a", "token_type": "Bearer", "expires_in": 3600, "scope": SCOPE_CALENDAR_READONLY}))  # fmt: skip
    with pytest.raises(OAuthFlowError) as e:
        await oauth.exchange_code("code", "v")
    assert e.value.code == "no_refresh_token"


async def test_refresh_keeps_refresh_token_and_computes_expiry():
    oauth = _oauth_with(lambda r: httpx.Response(200, json={
        "access_token": "new", "token_type": "Bearer", "expires_in": 3600, "scope": SCOPE_CALENDAR_READONLY}))  # fmt: skip
    t = await oauth.refresh("rt")
    assert t.access_token == "new" and t.refresh_token == "rt" and t.expires_at == T0 + timedelta(hours=1)


async def test_refresh_invalid_grant_is_distinct():
    oauth = _oauth_with(lambda r: httpx.Response(400, json={"error": "invalid_grant", "error_description": "revoked"}))
    with pytest.raises(InvalidGrant):
        await oauth.refresh("rt")


async def test_workspace_policy_error_is_explained_not_bypassed():
    oauth = _oauth_with(lambda r: httpx.Response(400, json={"error": "admin_policy_enforced"}))
    with pytest.raises(OAuthFlowError) as e:
        await oauth.exchange_code("code", "v")
    assert e.value.code == "admin_policy_enforced" and "administrator" in str(e.value)


async def test_network_error_message_has_no_secrets():
    def boom(r):
        raise httpx.ConnectError("boom", request=r)

    with pytest.raises(OAuthFlowError) as e:
        await _oauth_with(boom).refresh("super-secret-refresh-token")
    assert "super-secret" not in str(e.value) and e.value.code == "network_error"


# ------------------------------------------------------------------ client config


def test_client_config_from_env_or_file(tmp_path):
    s = Settings(google_client_id="cid", google_client_secret="sec")
    assert load_client_config(s) == ClientConfig("cid", "sec")
    f = tmp_path / "client_secret.json"
    f.write_text('{"installed": {"client_id": "fid", "client_secret": "fsec"}}')
    assert load_client_config(Settings(google_client_secrets_file=f)) == ClientConfig("fid", "fsec")


def test_client_config_missing():
    with pytest.raises(GoogleNotConfigured, match="isn't configured"):
        load_client_config(Settings())


def test_client_secret_hidden_in_settings_repr():
    s = Settings(google_client_id="cid", google_client_secret="topsecret")
    assert "topsecret" not in repr(s) and "topsecret" not in str(s.model_dump())


@pytest.mark.parametrize("uri", ["http://0.0.0.0:8000/cb", "http://192.168.1.5:8000/cb", "https://example.com/cb", "http://alis.local/cb"])
def test_redirect_uri_must_be_loopback(uri):
    with pytest.raises(ValueError, match="loopback"):
        Settings(google_redirect_uri=uri)


def test_token_dir_must_be_outside_repo():
    with pytest.raises(ValueError, match="outside the repository"):
        Settings(token_dir=PROJECT_ROOT / "data" / "tokens")


def test_personal_label_can_be_configured_but_unknown_labels_rejected():
    assert Settings(google_allowed_labels=["work", "personal"]).google_allowed_labels == ["work", "personal"]
    with pytest.raises(ValueError):
        Settings(google_allowed_labels=["boss"])


# ------------------------------------------------------------------ token storage


def _tokens():
    return GoogleTokens("access-secret", "refresh-secret", T0, [SCOPE_CALENDAR_READONLY])


def test_tokens_repr_never_shows_secrets():
    t = _tokens()
    assert "secret" not in repr(t) and "secret" not in str(t) and "secret" not in f"{t}"


def test_file_store_permissions_and_roundtrip(tmp_path):
    store = FileTokenStore(tmp_path / "alis")
    store.put("google/abc", _tokens())
    d = tmp_path / "alis" / "tokens"
    files = list(d.iterdir())
    assert len(files) == 1
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    assert stat.S_IMODE(d.stat().st_mode) == 0o700 and stat.S_IMODE((tmp_path / "alis").stat().st_mode) == 0o700
    got = store.get("google/abc")
    assert got.refresh_token == "refresh-secret" and got.expires_at == T0
    store.delete("google/abc")
    assert store.get("google/abc") is None and list(d.iterdir()) == []


def test_file_store_fixes_loose_permissions(tmp_path):
    store = FileTokenStore(tmp_path)
    store.put("google/x", _tokens())
    f = next((tmp_path / "tokens").iterdir())
    os.chmod(f, 0o644)
    store.get("google/x")
    assert stat.S_IMODE(f.stat().st_mode) == 0o600


@pytest.mark.parametrize("ref", ["../etc/passwd", "google/../../x", "a b", "", "x" * 200])
def test_credential_refs_are_validated(tmp_path, ref):
    for store in (FileTokenStore(tmp_path), MemoryTokenStore()):
        with pytest.raises(ValueError):
            store.put(ref, _tokens())


def test_file_mode_store_selected(tmp_path):
    assert make_token_store("file", tmp_path).name == "file"


# ------------------------------------------------------------------ read-only enforcement


@pytest.mark.parametrize("method,path", [
    ("POST", "/calendars/primary/events"), ("PUT", "/calendars/primary/events/e1"),
    ("PATCH", "/calendars/primary/events/e1"), ("DELETE", "/calendars/primary/events/e1"),
    ("POST", "/calendars/primary/events/e1/move"), ("POST", "/calendars/primary/events/quickAdd"),
    ("POST", "/calendars/primary/events/import"), ("POST", "/calendars/primary/events/watch"),
    ("POST", "/calendars/primary/acl"), ("DELETE", "/calendars/primary"), ("PUT", "/calendars/primary"),
    ("POST", "/calendars"), ("GET", "/calendars/primary/events/e1/instances/../../acl"),
    ("POST", "/users/me/calendarList"), ("POST", "/channels/stop"),
])  # fmt: skip
def test_write_requests_are_blocked(method, path):
    with pytest.raises(ReadOnlyViolation):
        check_read_only(method, path)


@pytest.mark.parametrize("method,path", [
    ("GET", "/calendars/primary"), ("GET", "/calendars/primary/events"), ("POST", "/freeBusy"),
    ("GET", "/users/me/settings/timezone"),
])  # fmt: skip
def test_reads_are_allowed(method, path):
    check_read_only(method, path)


# ------------------------------------------------------------------ event parsing

TZ = KOLKATA


def test_timed_event_converted_to_calendar_tz():
    ev = parse_event({"id": "1", "summary": "Sync", "start": {"dateTime": "2026-12-30T04:30:00Z"},
                      "end": {"dateTime": "2026-12-30T05:00:00Z"}}, TZ)  # fmt: skip
    assert ev.start == datetime(2026, 12, 30, 10, 0, tzinfo=TZ) and ev.start.utcoffset() == timedelta(hours=5, minutes=30)
    assert not ev.all_day


def test_naive_datetime_uses_event_timezone():
    ev = parse_event({"id": "1", "start": {"dateTime": "2026-12-30T09:00:00", "timeZone": "America/New_York"},
                      "end": {"dateTime": "2026-12-30T10:00:00", "timeZone": "America/New_York"}}, TZ)  # fmt: skip
    assert ev.start == datetime(2026, 12, 30, 14, 0, tzinfo=UTC)
    assert ev.title == "(No title)"


def test_all_day_end_date_is_exclusive_in_google():
    ev = parse_event({"id": "1", "summary": "Holiday", "start": {"date": "2026-12-31"}, "end": {"date": "2027-01-01"}}, TZ)
    assert ev.all_day and ev.start_date == ev.end_date == date(2026, 12, 31) and ev.start is None
    multi = parse_event({"id": "2", "summary": "Offsite", "start": {"date": "2026-12-30"}, "end": {"date": "2027-01-02"}}, TZ)
    assert (multi.start_date, multi.end_date) == (date(2026, 12, 30), date(2027, 1, 1))


def test_cancelled_and_malformed_events_dropped():
    assert parse_event({"id": "1", "status": "cancelled", "start": {"date": "2026-12-30"}}, TZ) is None
    assert parse_event({"id": "1", "start": {}}, TZ) is None
    assert parse_event({"id": "1", "start": {"dateTime": "not a date"}, "end": {}}, TZ) is None
    assert parse_event({"summary": "no id", "start": {"date": "2026-12-30"}}, TZ) is None


def test_attendees_links_and_my_response():
    ev = parse_event({
        "id": "1", "summary": "Design review", "location": "Room 4",
        "start": {"dateTime": "2026-12-30T10:00:00+05:30"}, "end": {"dateTime": "2026-12-30T11:00:00+05:30"},
        "hangoutLink": "https://meet.google.com/abc-defg-hij",
        "attendees": [
            {"email": "me@corp.example", "self": True, "responseStatus": "tentative"},
            {"email": "ana@corp.example", "displayName": "Ana", "responseStatus": "accepted", "organizer": True},
            {"email": "room4@resource.calendar.google.com", "resource": True},
        ],
    }, TZ)  # fmt: skip
    assert ev.meeting_link == "https://meet.google.com/abc-defg-hij" and ev.location == "Room 4"
    assert [a.email for a in ev.attendees] == ["me@corp.example", "ana@corp.example"] and ev.attendee_count == 2
    assert ev.my_response == "tentative"


def test_conference_entry_point_link_and_unsafe_links_ignored():
    base = {"id": "1", "start": {"dateTime": "2026-12-30T10:00:00+05:30"}, "end": {"dateTime": "2026-12-30T11:00:00+05:30"}}
    ev = parse_event({**base, "conferenceData": {"entryPoints": [{"entryPointType": "phone", "uri": "tel:+1"},
                                                                  {"entryPointType": "video", "uri": "https://zoom.us/j/1"}]}}, TZ)  # fmt: skip
    assert ev.meeting_link == "https://zoom.us/j/1"
    assert parse_event({**base, "hangoutLink": "javascript:alert(1)"}, TZ).meeting_link is None


def test_event_crossing_midnight_keeps_both_days():
    ev = parse_event({"id": "1", "start": {"dateTime": "2026-12-30T22:00:00+05:30"},
                      "end": {"dateTime": "2026-12-31T01:30:00+05:30"}}, TZ)  # fmt: skip
    s, e = ev.span(TZ)
    assert s.date() == date(2026, 12, 30) and e.date() == date(2026, 12, 31)


# ------------------------------------------------------------------ availability


def dt(h, m=0, d=30, tz=TZ):
    return datetime(2026, 12, d, h, m, tzinfo=tz)


def test_merge_overlapping_busy():
    assert merge([(dt(10), dt(11)), (dt(10, 30), dt(12)), (dt(14), dt(15)), (dt(15), dt(16))]) == [(dt(10), dt(12)), (dt(14), dt(16))]


def test_free_periods_between_meetings():
    free = free_periods([(dt(10), dt(11)), (dt(13), dt(14, 30))], [(dt(9), dt(18))])
    assert free == [(dt(9), dt(10)), (dt(11), dt(13)), (dt(14, 30), dt(18))]


def test_short_gaps_ignored_and_fully_busy_day():
    assert free_periods([(dt(9), dt(10)), (dt(10, 10), dt(18))], [(dt(9), dt(18))]) == []
    assert free_periods([(dt(8), dt(19))], [(dt(9), dt(18))]) == []
    assert free_periods([], [(dt(9), dt(18))]) == [(dt(9), dt(18))]


def test_busy_in_utc_against_local_windows():
    busy = [(datetime(2026, 12, 30, 4, 30, tzinfo=UTC), datetime(2026, 12, 30, 5, 30, tzinfo=UTC))]  # 10:00-11:00 IST
    assert free_periods(busy, [(dt(9), dt(12))]) == [(dt(9), dt(10)), (dt(11), dt(12))]


def test_working_windows_skip_weekend_and_respect_now():
    # Wed 30 Dec .. Mon 4 Jan
    w = working_windows(date(2026, 12, 30), date(2027, 1, 4), TZ, time(9), time(18), not_before=dt(13, 7))
    assert [x[0].date() for x in w] == [date(2026, 12, 30), date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 4)]
    assert w[0][0] == dt(13, 10)  # rounded up to 5 minutes, never in the past


def test_working_windows_across_dst():
    ny = ZoneInfo("America/New_York")
    w = working_windows(date(2027, 3, 12), date(2027, 3, 15), ny, time(9), time(18))
    assert [x[0].hour for x in w] == [9, 9]  # local 09:00 on both sides of the change
    assert w[0][0].utcoffset() == timedelta(hours=-5) and w[1][0].utcoffset() == timedelta(hours=-4)
    assert all(x[1] - x[0] == timedelta(hours=9) for x in w)


# ------------------------------------------------------------------ chat query parsing

TODAY = NOW.date()  # Tuesday 29 Dec 2026


def q(msg):
    return parse_calendar_query(msg, resolve(msg, NOW), TODAY)


def test_query_kinds():
    assert q("What meetings do I have today?").kind == "events"
    a = q("When am I free tomorrow?")
    assert a.kind == "availability" and a.start == a.end == date(2026, 12, 30) and a.span == "tomorrow"
    s = q("Do I have any meetings with the engineering team this week?")
    assert s.kind == "search" and s.keyword == "engineering team" and (s.start, s.end) == (TODAY, date(2027, 1, 3))
    assert q("What is my next meeting?").kind == "next"


def test_query_account_label():
    assert q("What's on my work calendar today?").account_label == "work"
    assert q("What meetings do I have today?").account_label is None
    assert q("Am I free tomorrow on my personal calendar?").account_label == "personal"


def test_search_without_dates_looks_ahead_not_back():
    s = q("Any meetings with Rahul?")
    assert s.kind == "search" and s.keyword == "Rahul" and s.start == TODAY and s.end == TODAY + timedelta(days=30)


def test_date_words_are_not_search_keywords():
    assert q("What meetings do I have for tomorrow?").kind == "events"
    assert q("Show my schedule for next week").kind == "events"


# ------------------------------------------------------------------ log redaction


def test_access_log_lines_are_redacted():
    import logging

    from app.core import logging_safety

    logging_safety.install()
    rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                            ("127.0.0.1:5000", "GET", "/api/accounts/google/callback?state=abc123&code=4/0Ab-secret&scope=x", "1.1", 200), None)  # fmt: skip
    logging.getLogger("uvicorn.access").filters[0].filter(rec)
    msg = rec.getMessage()
    assert "4/0Ab-secret" not in msg and "abc123" not in msg and "code=[redacted]" in msg and "scope=x" in msg


def test_redact_bearer_and_tokens():
    from app.core.logging_safety import redact

    assert redact("Authorization: Bearer ya29.abc-def") == "Authorization: Bearer [redacted]"
    assert redact("https://x/?access_token=zzz&q=1") == "https://x/?access_token=[redacted]&q=1"
