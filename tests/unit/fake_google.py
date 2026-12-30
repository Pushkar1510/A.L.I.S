"""A fake Google (OAuth + Calendar v3) on httpx.MockTransport. No network, no real credentials.

It checks what a real server would: PKCE (S256), client credentials, bearer tokens (each
token belongs to exactly one account), expiry, revoked refresh tokens. It records every
request so tests can assert that nothing but reads was sent.
"""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx

CLIENT_ID = "test-client.apps.googleusercontent.com"
CLIENT_SECRET = "test-secret-do-not-use"
READONLY = "https://www.googleapis.com/auth/calendar.readonly"


class FakeGoogle:
    def __init__(self, clock) -> None:
        self.clock = clock
        self.calendars: dict[str, dict] = {}  # email -> {"timeZone": ..., "events": [...]}
        self.codes: dict[str, tuple[str, str]] = {}  # code -> (email, challenge)
        self.access: dict[str, tuple[str, datetime]] = {}  # token -> (email, expires)
        self.refresh_tokens: dict[str, str] = {}  # token -> email
        self.revoked: list[str] = []
        self.requests: list[tuple[str, str]] = []
        self.fail_calendar: dict[str, httpx.Response] = {}  # email -> response to return
        self.freebusy_errors: dict[str, list] = {}
        self.granted_scope = READONLY
        self.network_down = False
        self.n = 0

    # ---------- setup helpers

    def add_calendar(self, email: str, tz: str = "Asia/Kolkata", events: list[dict] | None = None) -> None:
        self.calendars[email] = {"timeZone": tz, "events": list(events or [])}

    def authorize(self, auth_url: str, email: str) -> tuple[str, str]:
        """What the user's browser + Google consent screen do: returns (state, code)."""
        q = {k: v[0] for k, v in parse_qs(urlsplit(auth_url).query).items()}
        assert q["client_id"] == CLIENT_ID and q["code_challenge_method"] == "S256"
        assert q["scope"] == READONLY, q["scope"]
        self.n += 1
        code = f"code-{self.n}"
        self.codes[code] = (email, q["code_challenge"])
        return q["state"], code

    def expire_all(self) -> None:
        for t, (e, _) in list(self.access.items()):
            self.access[t] = (e, self.clock() - timedelta(seconds=1))

    def revoke_grant(self, email: str) -> None:
        for t, e in list(self.refresh_tokens.items()):
            if e == email:
                del self.refresh_tokens[t]

    # ---------- transport

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.requests.append((req.method, req.url.host + req.url.path))
        if self.network_down:
            raise httpx.ConnectError("network down", request=req)
        host, path = req.url.host, req.url.path
        if host == "oauth2.googleapis.com" and path == "/token":
            return self._token(dict((k, v[0]) for k, v in parse_qs(req.content.decode()).items()))
        if host == "oauth2.googleapis.com" and path == "/revoke":
            tok = parse_qs(req.content.decode())["token"][0]
            self.revoked.append(tok)
            self.refresh_tokens.pop(tok, None)
            self.access.pop(tok, None)
            return httpx.Response(200, json={})
        if host == "www.googleapis.com" and path.startswith("/calendar/v3/"):
            return self._calendar(req, path.removeprefix("/calendar/v3"))
        return httpx.Response(404, json={"error": "not found"})

    def _token(self, f: dict) -> httpx.Response:
        if f.get("client_id") != CLIENT_ID or f.get("client_secret") != CLIENT_SECRET:
            return httpx.Response(401, json={"error": "invalid_client"})
        if f["grant_type"] == "authorization_code":
            entry = self.codes.pop(f.get("code", ""), None)
            if entry is None:
                return httpx.Response(400, json={"error": "invalid_grant", "error_description": "Bad code"})
            email, challenge = entry
            calc = base64.urlsafe_b64encode(hashlib.sha256(f["code_verifier"].encode()).digest()).rstrip(b"=").decode()
            if calc != challenge:
                return httpx.Response(400, json={"error": "invalid_grant", "error_description": "PKCE mismatch"})
            self.n += 1
            rt = f"rt-{email}-{self.n}"
            self.refresh_tokens[rt] = email
            return self._issue(email, rt)
        if f["grant_type"] == "refresh_token":
            email = self.refresh_tokens.get(f.get("refresh_token", ""))
            if email is None:
                return httpx.Response(400, json={"error": "invalid_grant", "error_description": "Token has been expired or revoked."})
            return self._issue(email, None)
        return httpx.Response(400, json={"error": "unsupported_grant_type"})

    def _issue(self, email: str, refresh: str | None) -> httpx.Response:
        self.n += 1
        at = f"at-{email}-{self.n}"
        self.access[at] = (email, self.clock() + timedelta(seconds=3600))
        body = {"access_token": at, "token_type": "Bearer", "expires_in": 3599, "scope": self.granted_scope}
        if refresh:
            body["refresh_token"] = refresh
        return httpx.Response(200, json=body)

    def _who(self, req: httpx.Request) -> str | None:
        auth = req.headers.get("authorization", "")
        tok = auth.removeprefix("Bearer ")
        entry = self.access.get(tok)
        if entry is None or entry[1] <= self.clock():
            return None
        return entry[0]

    def _calendar(self, req: httpx.Request, path: str) -> httpx.Response:
        email = self._who(req)
        if email is None:
            return httpx.Response(401, json={"error": {"code": 401, "message": "Invalid Credentials", "errors": [{"reason": "authError"}]}})
        if email in self.fail_calendar:
            return self.fail_calendar[email]
        cal = self.calendars[email]
        if req.method == "GET" and path == "/calendars/primary":
            return httpx.Response(200, json={"kind": "calendar#calendar", "id": email, "summary": email, "timeZone": cal["timeZone"]})
        if req.method == "GET" and path == "/calendars/primary/events":
            p = req.url.params
            tmin, tmax = datetime.fromisoformat(p["timeMin"]), datetime.fromisoformat(p["timeMax"])
            q = (p.get("q") or "").lower().split()
            items = [e for e in cal["events"] if _overlaps(e, tmin, tmax, cal["timeZone"])]
            if q:
                items = [e for e in items if all(w in json.dumps(e).lower() for w in q)]
            items.sort(key=lambda e: _start(e, cal["timeZone"]))
            size, offset = int(p.get("maxResults", 250)), int(p.get("pageToken") or 0)
            page = items[offset : offset + size]
            body = {"kind": "calendar#events", "timeZone": cal["timeZone"], "items": page}
            if offset + size < len(items):
                body["nextPageToken"] = str(offset + size)
            return httpx.Response(200, json=body)
        if req.method == "POST" and path == "/freeBusy":
            b = json.loads(req.content)
            tmin, tmax = datetime.fromisoformat(b["timeMin"]), datetime.fromisoformat(b["timeMax"])
            if email in self.freebusy_errors:
                return httpx.Response(200, json={"calendars": {"primary": {"errors": self.freebusy_errors[email], "busy": []}}})
            busy = []
            for e in cal["events"]:
                if e.get("transparency") == "transparent" or "date" in e["start"] or not _overlaps(e, tmin, tmax, cal["timeZone"]):
                    continue
                s, en = datetime.fromisoformat(e["start"]["dateTime"]), datetime.fromisoformat(e["end"]["dateTime"])
                busy.append({"start": max(s, tmin).astimezone(UTC).isoformat().replace("+00:00", "Z"),
                             "end": min(en, tmax).astimezone(UTC).isoformat().replace("+00:00", "Z")})
            return httpx.Response(200, json={"kind": "calendar#freeBusy", "calendars": {"primary": {"busy": busy}}})
        return httpx.Response(403, json={"error": {"code": 403, "message": "Insufficient Permission", "errors": [{"reason": "insufficientPermissions"}]}})


def _start(e: dict, tz: str) -> datetime:
    from zoneinfo import ZoneInfo

    if "date" in e["start"]:
        return datetime.fromisoformat(e["start"]["date"]).replace(tzinfo=ZoneInfo(tz))
    return datetime.fromisoformat(e["start"]["dateTime"])


def _overlaps(e: dict, tmin: datetime, tmax: datetime, tz: str) -> bool:
    from zoneinfo import ZoneInfo

    if "date" in e["start"]:
        s = datetime.fromisoformat(e["start"]["date"]).replace(tzinfo=ZoneInfo(tz))
        en = datetime.fromisoformat(e["end"]["date"]).replace(tzinfo=ZoneInfo(tz))
    else:
        s, en = datetime.fromisoformat(e["start"]["dateTime"]), datetime.fromisoformat(e["end"]["dateTime"])
    return s < tmax and en > tmin


def timed(id_, title, start, end, **extra) -> dict:
    return {"id": id_, "status": "confirmed", "summary": title, "start": {"dateTime": start}, "end": {"dateTime": end}, **extra}


def all_day(id_, title, start_date, end_date_exclusive, **extra) -> dict:
    return {"id": id_, "status": "confirmed", "summary": title, "start": {"date": start_date}, "end": {"date": end_date_exclusive}, **extra}
