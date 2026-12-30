"""The ONLY code that talks to the Google Calendar API, and it can only read.

Every request is checked against `_ALLOWED` before it is sent: a GET of a calendar, its event
list or the timezone setting, or the read-only free/busy query (which Google defines as a POST).
Anything else (insert, patch, update, delete, move, quickAdd, import, watch, ACL or settings
changes) raises ReadOnlyViolation without touching the network. The OAuth scope is also
`calendar.readonly`, so Google would refuse a write anyway: two independent locks.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from urllib.parse import quote

import httpx

from app.integrations.google.errors import CalendarUnavailable, ReadOnlyViolation

logger = logging.getLogger(__name__)

API_BASE = "https://www.googleapis.com/calendar/v3"
_ID = r"[^/?#]+"
_ALLOWED: list[tuple[str, re.Pattern[str]]] = [
    ("GET", re.compile(rf"^/calendars/{_ID}$")),
    ("GET", re.compile(rf"^/calendars/{_ID}/events$")),
    ("GET", re.compile(r"^/users/me/settings/timezone$")),
    ("POST", re.compile(r"^/freeBusy$")),  # a query, not a change
]


class AuthExpired(Exception):
    """401 from Google: the access token is no longer valid (refresh and retry once)."""


def check_read_only(method: str, path: str) -> None:
    method = method.upper()
    if not any(m == method and rx.match(path) for m, rx in _ALLOWED):
        raise ReadOnlyViolation(f"Blocked {method} {path}: ALIS has read-only calendar access.")


class GoogleCalendarAPI:
    def __init__(self, http: httpx.AsyncClient, base: str = API_BASE) -> None:
        self.http, self.base = http, base

    async def _request(self, method: str, path: str, token: str, *, params=None, json=None) -> dict:
        check_read_only(method, path)
        try:
            r = await self.http.request(
                method, self.base + path, params=params, json=json,
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            )  # fmt: skip
        except httpx.TimeoutException:
            raise CalendarUnavailable("Google Calendar didn't respond in time.", "timeout") from None
        except httpx.HTTPError as exc:
            raise CalendarUnavailable(f"Couldn't reach Google Calendar ({type(exc).__name__}).", "network") from None
        if r.status_code == 401:
            raise AuthExpired()
        try:
            body = r.json()
        except ValueError:
            body = None
        if r.status_code != 200:
            err = (body or {}).get("error", {}) if isinstance(body, dict) else {}
            errors = err.get("errors") or [{}]
            reason = str(errors[0].get("reason") or err.get("status") or f"http_{r.status_code}")[:64]
            message = str(err.get("message") or "")[:300]
            logger.warning("Google Calendar %s %s -> %s %s", method, path.split("/events")[0], r.status_code, reason)
            raise CalendarUnavailable(_explain(r.status_code, reason, message), reason, r.status_code)
        if not isinstance(body, dict):
            raise CalendarUnavailable("Google Calendar returned a response ALIS couldn't read.", "invalid_response")
        return body

    async def get_calendar(self, token: str, calendar_id: str = "primary") -> dict:
        return await self._request("GET", f"/calendars/{quote(calendar_id, safe='@.')}", token)

    async def list_events(
        self, token: str, calendar_id: str, time_min: datetime, time_max: datetime, *, q: str | None = None,
        page_token: str | None = None, max_results: int = 250, time_zone: str | None = None,
    ) -> dict:  # fmt: skip
        _aware(time_min, time_max)
        params = {
            "timeMin": time_min.isoformat(), "timeMax": time_max.isoformat(), "singleEvents": "true",
            "orderBy": "startTime", "maxResults": str(max(1, min(max_results, 2500))), "showDeleted": "false",
        }  # fmt: skip
        if q:
            params["q"] = q
        if page_token:
            params["pageToken"] = page_token
        if time_zone:
            params["timeZone"] = time_zone
        return await self._request("GET", f"/calendars/{quote(calendar_id, safe='@.')}/events", token, params=params)

    async def free_busy(self, token: str, calendar_ids: list[str], time_min: datetime, time_max: datetime, time_zone: str) -> dict:
        _aware(time_min, time_max)
        body = {"timeMin": time_min.isoformat(), "timeMax": time_max.isoformat(), "timeZone": time_zone,
                "items": [{"id": c} for c in calendar_ids]}  # fmt: skip
        return await self._request("POST", "/freeBusy", token, json=body)


def _aware(*values: datetime) -> None:
    for v in values:
        if v.tzinfo is None:
            raise ValueError("Calendar queries need timezone-aware datetimes.")


def _explain(status: int, reason: str, message: str) -> str:
    if reason in ("accessNotConfigured", "SERVICE_DISABLED") or "has not been used in project" in message:
        return "The Google Calendar API isn't enabled in your Google Cloud project (accessNotConfigured). Enable it in the Cloud Console."
    if status == 403 and reason in ("insufficientPermissions", "ACCESS_TOKEN_SCOPE_INSUFFICIENT"):
        return "ALIS doesn't have calendar read permission for this account (insufficientPermissions). Reconnect it."
    if status == 403 and reason in ("forbidden", "domainPolicy", "PERMISSION_DENIED"):
        return f"Google refused access ({reason}); your Workspace administrator may restrict Calendar API access."
    if status in (403, 429) and "rate" in reason.lower():
        return f"Google Calendar rate limit reached ({reason}); try again shortly."
    if status == 404:
        return "That calendar wasn't found for this account."
    if status >= 500:
        return f"Google Calendar had a server error ({status})."
    return f"Google Calendar returned an error ({status} {reason})."
