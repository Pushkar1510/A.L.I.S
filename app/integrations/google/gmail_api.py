"""The ONLY code that talks to the Gmail API, and it can only read.

Allowed: the profile, listing messages/threads, and getting one message or thread. Everything
else (send, drafts, modify/labels, trash/delete, batchModify, import/insert, settings, filters,
watch, and attachment downloads) raises ReadOnlyViolation before any network request.
The OAuth scope is also gmail.readonly, so Google would refuse a write anyway.
"""

from __future__ import annotations

import logging
import re

import httpx

from app.integrations.google.calendar_api import AuthExpired, _explain
from app.integrations.google.errors import CalendarUnavailable, ReadOnlyViolation

logger = logging.getLogger(__name__)

API_BASE = "https://gmail.googleapis.com/gmail/v1"
_ID = r"[A-Za-z0-9_-]{1,128}"
_ALLOWED: list[tuple[str, re.Pattern[str]]] = [
    ("GET", re.compile(r"^/users/me/profile$")),
    ("GET", re.compile(r"^/users/me/messages$")),
    ("GET", re.compile(rf"^/users/me/messages/{_ID}$")),
    ("GET", re.compile(r"^/users/me/threads$")),
    ("GET", re.compile(rf"^/users/me/threads/{_ID}$")),
]
_FORMATS = {"metadata", "full", "minimal", "raw"}  # raw: exact content for send reconciliation (read-only)
METADATA_HEADERS = ["From", "To", "Cc", "Subject", "Date", "Reply-To", "List-Unsubscribe", "Precedence", "Auto-Submitted",
                    "Message-ID", "In-Reply-To", "References", "List-Id", "List-Post"]


class GmailUnavailable(CalendarUnavailable):
    """Gmail data could not be retrieved. Callers must say so and never guess."""


def check_read_only(method: str, path: str) -> None:
    method = method.upper()
    if not any(m == method and rx.match(path) for m, rx in _ALLOWED):
        raise ReadOnlyViolation(f"Blocked {method} {path}: ALIS has read-only Gmail access.")


class GmailAPI:
    def __init__(self, http: httpx.AsyncClient, base: str = API_BASE) -> None:
        self.http, self.base = http, base

    async def _get(self, path: str, token: str, params=None) -> dict:
        check_read_only("GET", path)
        try:
            r = await self.http.get(self.base + path, params=params,
                                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})  # fmt: skip
        except httpx.TimeoutException:
            raise GmailUnavailable("Gmail didn't respond in time.", "timeout") from None
        except httpx.HTTPError as exc:
            raise GmailUnavailable(f"Couldn't reach Gmail ({type(exc).__name__}).", "network") from None
        if r.status_code == 401:
            raise AuthExpired()
        try:
            body = r.json()
        except ValueError:
            body = None
        if r.status_code != 200:
            err = (body or {}).get("error", {}) if isinstance(body, dict) else {}
            reason = str(((err.get("errors") or [{}])[0]).get("reason") or err.get("status") or f"http_{r.status_code}")[:64]
            message = str(err.get("message") or "")[:300]
            logger.warning("Gmail GET %s -> %s %s", path.split("/messages/")[0].split("/threads/")[0], r.status_code, reason)
            text = _explain(r.status_code, reason, message).replace("Google Calendar", "Gmail").replace("Calendar API", "Gmail API")
            if r.status_code == 404:
                text = "That email or conversation wasn't found in this mailbox."
            raise GmailUnavailable(text, reason, r.status_code)
        if not isinstance(body, dict):
            raise GmailUnavailable("Gmail returned a response ALIS couldn't read.", "invalid_response")
        return body

    async def profile(self, token: str) -> dict:
        return await self._get("/users/me/profile", token)

    async def list_messages(self, token: str, q: str | None = None, max_results: int = 20,
                            page_token: str | None = None, label_ids: list[str] | None = None) -> dict:  # fmt: skip
        params: list[tuple[str, str]] = [("maxResults", str(max(1, min(max_results, 100)))), ("includeSpamTrash", "false")]
        if q:
            params.append(("q", q))
        if page_token:
            params.append(("pageToken", page_token))
        for label in label_ids or []:
            params.append(("labelIds", label))
        return await self._get("/users/me/messages", token, params)

    async def get_message(self, token: str, message_id: str, fmt: str = "metadata") -> dict:
        return await self._get(f"/users/me/messages/{_safe_id(message_id)}", token, _format_params(fmt))

    async def get_thread(self, token: str, thread_id: str, fmt: str = "full") -> dict:
        return await self._get(f"/users/me/threads/{_safe_id(thread_id)}", token, _format_params(fmt))


def _safe_id(value: str) -> str:
    if not re.fullmatch(_ID, value or ""):
        raise ValueError("Invalid Gmail message or thread id.")
    return value


def _format_params(fmt: str) -> list[tuple[str, str]]:
    if fmt not in _FORMATS:
        raise ValueError("Invalid format.")
    params = [("format", fmt)]
    if fmt == "metadata":
        params += [("metadataHeaders", h) for h in METADATA_HEADERS]
    return params
