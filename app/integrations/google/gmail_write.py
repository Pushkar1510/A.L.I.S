"""The ONLY code that writes to Gmail, and it can only touch drafts (Phase 9.1; replies in a thread since 9.2).

Allowed: create a draft, read one, replace one's content, and send one. Nothing else: no
messages.send (every send goes through a draft that was reviewed and approved), no labels,
trash, delete, settings, filters or imports. Anything else raises ReadOnlyViolation before any
network request. Sending is called only by GmailSendExecutor, after the approval controller has
claimed an approved request (see app/services/gmail_send.py).

Failures are classified for the approval controller:
- WriteRejected: the request certainly had no effect (never sent, or refused by Google with a 4xx).
- WriteUncertain: it may have taken effect (timeout after sending, connection lost, 5xx).
Bodies and tokens never appear in logs or errors.
"""

from __future__ import annotations

import logging
import re

import httpx

from app.integrations.google.calendar_api import AuthExpired
from app.integrations.google.errors import ReadOnlyViolation
from app.integrations.google.gmail_api import API_BASE, GmailUnavailable

logger = logging.getLogger(__name__)

_ID = r"[A-Za-z0-9_-]{1,128}"
_ALLOWED: list[tuple[str, re.Pattern[str]]] = [
    ("POST", re.compile(r"^/users/me/drafts$")),
    ("GET", re.compile(rf"^/users/me/drafts/{_ID}$")),
    ("PUT", re.compile(rf"^/users/me/drafts/{_ID}$")),
    ("POST", re.compile(r"^/users/me/drafts/send$")),
]
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.UnsupportedProtocol)


class WriteRejected(GmailUnavailable):
    """The request certainly did not take effect."""


class WriteUncertain(GmailUnavailable):
    """The request may have taken effect; the outcome must be established, never assumed."""


class DraftNotFound(WriteRejected):
    """The draft doesn't exist (deleted, or already sent)."""


def check_drafts_only(method: str, path: str) -> None:
    method = method.upper()
    if not any(m == method and rx.match(path) for m, rx in _ALLOWED):
        raise ReadOnlyViolation(f"Blocked {method} {path}: ALIS may only create, read, update and send drafts.")


def safe_id(value: str) -> str:
    if not re.fullmatch(_ID, value or ""):
        raise ValueError("Invalid Gmail draft id.")
    return value


def _message(raw: str, thread_id: str | None) -> dict:
    msg: dict = {"raw": raw}
    if thread_id is not None:
        if not re.fullmatch(_ID, thread_id):
            raise ValueError("Invalid Gmail thread id.")
        msg["threadId"] = thread_id
    return msg


class GmailWriteAPI:
    def __init__(self, http: httpx.AsyncClient, base: str = API_BASE) -> None:
        self.http, self.base = http, base

    async def _request(self, method: str, path: str, token: str, json: dict | None = None, params=None) -> dict:
        check_drafts_only(method, path)
        kind = path.rsplit("/", 1)[-1] if path.endswith(("drafts", "send")) else "draft"
        try:
            r = await self.http.request(method, self.base + path, json=json, params=params,
                                        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})  # fmt: skip
        except _NOT_SENT as exc:  # the request never left this computer
            raise WriteRejected(f"Couldn't reach Gmail ({type(exc).__name__}); nothing was changed.", "network") from None
        except httpx.HTTPError as exc:  # sent, but no complete answer: it may have been processed
            if method == "GET":
                raise GmailUnavailable(f"Gmail didn't answer ({type(exc).__name__}).", "network") from None
            raise WriteUncertain(f"Gmail didn't confirm the request ({type(exc).__name__}).", "uncertain") from None
        if r.status_code == 401:
            raise AuthExpired()
        try:
            body = r.json()
        except ValueError:
            body = None
        if r.status_code in (200, 201):
            if not isinstance(body, dict):
                if method == "GET":
                    raise GmailUnavailable("Gmail returned a response ALIS couldn't read.", "invalid_response")
                raise WriteUncertain("Gmail accepted the request but its answer couldn't be read.", "invalid_response")
            return body
        err = (body or {}).get("error", {}) if isinstance(body, dict) else {}
        reason = str(((err.get("errors") or [{}])[0]).get("reason") or err.get("status") or f"http_{r.status_code}")[:64]
        logger.warning("Gmail %s %s -> %s %s", method, kind, r.status_code, reason)
        if r.status_code == 404:
            raise DraftNotFound("That draft doesn't exist any more (it was deleted or already sent).", "notFound", 404)
        if method == "GET":
            raise GmailUnavailable(f"Gmail refused to show the draft ({reason}).", reason, r.status_code)
        if r.status_code >= 500:
            raise WriteUncertain(f"Gmail reported an internal error ({r.status_code}); it may have been processed.",
                                 reason, r.status_code)  # fmt: skip
        if r.status_code == 403 and reason in ("insufficientPermissions", "PERMISSION_DENIED"):
            text = "ALIS doesn't have permission to manage Gmail drafts for this account."
        else:
            text = f"Gmail refused the request ({reason})."
        raise WriteRejected(text + " Nothing was changed.", reason, r.status_code)

    async def create_draft(self, token: str, raw: str, thread_id: str | None = None) -> dict:
        """`thread_id` (a reply, from the original as Gmail returned it) puts the draft in that
        thread; Gmail also needs matching In-Reply-To/References and subject. None: a new thread."""
        return await self._request("POST", "/users/me/drafts", token, json={"message": _message(raw, thread_id)})

    async def get_draft(self, token: str, draft_id: str, fmt: str = "raw") -> dict:
        if fmt not in ("raw", "full", "metadata", "minimal"):
            raise ValueError("Invalid format.")
        return await self._request("GET", f"/users/me/drafts/{safe_id(draft_id)}", token, params={"format": fmt})

    async def update_draft(self, token: str, draft_id: str, raw: str, thread_id: str | None = None) -> dict:
        """Replacing a reply's content must repeat its thread id, or Gmail may move it to a new thread."""
        d = safe_id(draft_id)
        return await self._request("PUT", f"/users/me/drafts/{d}", token, json={"id": d, "message": _message(raw, thread_id)})

    async def send_draft(self, token: str, draft_id: str) -> dict:
        """Sends the draft. Called only by GmailSendExecutor for a claimed, approved request."""
        return await self._request("POST", "/users/me/drafts/send", token, json={"id": safe_id(draft_id)})
