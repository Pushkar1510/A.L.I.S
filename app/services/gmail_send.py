"""Sending an approved email through Gmail (Phase 9.1). The approval controller is the only caller.

How a send runs (ApprovalController.execute -> _claim -> this executor):
1. Before anything goes to Google: the request is `executing` (committed), no other request for the
   same draft is in flight (8.3 guard + unique index), and the account still has the
   `gmail_write` permission.
2. The draft is read back and compared with what was approved (recipients, subject, body). Any
   difference, attachments, or a missing draft stops here: `ExecutionFailed`, nothing sent.
3. The draft is rewritten with exactly the approved content and the approval's deterministic
   Message-ID, and read back once more.
4. `drafts.send` is called once. Never retried by ALIS.

Everything that fails in steps 1-3 is a confirmed failure: the send request was never made.
In step 4, Google refusing (4xx), or the request never leaving this computer, is a confirmed
failure; a timeout, lost connection or 5xx after the request was sent is `outcome_unknown`.

What Google guarantees, and what it doesn't: Gmail removes a draft when it is sent, so the same
draft can't be sent twice. Gmail does not offer an idempotency key for sending and doesn't
promise to keep a client's Message-ID, so ALIS cannot guarantee exactly-once delivery; it
guarantees at-most-once *attempts* per approval and per draft, and never retries on its own.

Reconciliation (`reconcile`) only reports what it can prove:
- happened: a message in Sent carries this approval's Message-ID, or the draft's message now
  has the SENT label;
- not_happened: the draft still exists, unsent, at least RECONCILE_MIN_AGE after the send began
  (Gmail removes a draft when it sends it);
- unknown: anything else (e.g. the draft was deleted and nothing matching is in Sent).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from app.db.models import ApprovalRequest
from app.integrations.google.connector import GoogleConnector
from app.integrations.google.errors import (
    AccountUnavailable,
    CalendarUnavailable,
    GoogleNotConfigured,
)
from app.integrations.google.gmail_mime import build_raw, normalise_body, parse_raw
from app.integrations.google.gmail_write import (
    DraftNotFound,
    GmailWriteAPI,
    WriteRejected,
    WriteUncertain,
)
from app.security.policy import ActionType
from app.services.approvals import ExecutionFailed, Reconciled

logger = logging.getLogger(__name__)

RECONCILE_MIN_AGE = timedelta(minutes=10)


def differences(approved: dict[str, Any], parsed) -> list[str]:
    """Which approved fields the draft no longer matches (names only; never the content)."""
    diff = []
    for f in ("to", "cc", "bcc"):
        if sorted(approved.get(f) or []) != sorted(getattr(parsed, f)):
            diff.append(f)
    if (approved.get("subject") or "") != parsed.subject:
        diff.append("subject")
    if normalise_body(approved.get("body")) != normalise_body(parsed.body):
        diff.append("body")
    if parsed.attachments:
        diff.append("attachments")
    return diff


class GmailSendExecutor:
    def __init__(self, connector: GoogleConnector, api: GmailWriteAPI, loop: asyncio.AbstractEventLoop,
                 timeout: float = 120.0, clock=lambda: datetime.now(UTC)) -> None:  # fmt: skip
        self.connector, self.api, self.loop, self.timeout, self.clock = connector, api, loop, timeout, clock

    # The controller is synchronous (it runs in a worker thread); Google calls run on the app's loop.
    def _run(self, coro):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            coro.close()
            raise ExecutionFailed("Sending can't run on the event loop thread; nothing was sent.", public=True)
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return fut.result(self.timeout)
        except TimeoutError:
            fut.cancel()  # stop it at its next step; if the send was in flight, the outcome is unknown
            raise

    def execute(self, row: ApprovalRequest, idempotency_key: str) -> dict[str, Any]:
        if row.action_type != ActionType.EMAIL_SEND:
            raise ExecutionFailed("This executor only sends emails; nothing was sent.", public=True)
        return self._run(self._send(row, idempotency_key))

    def reconcile(self, row: ApprovalRequest, idempotency_key: str, started_at: datetime | None = None) -> Reconciled:
        return self._run(self._reconcile(row, started_at))

    # ------------------------------------------------------------------ send

    def _account(self, row: ApprovalRequest):
        msg, acc_info = row.payload["message"], row.payload["account"]
        acc = self.connector.accounts.get(acc_info["id"])
        if acc.id != row.account_id or (acc.email or "").lower() != (msg.get("from") or "").lower():
            raise ExecutionFailed("The account is no longer the one this email was approved for; nothing was sent.", public=True)
        return acc

    async def _send(self, row: ApprovalRequest, key: str) -> dict[str, Any]:
        msg = row.payload["message"]
        draft_id, message_id = msg.get("draft_id"), msg.get("message_id")
        if not draft_id or not message_id:
            raise ExecutionFailed("Only an approved Gmail draft can be sent; nothing was sent.", public=True)
        if msg.get("attachments"):
            raise ExecutionFailed("Attachments aren't supported yet; nothing was sent.", public=True)
        # Steps 1-3: any problem means the send request is never made.
        try:
            acc = self._account(row)
            self.connector.require(acc, "gmail_write")
            current = await self.connector.call(acc, lambda t: self.api.get_draft(t, draft_id, "raw"))
            diff = differences(msg, parse_raw(current["message"]["raw"]))
            if diff:
                raise ExecutionFailed(
                    f"The draft was changed after you approved it ({', '.join(diff)}); nothing was sent. "
                    "Review and approve it again.", public=True)  # fmt: skip
            raw = build_raw(msg["from"], msg["to"], msg["cc"], msg["bcc"], msg["subject"], msg["body"], message_id)
            await self.connector.call(acc, lambda t: self.api.update_draft(t, draft_id, raw))
            check = parse_raw((await self.connector.call(acc, lambda t: self.api.get_draft(t, draft_id, "raw")))["message"]["raw"])
            if differences(msg, check) or check.message_id != message_id:
                raise ExecutionFailed("The draft couldn't be prepared exactly as approved; nothing was sent.", public=True)
        except ExecutionFailed:
            raise
        except DraftNotFound:
            raise ExecutionFailed("The draft no longer exists (deleted, or already sent); nothing was sent by this request.", public=True) from None
        except Exception as exc:  # noqa: BLE001 - before the send request: certainly not sent
            raise ExecutionFailed(f"Nothing was sent: the draft couldn't be checked ({type(exc).__name__}).", public=True) from None
        # Step 4: exactly one send request.
        logger.info("Sending approved email %s (draft %s).", row.id, draft_id)
        try:
            sent = await self.connector.call(acc, lambda t: self.api.send_draft(t, draft_id))
        except WriteUncertain:
            raise  # may have been sent: outcome_unknown (never retried)
        except DraftNotFound:
            raise ExecutionFailed("The draft no longer exists (deleted, or already sent); nothing was sent by this request.", public=True) from None
        except (WriteRejected, AccountUnavailable, CalendarUnavailable, GoogleNotConfigured) as exc:
            # Refused by Google (4xx), never sent, or the token was rejected before processing.
            raise ExecutionFailed(f"Gmail did not send the email ({type(exc).__name__}).", public=True) from None
        return {"simulated": False, "external_call_made": True, "gmail_message_id": str(sent.get("id") or "")[:128],
                "thread_id": str(sent.get("threadId") or "")[:128], "message_id_header": message_id,
                "draft_id": draft_id, "idempotency_key": key}  # fmt: skip

    # ------------------------------------------------------------------ reconcile

    async def _reconcile(self, row: ApprovalRequest, started_at: datetime | None) -> Reconciled:
        msg = row.payload.get("message") or {}
        draft_id, message_id = msg.get("draft_id"), msg.get("message_id")
        if not draft_id or not message_id:
            return "unknown"
        acc = self._account(row)
        gmail = self.connector.gmail
        # Evidence it happened: our Message-ID in Sent ...
        if acc.permissions.get("gmail"):
            q = f"rfc822msgid:{message_id.strip('<>')}"
            found = await self.connector.call(acc, lambda t: gmail.list_messages(t, q=q, max_results=5))
            for ref in found.get("messages") or []:
                m = await self.connector.call(acc, lambda t, i=ref["id"]: gmail.get_message(t, i, "metadata"))
                headers = {h["name"].lower(): h["value"] for h in (m.get("payload") or {}).get("headers", [])}
                if headers.get("message-id", "").strip() == message_id and "SENT" in (m.get("labelIds") or []):
                    return "happened"
        # ... or the draft's own message now marked SENT.
        try:
            d = await self.connector.call(acc, lambda t: self.api.get_draft(t, draft_id, "minimal"))
        except DraftNotFound:
            dm = msg.get("draft_message_id")
            if dm and acc.permissions.get("gmail"):
                try:
                    m = await self.connector.call(acc, lambda t: gmail.get_message(t, dm, "minimal"))
                except CalendarUnavailable:
                    return "unknown"
                if "SENT" in (m.get("labelIds") or []) and "DRAFT" not in (m.get("labelIds") or []):
                    return "happened"
            return "unknown"  # gone, and nothing matching in Sent: deleted? Gmail rewrote the id? Can't tell.
        labels = (d.get("message") or {}).get("labelIds") or []
        if "SENT" in labels:
            return "happened"
        if started_at is not None:
            started = started_at if started_at.tzinfo else started_at.replace(tzinfo=UTC)
            if self.clock() - started >= RECONCILE_MIN_AGE:
                return "not_happened"  # still an unsent draft long after the attempt
        return "unknown"
