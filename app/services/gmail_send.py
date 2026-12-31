"""Sending an approved email through Gmail (Phase 9.1). The approval controller is the only caller.

How a send runs (ApprovalController.execute -> _claim -> this executor):
1. Before anything goes to Google: the request is `executing` (committed), no other request for the
   same draft is in flight (8.3 guard + unique index), and the account still has the
   `gmail_write` permission.
2. The draft is read back and compared with what was approved (recipients, subject, body). Any
   difference, attachments, or a missing draft stops here: `ExecutionFailed`, nothing sent.
3. The draft is rewritten with exactly the approved content and read back once more; every
   approved field (sender, recipients, subject, exact body, attachments, reply headers, thread)
   is verified again. Gmail replaces the Message-ID a client puts on a draft with its own (seen
   on a real mailbox), so ALIS's id isn't required to survive; the Message-ID Gmail assigned
   must be a single well-formed id, or nothing is sent.
4. The ids Gmail assigned to that exact version (its Message-ID, the draft's Gmail message
   id and its thread) are recorded in an append-only `send_prepared` audit event, committed on its own. If that
   fails (or there is no recorder), nothing is sent. The signed approval is never changed.
5. `drafts.send` is called once. Never retried by ALIS.

Everything that fails in steps 1-4 is a confirmed failure: the send request was never made.
In step 5, Google refusing (4xx), or the request never leaving this computer, is a confirmed
failure; a timeout, lost connection or 5xx after the request was sent is `outcome_unknown`.

What Google guarantees, and what it doesn't: Gmail removes a draft when it is sent, so the same
draft can't be sent twice. Gmail does not offer an idempotency key for sending and doesn't keep a
client's Message-ID, so ALIS cannot guarantee exactly-once delivery; it guarantees at-most-once
*attempts* per approval and per draft, and never retries on its own.

Reconciliation (`reconcile`, only when you ask; the same code after a restart) is read-only and
never resends. Gmail replaces the Message-ID *and* the Gmail message id again when it sends, so no
recorded id identifies the sent copy (seen on a real mailbox). See `_reconcile`:
- happened: exactly one SENT, non-draft message in the thread recorded in step 4, sent no earlier
  than the attempt's start minus CLOCK_SKEW, whose decoded content matches the approval in full
  (sender, exact To/Cc/Bcc, subject, `canonical_body`, no attachments or HTML) plus the action's
  rules (a reply: the original's thread and exact In-Reply-To/References; a forward: its own
  thread, no reply headers, the forwarded original), and the recorded draft is gone;
- not_happened: no such message, and the same draft still holds the same recorded message,
  unsent, at least RECONCILE_MIN_AGE after the attempt began;
- unknown: anything else.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from app.db.models import ApprovalRequest
from app.integrations.google.connector import GoogleConnector
from app.integrations.google.errors import (
    AccountUnavailable,
    CalendarUnavailable,
    GoogleNotConfigured,
)
from app.integrations.google.gmail_mime import (
    _MSGID,
    build_raw,
    parse_raw,
)
from app.integrations.google.gmail_write import (
    DraftNotFound,
    GmailWriteAPI,
    WriteRejected,
    WriteUncertain,
)
from app.security import payloads as P
from app.security.policy import ActionType
from app.services.approvals import ExecutionFailed, Reconciled
from app.services.errors import InvalidOperationError
from app.services.gmail_drafts import FORWARD_MARKER

logger = logging.getLogger(__name__)

RECONCILE_MIN_AGE = timedelta(minutes=10)
_MAX_CANDIDATES = 20  # more sent messages than this in one thread: don't decide
# A sent copy can't predate the attempt: its Gmail internalDate must be no earlier than the
# attempt's start (the first `execution_started` audit event) minus this allowance for clock
# differences between this computer and Google.
CLOCK_SKEW = timedelta(seconds=30)


_REPLIES = (ActionType.EMAIL_REPLY.value, ActionType.EMAIL_REPLY_ALL.value)
_THREADED_KINDS = frozenset({*_REPLIES, ActionType.EMAIL_FORWARD.value})


def thread_problems(action: str, approved: dict[str, Any], parsed, draft_thread: str | None) -> list[str]:
    """Phase 9.2: reply headers and thread placement the draft no longer matches (names only).
    email.send: only that the draft isn't a reply (Phase 9.1 checks otherwise unchanged)."""
    if action in _REPLIES:
        out = []
        if parsed.in_reply_to != approved.get("in_reply_to") or parsed.references != list(approved.get("references") or []):
            out.append("reply headers")
        if not draft_thread or draft_thread != approved.get("thread_id"):
            out.append("thread")
        return out
    if action == ActionType.EMAIL_FORWARD.value:
        out = []
        if parsed.in_reply_to is not None or parsed.references:
            out.append("reply headers")
        if not draft_thread or draft_thread == (approved.get("original") or {}).get("thread_id"):
            out.append("thread")
        o = approved.get("original") or {}
        body = parsed.body or ""
        if FORWARD_MARKER not in body or f"Subject: {o.get('subject', '')}" not in body:
            out.append("forwarded content")  # a forward must contain the email it says it forwards
        return out
    # A new email: a reply draft (In-Reply-To/References) is never sent as one with its headers dropped.
    if parsed.in_reply_to is not None or parsed.references:
        return ["reply headers"]
    return []


def canonical_body(text: str | None) -> str:
    """The body as compared, before sending and when reconciling: CRLF and lone CR become LF (MIME
    transport), then at most ONE trailing newline is dropped (Gmail adds one to a stored plain-text
    part). Nothing else: other whitespace, every word, number, name and date must be identical, and
    a shorter (truncated) body never matches."""
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return t.removesuffix("\n")


def differences(approved: dict[str, Any], parsed) -> list[str]:
    """Which approved fields the draft no longer matches (names only; never the content)."""
    diff = []
    for f in ("to", "cc", "bcc"):
        if sorted(approved.get(f) or []) != sorted(getattr(parsed, f)):
            diff.append(f)
    if (approved.get("subject") or "") != parsed.subject:
        diff.append("subject")
    if canonical_body(approved.get("body")) != canonical_body(parsed.body):
        diff.append("body")
    if parsed.attachments:
        diff.append("attachments")
    return diff


_GMAIL_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


class GmailSendExecutor:
    def __init__(self, connector: GoogleConnector, api: GmailWriteAPI, loop: asyncio.AbstractEventLoop,
                 timeout: float = 120.0, clock=lambda: datetime.now(UTC), drafts=None,
                 approvals=None) -> None:  # fmt: skip
        """`drafts` (DraftService) re-verifies the original of a reply or forward; without it only
        new emails (email.send) can be sent. `approvals` (ApprovalController) durably records the
        identifiers Gmail assigned to the prepared draft before the send request, and gives them
        back for reconciliation; without it nothing is sent."""
        self.connector, self.api, self.loop, self.timeout, self.clock = connector, api, loop, timeout, clock
        self.drafts, self.approvals = drafts, approvals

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
        if row.action_type not in P.DRAFT_ACTIONS:
            raise ExecutionFailed("This executor only sends emails; nothing was sent.", public=True)
        if row.action_type in _THREADED_KINDS and self.drafts is None:
            raise ExecutionFailed("Replies and forwards can't be verified here; nothing was sent.", public=True)
        if self.approvals is None:
            raise ExecutionFailed("Sending can't record what it sends here; nothing was sent.", public=True)
        # 1. Verify and prepare the exact approved draft version (no send request yet).
        acc, ids = self._run(self._prepare(row))
        # 2. Durably record the identifiers Gmail assigned to that version, before sending.
        try:
            self.approvals.record_send_prepared(row, **ids)
        except Exception as exc:  # noqa: BLE001 - without the record an uncertain outcome couldn't be checked
            logger.warning("Couldn't record send identifiers for %s (%s); not sending.", row.id, type(exc).__name__)
            raise ExecutionFailed("ALIS couldn't record the send before making it; nothing was sent.", public=True) from None
        # 3. Exactly one send request.
        return self._run(self._send_once(row, acc, ids, idempotency_key))

    def reconcile(self, row: ApprovalRequest, idempotency_key: str, started_at: datetime | None = None) -> Reconciled:
        return self._run(self._reconcile(row, started_at))

    # ------------------------------------------------------------------ send

    def _account(self, row: ApprovalRequest):
        msg, acc_info = row.payload["message"], row.payload["account"]
        acc = self.connector.accounts.get(acc_info["id"])
        if acc.id != row.account_id or (acc.email or "").lower() != (msg.get("from") or "").lower():
            raise ExecutionFailed("The account is no longer the one this email was approved for; nothing was sent.", public=True)
        return acc

    async def _prepare(self, row: ApprovalRequest) -> tuple[Any, dict[str, str]]:
        msg, action = row.payload["message"], str(row.action_type)
        draft_id, message_id = msg.get("draft_id"), msg.get("message_id")
        if not draft_id or not message_id:
            raise ExecutionFailed("Only an approved Gmail draft can be sent; nothing was sent.", public=True)
        threaded = action in _THREADED_KINDS
        if threaded and not msg.get("original"):
            raise ExecutionFailed("The approval doesn't identify the original email; nothing was sent.", public=True)
        reply = action in _REPLIES
        if msg.get("attachments"):
            raise ExecutionFailed("Attachments aren't supported yet; nothing was sent.", public=True)
        # Any problem here means the send request is never made.
        try:
            acc = self._account(row)
            self.connector.require(acc, "gmail_write")
            if threaded:  # the original must still be exactly what was approved, in this account and thread
                try:
                    await self.drafts.verify_original(acc.id, msg["original"])
                except InvalidOperationError as exc:
                    raise ExecutionFailed(f"{exc} Nothing was sent.", public=True) from None
                if reply and msg.get("thread_id") != msg["original"]["thread_id"]:
                    raise ExecutionFailed("The reply's thread doesn't match the original; nothing was sent.", public=True)
            current = await self.connector.call(acc, lambda t: self.api.get_draft(t, draft_id, "raw"))
            cm = current.get("message") or {}
            parsed = parse_raw(cm.get("raw") or "")
            diff = differences(msg, parsed) + thread_problems(action, msg, parsed, cm.get("threadId"))
            if diff:
                raise ExecutionFailed(
                    f"The draft was changed after you approved it ({', '.join(diff)}); nothing was sent. "
                    "Review and approve it again.", public=True)  # fmt: skip
            raw = build_raw(msg["from"], msg["to"], msg["cc"], msg["bcc"], msg["subject"], msg["body"], message_id,
                            in_reply_to=msg.get("in_reply_to") if reply else None,
                            references=msg.get("references") or () if reply else ())  # fmt: skip
            keep_thread = msg["thread_id"] if reply else None  # a reply must stay in its thread
            await self.connector.call(acc, lambda t: self.api.update_draft(t, draft_id, raw, keep_thread))
            after = (await self.connector.call(acc, lambda t: self.api.get_draft(t, draft_id, "raw")))["message"]
            check = parse_raw(after.get("raw") or "")
            if differences(msg, check) or thread_problems(action, msg, check, after.get("threadId")):
                raise ExecutionFailed("The draft couldn't be prepared exactly as approved; nothing was sent.", public=True)
            # Gmail replaces the Message-ID a client puts on a draft with its own (seen on a real
            # mailbox), so ALIS's id isn't required to survive: the content above is verified field by
            # field instead. The id Gmail assigned to this verified version is what will identify it
            # in Sent, so it must be usable, or nothing is sent.
            assigned, draft_msg = (check.message_id or "").strip(), str(after.get("id") or "")
            thread = str(after.get("threadId") or "")
            if not _MSGID.fullmatch(assigned) or not _GMAIL_ID.fullmatch(draft_msg) or not _GMAIL_ID.fullmatch(thread):
                raise ExecutionFailed("Gmail didn't give the prepared draft a usable identifier; nothing was sent.", public=True)
        except ExecutionFailed:
            raise
        except DraftNotFound:
            raise ExecutionFailed("The draft no longer exists (deleted, or already sent); nothing was sent by this request.", public=True) from None
        except Exception as exc:  # noqa: BLE001 - before the send request: certainly not sent
            raise ExecutionFailed(f"Nothing was sent: the draft couldn't be checked ({type(exc).__name__}).", public=True) from None
        return acc, {"draft_id": draft_id, "gmail_message_id_header": assigned, "draft_message_id": draft_msg,
                     "thread_id": thread, "alis_message_id": message_id}  # fmt: skip

    async def _send_once(self, row: ApprovalRequest, acc, ids: dict[str, str], key: str) -> dict[str, Any]:
        action, draft_id = str(row.action_type), ids["draft_id"]
        logger.info("Sending approved %s %s (draft %s).", action, row.id, draft_id)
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
                "thread_id": str(sent.get("threadId") or "")[:128],
                "message_id_header": ids["gmail_message_id_header"], "alis_message_id": ids["alis_message_id"],
                "draft_id": draft_id, "idempotency_key": key, "action": action}  # fmt: skip

    # ------------------------------------------------------------------ reconcile

    async def _reconcile(self, row: ApprovalRequest, started_at: datetime | None) -> Reconciled:
        """Read-only. Gmail replaces both the Message-ID and the Gmail message id when it sends a draft
        (seen on a real mailbox), so neither identifies the sent message. Evidence instead comes from
        the thread recorded before the send plus the content itself:
        - happened: exactly one message in the recorded thread is SENT, not a DRAFT, sent no earlier
          than the attempt's start minus CLOCK_SKEW, and passes every check (sender, exact
          To/Cc/Bcc, subject, canonical body, no attachments or HTML, and the action's own rules: a
          reply's thread and In-Reply-To/References; a forward's separate thread, no reply headers
          and the forwarded original); no message there is both SENT and DRAFT; and the recorded
          draft no longer exists (a match while it does is contradictory: unknown);
        - not_happened: no such message, and the same draft still exists holding the same recorded
          message, still an unsent draft, at least RECONCILE_MIN_AGE after the attempt began;
        - unknown: anything else (no record or start time, two matches, conflicting labels, a match
          while the draft still exists, a vanished draft with no match, a match that may simply not
          be visible yet, or too soon).
        ALIS's own Message-ID and the recorded draft Message-ID are never used as evidence."""
        msg, action = row.payload.get("message") or {}, str(row.action_type)
        draft_id = msg.get("draft_id")
        ev = self.approvals.send_evidence(row.id) if self.approvals is not None else None
        thread, draft_msg = str((ev or {}).get("thread_id") or ""), str((ev or {}).get("draft_message_id") or "")
        if not draft_id or not ev or ev.get("draft_id") != draft_id or not _GMAIL_ID.fullmatch(thread) \
                or not _GMAIL_ID.fullmatch(draft_msg):  # fmt: skip
            self._evidence(row, thread or None, {}, "unknown", "no usable pre-send record")
            return "unknown"
        if not isinstance(started_at, datetime):
            return self._evidence(row, thread, {}, "unknown", "attempt start time unknown")
        started = started_at if started_at.tzinfo else started_at.replace(tzinfo=UTC)
        acc = self._account(row)
        gmail = self.connector.gmail
        if not acc.permissions.get("gmail"):
            self._evidence(row, thread, {}, "unknown", "no Gmail read access")
            return "unknown"
        try:
            found = await self.connector.call(acc, lambda t: gmail.get_thread(t, thread, "minimal"))
        except CalendarUnavailable:
            found = {}  # not found (yet) or unreadable: no evidence either way
        messages = found.get("messages") or []
        conflict = any({"SENT", "DRAFT"} <= set(m.get("labelIds") or []) for m in messages)
        candidates = [m for m in messages if "SENT" in (m.get("labelIds") or []) and "DRAFT" not in (m.get("labelIds") or [])]
        checks: dict[str, list[str]] = {}
        for ref in candidates[:_MAX_CANDIDATES]:
            mid = str(ref.get("id") or "")
            if not _GMAIL_ID.fullmatch(mid):
                continue
            try:
                m = await self.connector.call(acc, lambda t, i=mid: gmail.get_message(t, i, "raw"))
            except CalendarUnavailable:
                checks[mid] = ["unreadable"]
                continue
            checks[mid] = sent_problems(action, msg, m, thread, not_before=started - CLOCK_SKEW)
        matches = [mid for mid, probs in checks.items() if not probs]
        if conflict:
            return self._evidence(row, thread, checks, "unknown", "a message is labelled both SENT and DRAFT")
        if len(candidates) > _MAX_CANDIDATES:
            return self._evidence(row, thread, checks, "unknown", "too many sent messages in the thread")
        if len(matches) > 1:
            return self._evidence(row, thread, checks, "unknown", "more than one sent message matches")
        try:
            d = await self.connector.call(acc, lambda t: self.api.get_draft(t, draft_id, "minimal"))
        except DraftNotFound:
            d = None  # Gmail removes a draft when it sends it
        if matches:  # exactly one match: proof only together with the draft being gone
            if d is not None:
                return self._evidence(row, thread, checks, "unknown", "a sent message matches but the draft still exists")
            return self._evidence(row, thread, checks, "happened", "exactly one sent message matches; draft gone", matches[0])
        if d is None:
            return self._evidence(row, thread, checks, "unknown", "draft gone and no matching sent message")
        dm = d.get("message") or {}
        labels = dm.get("labelIds") or []
        if dm.get("id") != draft_msg or "DRAFT" not in labels or "SENT" in labels:
            return self._evidence(row, thread, checks, "unknown", "draft changed since the attempt")
        if self.clock() - started >= RECONCILE_MIN_AGE:
            return self._evidence(row, thread, checks, "not_happened", "the prepared draft is still unsent")
        return self._evidence(row, thread, checks, "unknown", "too soon to tell")

    def _evidence(self, row: ApprovalRequest, thread: str | None, checks: dict[str, list[str]], decision: Reconciled,
                  reason: str, matched: str | None = None) -> Reconciled:  # fmt: skip
        """Append the evidence (ids, check names and the decision; never content). Best effort: it
        never changes the decision, which is recorded again by the controller."""
        if self.approvals is not None:
            self.approvals.record_reconcile_evidence(row, thread_id=thread, candidates=checks,
                                                     matched_message_id=matched, decision=decision, reason=reason)  # fmt: skip
        return decision


def _internal_date(value: Any) -> datetime | None:
    """Gmail's internalDate (milliseconds since the epoch, as a decimal string), or None."""
    if not isinstance(value, str | int) or isinstance(value, bool) or not re.fullmatch(r"\d{1,16}", str(value)):
        return None
    try:
        return datetime.fromtimestamp(int(value) / 1000, UTC)
    except (OverflowError, OSError, ValueError):
        return None


def sent_problems(action: str, approved: dict[str, Any], message: dict, thread: str, *,
                  not_before: datetime | None) -> list[str]:  # fmt: skip
    """Why a message from Gmail (format=raw) is not the sent copy of this approved email (names
    only). Decoded with the same parser, and compared with the same rules, as the prepared draft.
    `not_before`: the earliest time the copy can have been sent (None: no usable time, no match)."""
    labels = message.get("labelIds") or []
    if "SENT" not in labels or "DRAFT" in labels:
        return ["labels"]
    if message.get("threadId") != thread:
        return ["thread"]
    sent_at = _internal_date(message.get("internalDate"))
    if not_before is None or sent_at is None:
        return ["date"]
    if sent_at < not_before:
        return ["too old"]  # it was there before this attempt began
    raw = message.get("raw")
    if not raw:
        return ["no content"]
    try:
        parsed = parse_raw(raw)
    except Exception:  # noqa: BLE001 - undecodable: not evidence
        return ["undecodable"]
    probs = differences(approved, parsed) + thread_problems(action, approved, parsed, message.get("threadId"))
    if (parsed.sender or "").lower() != (approved.get("from") or "").lower():
        probs.append("sender")
    if parsed.has_html:
        probs.append("html")
    return probs
