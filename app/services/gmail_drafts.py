"""Gmail drafts (Phase 9.1; replies and forwards since 9.2): create, inspect, and *propose* sending.
Nothing here sends.

- Creating a draft is the AUTO policy action `email.draft`: policy-checked, audited before and
  after (recipient count and body hash only, never the content), and it needs the account's
  `gmail_write` permission. It only puts a draft in your own Drafts folder.
- Proposing a send reads the draft from Gmail and prepares an `email.send` approval bound to the
  account, every recipient, the subject, the exact body and the draft id. Only the approval
  controller can run it, after you approve that exact message.
- Plain text only. Drafts with attachments, or without a plain-text part, can be inspected but
  not sent through ALIS (attachments are deferred to a later phase).
- Draft content is held in memory for one request; it is never stored in ALIS's database or logs.

Replies and forwards (Phase 9.2):
- The original is always fetched from the selected account's own mailbox by its Gmail id (a
  message of another account is simply not found there). Its thread, Message-ID, sender, subject
  and recipients come only from that Gmail response, never from the model or a caller; a caller's
  expected thread id is only checked against it.
- Reply / reply-all: recipients from Gmail's headers (gmail_reply.reply_recipients), Re: subject,
  In-Reply-To/References, created in the original's thread. Ambiguous recipients (mailing list)
  raise NeedsClarification instead of guessing.
- Forward: needs an explicit destination; a new thread with no reply headers; the forwarded part
  keeps the original sender, date and subject, clearly separated from your introduction. An
  original with attachments is refused: ALIS can't forward attachments yet, and silently dropping
  them is not acceptable.
- Every draft is read back from Gmail and checked (recipients, subject, body, thread, headers)
  before it is reported as ready. A mismatch is reported, never papered over.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.integrations.google.connector import GoogleConnector
from app.integrations.google.gmail_api import GmailUnavailable
from app.integrations.google.gmail_mime import (
    build_raw,
    message_id_for,
    normalise_body,
    parse_raw,
)
from app.integrations.google.gmail_parse import (
    ParsedMessage,
    decode_mime_header,
    headers_of,
    parse_message,
)
from app.integrations.google.gmail_reply import (
    AmbiguousRecipients,
    ReplyError,
    addresses,
    forward_subject,
    reply_recipients,
    reply_subject,
    thread_headers,
)
from app.integrations.google.gmail_write import DraftNotFound, GmailWriteAPI, safe_id
from app.security import payloads as P
from app.security.policy import ActionType
from app.services.approvals import ApprovalController, ApprovalOut
from app.services.errors import InvalidOperationError

logger = logging.getLogger(__name__)


class DraftIn(BaseModel):
    model_config = ConfigDict(extra="forbid")  # e.g. attachments: refused, never silently dropped

    to: list[str] = Field(default_factory=list, max_length=100)
    cc: list[str] = Field(default_factory=list, max_length=100)
    bcc: list[str] = Field(default_factory=list, max_length=100)
    subject: str = Field(min_length=1, max_length=998)
    body: str = Field(default="", max_length=100_000)


class DraftView(BaseModel):
    draft_id: str
    gmail_message_id: str | None
    account: str
    account_email: str | None
    sender: str
    to: list[str]
    cc: list[str]
    bcc: list[str]
    subject: str
    body: str | None
    has_html: bool
    attachments: list[str]
    sendable: bool  # plain text, no attachments: can be proposed for sending
    note: str
    sent: bool = False  # drafts are never sent by creating or viewing them
    # Phase 9.2: what kind of message this draft is, and what it answers or forwards.
    kind: Literal["new", "reply", "reply_all", "forward"] = "new"
    original: dict[str, Any] | None = None  # P.OriginalMessage, as read from Gmail
    thread_id: str | None = None  # the draft's thread as Gmail reports it
    in_reply_to: str | None = None
    references: list[str] = Field(default_factory=list)
    removed_own: list[str] = Field(default_factory=list)  # your own addresses left out of a reply-all
    via_list: bool = False


_GID = r"^[A-Za-z0-9_-]{1,128}$"


class ReplyIn(BaseModel):
    """A reply or reply-all. Recipients, subject, thread and headers are never accepted from the
    caller: they come from the original as Gmail returns it."""

    model_config = ConfigDict(extra="forbid")

    body: str = Field(min_length=1, max_length=100_000)
    expected_thread_id: str | None = Field(default=None, pattern=_GID)  # checked, never trusted
    quote: bool = False
    list_choice: Literal["sender", "list"] | None = None  # only when ALIS asked (mailing list)


class ForwardIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    to: list[str] = Field(min_length=1, max_length=100)  # explicit: never inferred from the original
    cc: list[str] = Field(default_factory=list, max_length=100)
    bcc: list[str] = Field(default_factory=list, max_length=100)
    intro: str = Field(default="", max_length=20_000)
    expected_thread_id: str | None = Field(default=None, pattern=_GID)


class SendIn(BaseModel):
    """What sending a draft means. Without a body: a new email (Phase 9.1)."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["email.send", "email.reply", "email.reply_all", "email.forward"] = "email.send"
    original_message_id: str | None = Field(default=None, pattern=_GID)  # required for reply/reply-all/forward


class SendProposal(ApprovalOut):
    """The approval to send a draft, plus a plain summary. Nothing has been sent."""

    draft_id: str
    original: dict[str, Any] | None = None
    recipients: dict[str, list[str]]
    approval_required: bool
    sent: bool = False


class NeedsClarification(InvalidOperationError):
    """ALIS won't guess: the user must choose (e.g. reply to the sender or to the mailing list)."""

    def __init__(self, message: str, options: dict[str, list[str]]) -> None:
        super().__init__(message)
        self.options = options


class DraftCheckFailed(InvalidOperationError):
    """The draft Gmail stored isn't what ALIS prepared. It was not sent and can't be sent through ALIS."""


FORWARD_MARKER = "---------- Forwarded message ---------"


def _clean(data: DraftIn | dict[str, Any]) -> dict[str, Any]:
    raw = data.model_dump() if isinstance(data, DraftIn) else dict(data)
    try:
        return P.validate_payload(ActionType.EMAIL_SEND, {k: raw.get(k) for k in ("to", "cc", "bcc", "subject", "body")
                                                          if raw.get(k) is not None})  # fmt: skip
    except (ValidationError, ValueError) as exc:
        msgs = exc.errors() if isinstance(exc, ValidationError) else [{"msg": str(exc), "loc": []}]
        raise InvalidOperationError("Invalid email: " + "; ".join(
            f"{'.'.join(str(x) for x in e.get('loc', []))}: {e.get('msg')}" for e in msgs[:5])) from None  # fmt: skip


class DraftService:
    def __init__(self, connector: GoogleConnector, api: GmailWriteAPI, approvals: ApprovalController,
                 send_enabled: bool) -> None:  # fmt: skip
        self.connector, self.api, self.approvals, self.send_enabled = connector, api, approvals, send_enabled

    def status(self, selector: str) -> dict:
        acc = self.connector.accounts.get(selector)
        return {
            "account": acc.label, "email": acc.email, "status": acc.status,
            "gmail_read": bool(acc.permissions.get("gmail")), "gmail_write": bool(acc.permissions.get("gmail_write")),
            "calendar": bool(acc.permissions.get("calendar")),
            "sending_enabled": self.send_enabled,
            "note": ("Drafts can be created; an email is sent only after you approve that exact message."
                     if self.send_enabled else
                     "Real sending is switched off (ALIS_GMAIL_SEND_ENABLED=false): approved sends are simulated."),
            "connect_write": f"/api/accounts/google/connect?label={acc.label}&permissions=gmail_write",
        }  # fmt: skip

    async def create(self, selector: str, data: DraftIn | dict[str, Any], conversation_id: str | None = None) -> DraftView:
        acc = self.connector.accounts.get(selector)
        self.connector.require(acc, "gmail_write")
        if not acc.email:
            raise InvalidOperationError("The account's address is unknown; reconnect it first.")
        clean = _clean(data)
        n = len(clean["to"]) + len(clean["cc"]) + len(clean["bcc"])
        with self.approvals.external_auto(ActionType.EMAIL_DRAFT, acc.id, conversation_id, recipients=n,
                                          body_sha256=P.body_digest(clean["body"])) as rec:  # fmt: skip
            raw = build_raw(acc.email, clean["to"], clean["cc"], clean["bcc"], clean["subject"], clean["body"],
                            message_id_for("draft", uuid.uuid4().hex, acc.email))  # fmt: skip
            d = await self.connector.call(acc, lambda t: self.api.create_draft(t, raw))
            rec.details = {"draft_id": str(d.get("id") or "")[:128], "recipients": n, "sent": False}
        logger.info("Created Gmail draft for %s account (%d recipient(s)); nothing sent.", acc.label, n)
        return self._view(acc, d.get("id"), (d.get("message") or {}).get("id"),
                          {**clean, "sender": acc.email, "message_id": None})  # fmt: skip

    async def get(self, selector: str, draft_id: str) -> DraftView:
        acc = self.connector.accounts.get(selector)
        if not (acc.permissions.get("gmail_write") or acc.permissions.get("gmail")):
            self.connector.require(acc, "gmail_write")
        d = await self.connector.call(acc, lambda t: self.api.get_draft(t, safe_id(draft_id), "raw"))
        m = d.get("message") or {}
        p = parse_raw(m.get("raw") or "")
        view = self._view(acc, d.get("id"), m.get("id"), {
            "sender": p.sender, "to": p.to, "cc": p.cc, "bcc": p.bcc, "subject": p.subject, "body": p.body,
            "has_html": p.has_html, "attachments": p.attachments})  # fmt: skip
        return view.model_copy(update={"thread_id": m.get("threadId"), "in_reply_to": p.in_reply_to,
                                       "references": p.references})  # fmt: skip

    def _view(self, acc, draft_id, message_id, f: dict[str, Any]) -> DraftView:
        attachments, has_html, body = list(f.get("attachments") or []), bool(f.get("has_html")), f.get("body")
        sendable = not attachments and body is not None and bool(f.get("to") or f.get("cc") or f.get("bcc"))
        if attachments:
            note = "This draft has attachments, which ALIS can't send yet. Send it from Gmail, or remove them."
        elif body is None:
            note = "This draft has no plain-text part, which ALIS needs in order to show you exactly what is sent."
        elif has_html:
            note = "Sent through ALIS, this goes as the plain-text version shown here (formatting is dropped)."
        else:
            note = "Draft only: nothing has been sent."
        return DraftView(draft_id=str(draft_id or ""), gmail_message_id=message_id, account=acc.label,
                         account_email=acc.email, sender=f.get("sender") or "", to=f.get("to") or [], cc=f.get("cc") or [],
                         bcc=f.get("bcc") or [], subject=f.get("subject") or "", body=body, has_html=has_html,
                         attachments=attachments, sendable=sendable, note=note)  # fmt: skip

    async def propose_send(self, selector: str, draft_id: str, conversation_id: str | None = None) -> ApprovalOut:
        """Prepare an approval for sending this draft exactly as it is now. Sends nothing."""
        acc0 = self.connector.accounts.get(selector)
        view = await self.get(selector, draft_id)
        for existing in self.approvals.open_sends_for_draft(acc0.id, view.draft_id):
            m = existing.payload.get("message") or {}
            same = (sorted(m.get("to") or []) == sorted(view.to) and sorted(m.get("cc") or []) == sorted(view.cc)
                    and sorted(m.get("bcc") or []) == sorted(view.bcc) and m.get("subject") == view.subject
                    and normalise_body(m.get("body")) == normalise_body(view.body))  # fmt: skip
            if same:
                return existing  # already prepared for exactly this content
        if not view.sendable:
            raise InvalidOperationError(view.note)
        if view.in_reply_to or view.references:  # never silently turn a reply into a new email
            raise InvalidOperationError("This draft is a reply; prepare it with action email.reply or email.reply_all "
                                        "and the original message id.")  # fmt: skip
        acc = self.connector.accounts.get(selector)
        if view.sender and acc.email and view.sender != acc.email.lower():
            raise InvalidOperationError("This draft is from a different address than the account; ALIS can't send it.")
        payload = {"to": view.to, "cc": view.cc, "bcc": view.bcc, "subject": view.subject, "body": view.body or "",
                   "draft_id": view.draft_id}  # fmt: skip
        return self.approvals.propose(ActionType.EMAIL_SEND, payload, acc.id, conversation_id,
                                      facts={"draft_message_id": view.gmail_message_id})  # fmt: skip


    # ---------- Phase 9.2: replies and forwards

    async def _original(self, acc, gmail_id: str, expected_thread: str | None) -> tuple[ParsedMessage, dict[str, str], dict]:
        """The original as the selected account's Gmail returns it, plus the bound facts about it."""
        self.connector.require(acc, "gmail")
        try:
            raw = await self.connector.call(acc, lambda t: self.connector.gmail.get_message(t, gmail_id, "full"))
        except ValueError:
            raise InvalidOperationError("That isn't a valid Gmail message id.") from None
        except GmailUnavailable as exc:
            if exc.http_status == 404:  # not in this account's mailbox (deleted, or another account's)
                raise InvalidOperationError(f"That email wasn't found in the {acc.label} account's mailbox.") from None
            raise
        m = parse_message(raw)
        h = headers_of(raw)
        if m.id != gmail_id:
            raise InvalidOperationError("Gmail returned a different message than the one asked for; nothing was prepared.")
        if "DRAFT" in m.labels:
            raise InvalidOperationError("That is one of your drafts, not a received or sent email.")
        try:
            th = thread_headers(m.id, m.thread_id, h, expected_thread)
        except ReplyError as exc:
            raise InvalidOperationError(str(exc)) from None
        sender = (addresses(h.get("from")) or [""])[0]
        if not sender:
            raise InvalidOperationError("The original email has no readable sender address.")
        original = P.OriginalMessage(
            gmail_id=m.id, thread_id=m.thread_id, message_id=th.in_reply_to, sender=sender,
            subject=_one_line(decode_mime_header(h.get("subject")))[:998], date=_one_line(h.get("date") or "")[:64],
        ).model_dump()  # fmt: skip
        return m, h, original

    async def verify_original(self, selector: str, original: dict[str, Any]) -> None:
        """The bound original must still be exactly what it was (same account, thread, headers)."""
        acc = self.connector.accounts.get(selector)
        _, _, now = await self._original(acc, original["gmail_id"], original["thread_id"])
        changed = [k for k in ("gmail_id", "thread_id", "message_id", "sender", "subject", "date") if now[k] != original.get(k)]
        if changed:
            raise InvalidOperationError("The original email is not the one this was prepared for (changed: "
                                        + ", ".join(changed) + "). Prepare it again.")  # fmt: skip

    async def create_reply(self, selector: str, gmail_id: str, body: str, *, mode: Literal["reply", "reply_all"] = "reply",
                           expected_thread: str | None = None, quote: bool = False,
                           list_choice: Literal["sender", "list"] | None = None,
                           conversation_id: str | None = None) -> DraftView:  # fmt: skip
        """A reply (or reply-all) draft in the original's thread. Sends nothing."""
        if mode not in ("reply", "reply_all"):
            raise InvalidOperationError("Unknown reply mode.")
        acc = self.connector.accounts.get(selector)
        self.connector.require(acc, "gmail_write")
        if not acc.email:
            raise InvalidOperationError("The account's address is unknown; reconnect it first.")
        m, h, original = await self._original(acc, gmail_id, expected_thread)
        try:
            rcpt = reply_recipients(h, {acc.email.lower()}, mode, list_choice)
        except AmbiguousRecipients as exc:
            raise NeedsClarification(str(exc), exc.options) from None
        except ReplyError as exc:
            raise InvalidOperationError(str(exc)) from None
        th = thread_headers(m.id, m.thread_id, h, original["thread_id"])
        text = body.replace("\r\n", "\n").rstrip()
        if not text.strip():
            raise InvalidOperationError("The reply is empty; tell me what it should say.")
        if quote:
            if m.truncated:
                raise InvalidOperationError("The original is too long to quote completely; reply without quoting it.")
            when = original["date"] or "an earlier date"
            quoted = "\n".join("> " + line if line else ">" for line in m.body_text.rstrip().split("\n"))
            text = f"{text}\n\nOn {when}, {original['sender']} wrote:\n{quoted}"
        action = ActionType.EMAIL_REPLY if mode == "reply" else ActionType.EMAIL_REPLY_ALL
        intended = self._validate(action, {
            "to": rcpt.to, "cc": rcpt.cc, "subject": reply_subject(original["subject"]), "body": text,
            "draft_id": "pending", "original": original, "thread_id": th.thread_id, "in_reply_to": th.in_reply_to,
            "references": th.references})  # fmt: skip
        view = await self._create_checked(acc, mode, intended, thread_id=th.thread_id, conversation_id=conversation_id)
        return view.model_copy(update={"removed_own": rcpt.removed_own, "via_list": rcpt.via_list})

    async def create_forward(self, selector: str, gmail_id: str, to: list[str], intro: str = "", *,
                             cc: list[str] | None = None, bcc: list[str] | None = None,
                             expected_thread: str | None = None, conversation_id: str | None = None) -> DraftView:  # fmt: skip
        """A forward draft in a new thread, to the explicitly given address(es). Sends nothing."""
        if not to:
            raise InvalidOperationError("Tell me the email address to forward it to.")
        acc = self.connector.accounts.get(selector)
        self.connector.require(acc, "gmail_write")
        if not acc.email:
            raise InvalidOperationError("The account's address is unknown; reconnect it first.")
        m, h, original = await self._original(acc, gmail_id, expected_thread)
        if m.attachments:
            names = ", ".join(a.filename or a.mime_type for a in m.attachments[:5])
            raise InvalidOperationError(
                f"That email has {len(m.attachments)} attachment(s) ({names}). ALIS can't forward attachments yet, "
                "and won't forward it without them. Forward it from Gmail instead.")  # fmt: skip
        if m.truncated:
            raise InvalidOperationError("That email is too long for ALIS to forward completely. Forward it from Gmail instead.")
        lines = [FORWARD_MARKER, f"From: {_one_line(h.get('from') or original['sender'])}",
                 f"Date: {original['date']}", f"Subject: {original['subject']}", f"To: {_one_line(h.get('to') or '')}"]  # fmt: skip
        if h.get("cc"):
            lines.append(f"Cc: {_one_line(h['cc'])}")
        forwarded = "\n".join(lines) + "\n\n" + m.body_text.rstrip()
        lead = intro.replace("\r\n", "\n").strip()
        text = f"{lead}\n\n{forwarded}" if lead else forwarded
        intended = self._validate(ActionType.EMAIL_FORWARD, {
            "to": to, "cc": cc or [], "bcc": bcc or [], "subject": forward_subject(original["subject"]), "body": text,
            "draft_id": "pending", "original": original})  # fmt: skip
        view = await self._create_checked(acc, "forward", intended, thread_id=None, conversation_id=conversation_id)
        if view.thread_id == original["thread_id"]:
            raise DraftCheckFailed(f"Gmail put the forward draft ({view.draft_id}) into the original conversation; "
                                   "it won't be sent through ALIS. Delete it in Gmail.")  # fmt: skip
        if m.body_format == "html":
            view = view.model_copy(update={"note": "The forwarded email is included as plain text (its formatting is dropped)."})
        return view

    @staticmethod
    def _validate(action: ActionType, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return P.validate_payload(action, payload)
        except (ValidationError, ValueError) as exc:
            msgs = exc.errors() if isinstance(exc, ValidationError) else [{"msg": str(exc), "loc": []}]
            raise InvalidOperationError("Invalid email: " + "; ".join(
                f"{'.'.join(str(x) for x in e.get('loc', []))}: {e.get('msg')}" for e in msgs[:5])) from None  # fmt: skip

    async def _create_checked(self, acc, kind: str, intended: dict[str, Any], thread_id: str | None,
                              conversation_id: str | None) -> DraftView:  # fmt: skip
        """Create the draft, then read it back from Gmail and check it is exactly what was intended."""
        n = len(intended["to"]) + len(intended["cc"]) + len(intended["bcc"])
        with self.approvals.external_auto(ActionType.EMAIL_DRAFT, acc.id, conversation_id, recipients=n, kind=kind,
                                          original=intended["original"]["gmail_id"],
                                          body_sha256=P.body_digest(intended["body"])) as rec:  # fmt: skip
            raw = build_raw(acc.email, intended["to"], intended["cc"], intended["bcc"], intended["subject"],
                            intended["body"], message_id_for("draft", uuid.uuid4().hex, acc.email),
                            in_reply_to=intended.get("in_reply_to"), references=intended.get("references") or ())  # fmt: skip
            d = await self.connector.call(acc, lambda t: self.api.create_draft(t, raw, thread_id))
            draft_id = str(d.get("id") or "")
            rec.details = {"draft_id": draft_id[:128], "recipients": n, "kind": kind, "sent": False,
                           "original": intended["original"]["gmail_id"],
                           "original_sha256": _origin_digest(intended["original"])}  # identity only, no content
        logger.info("Created Gmail %s draft for %s account (%d recipient(s)); nothing sent.", kind, acc.label, n)
        back = await self.connector.call(acc, lambda t: self.api.get_draft(t, safe_id(draft_id), "raw"))
        msg = back.get("message") or {}
        p = parse_raw(msg.get("raw") or "")
        got_thread = str(msg.get("threadId") or "")
        wrong = [f for f in ("to", "cc", "bcc") if sorted(intended[f]) != sorted(getattr(p, f))]
        if p.sender != acc.email.lower():
            wrong.append("from")
        if p.subject != intended["subject"]:
            wrong.append("subject")
        if normalise_body(p.body) != normalise_body(intended["body"]):
            wrong.append("body")
        if p.attachments or p.has_html:
            wrong.append("content type")
        if p.in_reply_to != intended.get("in_reply_to") or p.references != (intended.get("references") or []):
            wrong.append("reply headers")
        if thread_id is not None and got_thread != thread_id:
            wrong.append("thread")
        if back.get("id") != draft_id:
            wrong.append("draft id")
        if wrong:
            logger.warning("Gmail %s draft for %s account failed read-back: %s", kind, acc.label, ", ".join(wrong))
            raise DraftCheckFailed(f"Gmail stored the draft ({draft_id}) differently from what ALIS prepared "
                                   f"({', '.join(wrong)}). It was not sent and can't be sent through ALIS; "
                                   "check or delete it in Gmail.")  # fmt: skip
        view = self._view(acc, draft_id, msg.get("id"), {
            "sender": p.sender, "to": p.to, "cc": p.cc, "bcc": p.bcc, "subject": p.subject, "body": p.body,
            "has_html": p.has_html, "attachments": p.attachments})  # fmt: skip
        return view.model_copy(update={"kind": kind, "original": intended["original"], "thread_id": got_thread or None,
                                       "in_reply_to": p.in_reply_to, "references": p.references})  # fmt: skip



    # ---------- Phase 9.2: proposing a reply, reply-all or forward

    async def propose_threaded(self, selector: str, draft_id: str, action: ActionType, original_message_id: str,
                               conversation_id: str | None = None) -> ApprovalOut:  # fmt: skip
        """Prepare (not perform) sending a reply/reply-all/forward draft. The draft and the original are
        both read again from Gmail, and the draft must be exactly that kind of message for that original."""
        if action not in (ActionType.EMAIL_REPLY, ActionType.EMAIL_REPLY_ALL, ActionType.EMAIL_FORWARD):
            raise InvalidOperationError("Unknown kind of email.")
        acc = self.connector.accounts.get(selector)
        self.connector.require(acc, "gmail_write")
        if not acc.email:
            raise InvalidOperationError("The account's address is unknown; reconnect it first.")
        try:
            d = await self.connector.call(acc, lambda t: self.api.get_draft(t, safe_id(draft_id), "raw"))
        except DraftNotFound:
            raise InvalidOperationError("That draft doesn't exist any more (deleted, or already sent).") from None
        dm = d.get("message") or {}
        p = parse_raw(dm.get("raw") or "")
        thread = str(dm.get("threadId") or "")
        if p.attachments or p.body is None:
            raise InvalidOperationError("This draft has attachments or no plain-text part; ALIS can't send it.")
        if p.sender != acc.email.lower():
            raise InvalidOperationError("This draft is from a different address than the account; ALIS can't send it.")
        reply = action != ActionType.EMAIL_FORWARD
        kind = {ActionType.EMAIL_REPLY: "reply", ActionType.EMAIL_REPLY_ALL: "reply_all", ActionType.EMAIL_FORWARD: "forward"}[action]
        origin = self.approvals.draft_origin(acc.id, str(d.get("id") or ""))
        if not origin or origin.get("kind") != kind or origin.get("original") != original_message_id:
            raise InvalidOperationError(f"This draft wasn't prepared by ALIS as a {kind.replace('_', '-')} to that email. "
                                        "Nothing was prepared; create it again.")  # fmt: skip
        m, h, original = await self._original(acc, original_message_id, thread if reply else None)
        if origin.get("original_sha256") != _origin_digest(original):
            raise InvalidOperationError("The original email changed after this draft was prepared (its sender, subject, "
                                        "date, Message-ID or conversation). Nothing was prepared; create it again.")  # fmt: skip
        problems: list[str] = []
        payload: dict[str, Any] = {"to": p.to, "cc": p.cc, "bcc": p.bcc, "subject": p.subject, "body": p.body,
                                   "draft_id": str(d.get("id") or ""), "original": original}  # fmt: skip
        if reply:
            th = thread_headers(m.id, m.thread_id, h, thread)
            if p.in_reply_to != th.in_reply_to or p.references != th.references:
                problems.append("its reply headers don't answer that email")
            if p.subject != reply_subject(original["subject"]):
                problems.append("its subject isn't the reply subject")
            mode: Literal["reply", "reply_all"] = "reply" if action == ActionType.EMAIL_REPLY else "reply_all"
            try:
                options = [reply_recipients(h, {acc.email.lower()}, mode)]
            except AmbiguousRecipients:  # either choice is a legitimate reply to a list message
                options = [reply_recipients(h, {acc.email.lower()}, mode, c) for c in ("sender", "list")
                           if c == "sender" or h.get("list-post")]  # fmt: skip
            except ReplyError as exc:
                raise InvalidOperationError(str(exc)) from None
            match = next((o for o in options if sorted(o.to) == sorted(p.to) and sorted(o.cc) == sorted(p.cc)), None)
            if match is None:
                problems.append("its To/Cc aren't the " + ("reply" if mode == "reply" else "reply-all")
                                + " recipients of that email")  # fmt: skip
            payload |= {"thread_id": th.thread_id, "in_reply_to": th.in_reply_to, "references": th.references,
                        "reply_target": match.target if match else None, "via_list": bool(match and match.via_list)}
        else:
            if p.in_reply_to is not None or p.references:
                problems.append("it has reply headers")
            if not thread or thread == original["thread_id"]:
                problems.append("it is in the original conversation")
            if p.subject != forward_subject(original["subject"]):
                problems.append("its subject isn't the forward subject")
            if FORWARD_MARKER not in p.body or f"Subject: {original['subject']}" not in p.body:
                problems.append("it doesn't contain that email as forwarded content")
            if not p.to:
                problems.append("it has no To address")
        if problems:
            raise InvalidOperationError("This draft doesn't match a " + {ActionType.EMAIL_REPLY: "reply",
                ActionType.EMAIL_REPLY_ALL: "reply-all", ActionType.EMAIL_FORWARD: "forward"}[action]
                + " to that email (" + "; ".join(problems) + "). Nothing was prepared; create it again.")  # fmt: skip
        await self.verify_original(acc.id, original)
        clean = self._validate(action, payload)
        for existing in self.approvals.open_sends_for_draft(acc.id, clean["draft_id"]):
            em = existing.payload.get("message") or {}
            if existing.action_type == action.value and all(
                    (sorted(em.get(k) or []) == sorted(clean[k])) for k in ("to", "cc", "bcc")) and all(
                    em.get(k) == clean[k] for k in ("subject", "original", "thread_id", "in_reply_to", "references",
                                                    "reply_target", "via_list")
                    if k in clean) and normalise_body(em.get("body")) == normalise_body(clean["body"]):  # fmt: skip
                return existing  # already prepared for exactly this
        return self.approvals.propose(action, clean, acc.id, conversation_id, facts={"draft_message_id": dm.get("id")})

    def proposal(self, out: ApprovalOut) -> SendProposal:
        m = out.payload.get("message") or {}
        return SendProposal(**out.model_dump(), draft_id=str(m.get("draft_id") or ""), original=m.get("original"),
                            recipients={k: list(m.get(k) or []) for k in ("to", "cc", "bcc")},
                            approval_required=out.status == "pending")  # fmt: skip


def _one_line(v: str | None) -> str:
    return " ".join(str(v or "").split())


def _origin_digest(original: dict[str, Any]) -> str:
    """Identity of an original (ids, Message-ID, sender, subject, date) as a hash: kept in the audit
    log so a later proposal can tell the original changed, without storing any of it."""
    return P.body_digest(P.canonical({k: original.get(k) for k in
                                      ("gmail_id", "thread_id", "message_id", "sender", "subject", "date")}).decode())
