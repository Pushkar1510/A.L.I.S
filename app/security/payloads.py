"""Canonical, strictly validated action payloads and their integrity hash.

An approval is bound to the SHA-256 of the canonical JSON of {action, account, payload, approval
id, nonce}. The payload is produced by application code from these models (unknown fields are
rejected, addresses lower-cased, instants normalised to UTC), never from a model-written summary.
Changing any field, the account, or the action gives a different hash, so an approval can't be
carried over to anything other than what was reviewed.

An HMAC over the same canonical bytes, keyed with a per-installation secret kept outside the
repository and the database, makes a row edited directly in the database detectable.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from datetime import UTC, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.security.policy import ActionType

_EMAIL = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$")
_GOOGLE_ID = re.compile(r"^[A-Za-z0-9_@.-]{1,256}$")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


def _addresses(v: list[str]) -> list[str]:
    out: list[str] = []
    for a in v:
        a = str(a).strip().lower()
        if not _EMAIL.match(a) or len(a) > 254:
            raise ValueError(f"Not a valid email address: {a[:80]!r}")
        if a not in out:
            out.append(a)
    return out


def _no_control(v: str) -> str:
    if _CONTROL.search(v):
        raise ValueError("Control characters are not allowed.")
    return v


class Attachment(_Strict):
    id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    filename: str = Field(min_length=1, max_length=255)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0, le=25 * 1024 * 1024)


class _Mail(_Strict):
    to: list[str] = Field(default_factory=list, max_length=100)
    cc: list[str] = Field(default_factory=list, max_length=100)
    bcc: list[str] = Field(default_factory=list, max_length=100)
    subject: str = Field(default="", max_length=998)
    body: str = Field(default="", max_length=100_000)
    attachments: list[Attachment] = Field(default_factory=list, max_length=20)

    _a = field_validator("to", "cc", "bcc")(_addresses)
    _s = field_validator("subject")(_no_control)

    @field_validator("subject")
    @classmethod
    def _one_line(cls, v: str) -> str:
        if "\r" in v or "\n" in v:  # a header value: a line break would start a new header
            raise ValueError("The subject must be a single line.")
        return v

    @field_validator("body")
    @classmethod
    def _body(cls, v: str) -> str:
        if _CONTROL.search(v.replace("\t", "")):
            raise ValueError("Control characters are not allowed in the body.")
        return v.replace("\r\n", "\n")

    @model_validator(mode="after")
    def _someone(self):
        if not (self.to or self.cc or self.bcc):
            raise ValueError("At least one recipient is required.")
        return self


class EmailSend(_Mail):
    subject: str = Field(min_length=1, max_length=998)
    # Phase 9.1: the Gmail draft to send. Real sending always goes through a draft.
    draft_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$")


_MSGID = re.compile(r"^<[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,200}@[A-Za-z0-9.\[\]:-]{1,255}>$")
_DRAFT_ID = r"^[A-Za-z0-9_-]{1,128}$"


def _msgid(v: str) -> str:
    if not _MSGID.match(v):
        raise ValueError("Not a valid Message-ID.")
    return v


class OriginalMessage(_Strict):
    """The message being answered or forwarded, as ALIS itself read it from Gmail (Phase 9.2).
    Never taken from the model or a caller: DraftService fills it from the Gmail API response."""

    gmail_id: str = Field(pattern=_GOOGLE_ID.pattern)
    thread_id: str = Field(pattern=_GOOGLE_ID.pattern)
    message_id: str = Field(max_length=998)  # its RFC 5322 Message-ID header
    sender: str = Field(min_length=1, max_length=320)
    subject: str = Field(default="", max_length=998)
    date: str = Field(default="", max_length=64)

    _m = field_validator("message_id")(_msgid)
    _c = field_validator("sender", "subject", "date")(_no_control)

    @field_validator("sender", "subject", "date")
    @classmethod
    def _single(cls, v: str) -> str:
        if "\r" in v or "\n" in v:
            raise ValueError("Header values must be a single line.")
        return v


class EmailReply(_Mail):
    """Reply to the sender (Reply-To, else From). Always prepared as a Gmail draft in the thread."""

    subject: str = Field(min_length=1, max_length=998)
    draft_id: str = Field(pattern=_DRAFT_ID)
    original: OriginalMessage
    thread_id: str = Field(pattern=_GOOGLE_ID.pattern)
    in_reply_to: str = Field(max_length=998)  # header value: the original's Message-ID
    references: list[str] = Field(min_length=1, max_length=100)
    # Who the reply is addressed to (Phase 9.2), as ALIS determined it from Gmail's headers; shown
    # on the review page and bound like everything else.
    reply_target: Literal["sender", "reply_to", "list", "own_recipients"] | None = None
    via_list: bool = False

    _r = field_validator("in_reply_to")(_msgid)

    @field_validator("references")
    @classmethod
    def _refs(cls, v: list[str]) -> list[str]:
        for x in v:
            _msgid(x)
        if len(set(v)) != len(v):
            raise ValueError("References must not repeat a Message-ID.")
        return v

    @model_validator(mode="after")
    def _threaded(self):
        # The reply headers must describe exactly the original message and its thread.
        if self.thread_id != self.original.thread_id:
            raise ValueError("The thread doesn't match the original message's thread.")
        if self.in_reply_to != self.original.message_id or self.references[-1] != self.in_reply_to:
            raise ValueError("In-Reply-To and References must end with the original Message-ID.")
        return self


class EmailReplyAll(EmailReply):
    """Reply to the sender and every other recipient: a distinct action, never merged with a reply."""


class EmailForward(_Mail):
    """Forward as a new message in a new thread: no thread or reply headers can be given."""

    subject: str = Field(min_length=1, max_length=998)
    draft_id: str = Field(pattern=_DRAFT_ID)
    original: OriginalMessage


# Draft-based email actions: at most one may be in flight per (account, draft).
DRAFT_ACTIONS = frozenset({ActionType.EMAIL_SEND, ActionType.EMAIL_REPLY, ActionType.EMAIL_REPLY_ALL,
                           ActionType.EMAIL_FORWARD})  # fmt: skip


def _utc(v: datetime) -> datetime:
    if v.tzinfo is None:
        raise ValueError("Times must include a timezone offset.")
    return v.astimezone(UTC)


def _tz(v: str) -> str:
    try:
        ZoneInfo(v)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"Unknown timezone: {v[:64]!r}") from None
    return v


class EventFields(_Strict):
    title: str = Field(min_length=1, max_length=300)
    start: datetime
    end: datetime
    timezone: str
    location: str | None = Field(default=None, max_length=500)
    description: str | None = Field(default=None, max_length=8000)
    attendees: list[str] = Field(default_factory=list, max_length=200)

    _a = field_validator("attendees")(_addresses)
    _t = field_validator("start", "end")(_utc)
    _z = field_validator("timezone")(_tz)
    _c = field_validator("title")(_no_control)

    @model_validator(mode="after")
    def _order(self):
        if self.end <= self.start:
            raise ValueError("The event must end after it starts.")
        return self


class EventChanges(_Strict):
    title: str | None = Field(default=None, min_length=1, max_length=300)
    start: datetime | None = None
    end: datetime | None = None
    timezone: str | None = None
    location: str | None = Field(default=None, max_length=500)
    description: str | None = Field(default=None, max_length=8000)
    attendees: list[str] | None = Field(default=None, max_length=200)

    @field_validator("attendees")
    @classmethod
    def _a(cls, v):
        return None if v is None else _addresses(v)

    @field_validator("start", "end")
    @classmethod
    def _t(cls, v):
        return None if v is None else _utc(v)

    @field_validator("timezone")
    @classmethod
    def _z(cls, v):
        return None if v is None else _tz(v)

    @model_validator(mode="after")
    def _some(self):
        if not self.model_dump(exclude_none=True):
            raise ValueError("At least one field must change.")
        if self.start and self.end and self.end <= self.start:
            raise ValueError("The event must end after it starts.")
        return self


class CalendarCreate(_Strict):
    calendar_id: str = Field(default="primary", pattern=_GOOGLE_ID.pattern)
    event: EventFields
    notify_attendees: bool = False


class CalendarModify(_Strict):
    calendar_id: str = Field(default="primary", pattern=_GOOGLE_ID.pattern)
    event_id: str = Field(pattern=_GOOGLE_ID.pattern)
    event_title: str = Field(min_length=1, max_length=300)  # as shown when reviewing
    changes: EventChanges
    notify_attendees: bool = False


class CalendarCancel(_Strict):
    calendar_id: str = Field(default="primary", pattern=_GOOGLE_ID.pattern)
    event_id: str = Field(pattern=_GOOGLE_ID.pattern)
    event_title: str = Field(min_length=1, max_length=300)
    start: datetime
    notify_attendees: bool = True

    _t = field_validator("start")(_utc)


class CalendarRespond(_Strict):
    calendar_id: str = Field(default="primary", pattern=_GOOGLE_ID.pattern)
    event_id: str = Field(pattern=_GOOGLE_ID.pattern)
    event_title: str = Field(min_length=1, max_length=300)
    response: Literal["accepted", "declined", "tentative"]


class ExternalDelete(_Strict):
    resource: Literal["email", "calendar_event"]
    resource_id: str = Field(pattern=_GOOGLE_ID.pattern)
    description: str = Field(min_length=1, max_length=300)


class TaskDelete(_Strict):
    task_id: int = Field(ge=1)


class ReminderDelete(_Strict):
    reminder_id: int = Field(ge=1)


PAYLOADS: dict[ActionType, type[_Strict]] = {
    ActionType.EMAIL_SEND: EmailSend,
    ActionType.EMAIL_REPLY: EmailReply,
    ActionType.EMAIL_REPLY_ALL: EmailReplyAll,
    ActionType.EMAIL_FORWARD: EmailForward,
    ActionType.CALENDAR_CREATE: CalendarCreate,
    ActionType.CALENDAR_MODIFY: CalendarModify,
    ActionType.CALENDAR_CANCEL: CalendarCancel,
    ActionType.CALENDAR_RESPOND: CalendarRespond,
    ActionType.EXTERNAL_DELETE: ExternalDelete,
    ActionType.TASK_DELETE: TaskDelete,
    ActionType.REMINDER_DELETE: ReminderDelete,
}


def validate_payload(action: ActionType, raw: dict[str, Any]) -> dict[str, Any]:
    """The canonical JSON-ready payload for `action`, or ValueError/ValidationError."""
    model = PAYLOADS.get(action)
    if model is None:
        raise ValueError(f"{action.value} has no approvable payload.")
    if not isinstance(raw, dict):
        raise ValueError("The payload must be an object.")
    return model.model_validate(raw).model_dump(mode="json")


def canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def binding(approval_id: str, action: str, account_id: str | None, payload: dict, nonce: str) -> dict:
    return {"v": 1, "approval_id": approval_id, "action": action, "account_id": account_id, "payload": payload, "nonce": nonce}


def payload_hash(approval_id: str, action: str, account_id: str | None, payload: dict, nonce: str) -> str:
    return hashlib.sha256(canonical(binding(approval_id, action, account_id, payload, nonce))).hexdigest()


def body_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Signer:
    """HMAC-SHA256 with a secret that never enters the database, the repository or a response."""

    def __init__(self, key: bytes) -> None:
        if len(key) < 32:
            raise ValueError("The approval key must be at least 32 bytes.")
        self._key = key

    def sign_state(self, state: dict[str, Any]) -> str:
        """HMAC over the canonical JSON of a whole record state (every field but the signature)."""
        return hmac.new(self._key, b"alis-approval-state-v2\n" + canonical(_jsonable(state)), hashlib.sha256).hexdigest()

    def verify_state(self, signature: str | None, state: dict[str, Any]) -> bool:
        return isinstance(signature, str) and len(signature) == 64 and hmac.compare_digest(signature, self.sign_state(state))


def _jsonable(v: Any) -> Any:
    if isinstance(v, datetime):
        if v.tzinfo is None:
            raise ValueError("Naive datetime in a signed state.")
        return v.astimezone(UTC).isoformat()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_jsonable(x) for x in v]
    if v is None or isinstance(v, bool | int):
        return v
    if isinstance(v, str):
        return str(v)  # a StrEnum member becomes its plain value
    raise ValueError(f"Unsupported value in a signed state: {type(v).__name__}")
