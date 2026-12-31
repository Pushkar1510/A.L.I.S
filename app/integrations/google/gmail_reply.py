"""Reply, reply-all and forward headers and recipients, computed only from Gmail's own headers (Phase 9.2).

Pure functions: no network, no model. Nothing here comes from a model or a caller: the thread id,
Message-IDs and recipients are taken from the original message as Gmail returned it.

Recipient rules:
- Reply: Reply-To when present, otherwise From. A message the user sent themselves is answered to
  its original To (as Gmail does).
- Reply-all: that primary recipient, plus the original To and Cc.
- Never copied: Bcc (Gmail doesn't expose another person's Bcc, and ALIS never reads it), and the
  connected account's own addresses.
- Addresses are compared case-insensitively after parsing display-name forms ("Name <a@b>").
- Mailing lists (List-Id / List-Post): when Reply-To points to the list, the reply goes to the
  list; when it doesn't and the user didn't say "sender" or "list", it's ambiguous and the caller
  must ask instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from email.utils import getaddresses
from typing import Literal

from app.integrations.google.gmail_mime import _MSGID, msg_ids

_EMAIL = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$")
MAX_REFERENCES = 100

Mode = Literal["reply", "reply_all"]
ListChoice = Literal["sender", "list"] | None


class ReplyError(ValueError):
    """The reply can't be prepared safely as asked; the message says why (shown to the user)."""


class AmbiguousRecipients(ReplyError):
    """More than one reasonable recipient set: the user must choose, ALIS never guesses."""

    def __init__(self, message: str, options: dict[str, list[str]]) -> None:
        super().__init__(message)
        self.options = options


def addresses(*values: str | None) -> list[str]:
    """Lower-cased, valid, de-duplicated addresses from header values with display names."""
    out: list[str] = []
    for _, a in getaddresses([v for v in values if v]):
        a = a.strip().lower()
        if a and _EMAIL.match(a) and len(a) <= 254 and a not in out:
            out.append(a)
    return out


def list_address(headers: dict[str, str]) -> str | None:
    """The posting address of a mailing list (List-Post: <mailto:x>), if any."""
    post = headers.get("list-post", "")
    m = re.search(r"<mailto:([^>?\s]+)", post, re.IGNORECASE)
    if m and _EMAIL.match(m.group(1)):
        return m.group(1).lower()
    return None


def is_mailing_list(headers: dict[str, str]) -> bool:
    return bool(headers.get("list-id") or headers.get("list-post"))


@dataclass
class Recipients:
    to: list[str]
    cc: list[str]
    via_list: bool = False  # the reply goes to the mailing list
    # Who the primary recipient is: the From address, the Reply-To address, the mailing list, or
    # (answering your own sent email) its original recipients. Shown on the review page.
    target: str = "sender"
    removed_own: list[str] = field(default_factory=list)  # the user's own addresses that were left out


def reply_recipients(headers: dict[str, str], own: set[str] | list[str], mode: Mode,
                     list_choice: ListChoice = None) -> Recipients:  # fmt: skip
    """`headers` are the original's (lower-case names, as gmail_parse gives them)."""
    if mode not in ("reply", "reply_all"):
        raise ReplyError("Unknown reply mode.")
    mine = {a.lower() for a in own if a}
    if not mine:
        raise ReplyError("The account's own address is unknown; reconnect it first.")
    sender = addresses(headers.get("from"))
    reply_to = addresses(headers.get("reply-to"))
    orig_to, orig_cc = addresses(headers.get("to")), addresses(headers.get("cc"))
    lst = list_address(headers)
    via_list = False

    target = "reply_to" if reply_to else "sender"
    if sender and sender[0] in mine:  # answering something the user sent: go back to its recipients
        primary = [a for a in (reply_to or orig_to) if a not in mine]
        target = "reply_to" if reply_to else "own_recipients"
    elif is_mailing_list(headers):
        to_list = bool(lst and lst in reply_to)
        if list_choice == "list":
            if not lst:
                raise ReplyError("This list message doesn't say how to post to the list; tell me the address to reply to.")
            primary, via_list, target = [lst], True, "list"
        elif list_choice == "sender":
            primary, target = [a for a in sender if a != lst], "sender"
            if not primary:
                raise ReplyError("The original sender's address isn't available; tell me who to reply to.")
        elif to_list:  # the list asks for replies to come to it (Reply-To: list)
            primary, via_list, target = list(reply_to), True, "list"
        elif reply_to:
            primary = list(reply_to)
        elif mode == "reply":
            raise AmbiguousRecipients("This came from a mailing list. Should the reply go only to the sender, or to the list?",
                                      {"sender": sender, "list": [lst] if lst else []})  # fmt: skip
        else:
            primary, target = list(sender), "sender"
    else:
        primary = list(reply_to or sender)

    to, cc = list(primary), []
    if mode == "reply_all":
        to += orig_to
        cc += orig_cc
        via_list = via_list or bool(lst and lst in orig_to + orig_cc)
    removed = sorted({a for a in to + cc if a in mine})
    to = _unique(a for a in to if a not in mine)
    cc = _unique(a for a in cc if a not in mine and a not in to)
    if not to:
        if cc:  # everyone else was on Cc: Gmail puts them on To
            to, cc = cc, []
        else:
            raise ReplyError("There's nobody to reply to other than you; tell me who should get the reply.")
    return Recipients(to=to, cc=cc, via_list=via_list, target=target, removed_own=removed)


def _unique(items) -> list[str]:
    out: list[str] = []
    for a in items:
        if a not in out:
            out.append(a)
    return out


@dataclass(frozen=True)
class ThreadHeaders:
    thread_id: str
    in_reply_to: str
    references: list[str]


def thread_headers(gmail_id: str, thread_id: str, headers: dict[str, str], expected_thread: str | None = None) -> ThreadHeaders:
    """In-Reply-To and References for a reply, from the original as Gmail returned it.

    `expected_thread`, when given (e.g. the thread the user was shown), must be the original's own
    thread. The original must have a usable Message-ID: without one the reply can't be threaded
    reliably for other mail clients, so it is refused rather than half-threaded."""
    if not gmail_id or not thread_id:
        raise ReplyError("Gmail didn't identify the original message or its conversation.")
    if expected_thread is not None and expected_thread != thread_id:
        raise ReplyError("That message isn't part of the conversation you picked.")
    mid = (headers.get("message-id") or "").strip()
    if not _MSGID.match(mid):
        raise ReplyError("The original message has no usable Message-ID, so a threaded reply can't be prepared safely.")
    refs = [r for r in msg_ids(headers.get("references", "")) if r != mid]
    if not refs:  # RFC 5322 3.6.4: no References, fall back to its In-Reply-To
        refs = [r for r in msg_ids(headers.get("in-reply-to", ""))[:1] if r != mid]
    refs = (refs + [mid])[-MAX_REFERENCES:]  # keep the newest; the original's own id is always last
    return ThreadHeaders(thread_id=thread_id, in_reply_to=mid, references=refs)


_PREFIX_RE = re.compile(r"^\s*((re|aw|sv|antw)\s*(\[\d+\])?\s*:\s*)+", re.IGNORECASE)
_FWD_RE = re.compile(r"^\s*((fwd?|fw)\s*:\s*)+", re.IGNORECASE)


def reply_subject(original: str) -> str:
    """'Re: <subject>' without stacking prefixes ('Re: Re: x' -> 'Re: x')."""
    base = _PREFIX_RE.sub("", (original or "").strip()).strip()
    return f"Re: {base}" if base else "Re:"


def forward_subject(original: str) -> str:
    base = _FWD_RE.sub("", (original or "").strip()).strip()
    return f"Fwd: {base}" if base else "Fwd:"
