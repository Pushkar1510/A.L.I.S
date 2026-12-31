"""Plain-text RFC 5322 messages for Gmail drafts, and parsing a draft back for verification.

Only `text/plain; charset=utf-8` is ever built. HTML and attachments are not supported in this
phase: a draft containing them can be inspected but not sent through ALIS.
Header injection is impossible: addresses and the subject are validated (no CR/LF or control
characters) before they get here, and EmailMessage refuses header values with line breaks.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from email import message_from_bytes, policy
from email.message import EmailMessage
from email.utils import getaddresses

_MSGID = re.compile(r"^<[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,200}@[A-Za-z0-9.\[\]:-]{1,255}>$")  # same as app/security/payloads.py


def _single_message_id(msg) -> str | None:
    """The Message-ID only if there is exactly one header holding exactly one well-formed id, read
    from the raw header (the parser would silently pick the first of several); otherwise None."""
    raw = [re.sub(r"\s+", " ", v).strip() for k, v in msg.raw_items() if k.lower() == "message-id"]
    return raw[0] if len(raw) == 1 and _MSGID.match(raw[0]) else None


def message_id_for(kind: str, ident: str, sender: str) -> str:
    """A deterministic RFC 5322 msg-id, e.g. <alis.send.<approval id>@corp.example>."""
    domain = sender.rsplit("@", 1)[-1].lower()
    mid = f"<alis.{kind}.{ident}@{domain}>"
    if not _MSGID.match(mid):
        raise ValueError("Could not form a valid Message-ID.")
    return mid


def build_raw(sender: str, to: list[str], cc: list[str], bcc: list[str], subject: str, body: str,
              message_id: str, in_reply_to: str | None = None, references: list[str] | tuple[str, ...] = ()) -> str:  # fmt: skip
    """The base64url `raw` Gmail expects. In-Reply-To/References only for replies (Phase 9.2)."""
    if not _MSGID.match(message_id):
        raise ValueError("Invalid Message-ID.")
    if in_reply_to is not None and not _MSGID.match(in_reply_to):
        raise ValueError("Invalid In-Reply-To.")
    if any(not _MSGID.match(r) for r in references) or len(set(references)) != len(references):
        raise ValueError("Invalid References.")
    if bool(references) != (in_reply_to is not None):
        raise ValueError("In-Reply-To and References go together.")
    m = EmailMessage(policy=policy.SMTP)
    m["From"] = sender
    if to:
        m["To"] = ", ".join(to)
    if cc:
        m["Cc"] = ", ".join(cc)
    if bcc:
        m["Bcc"] = ", ".join(bcc)
    m["Subject"] = subject
    m["Message-ID"] = message_id
    if in_reply_to is not None:
        m["In-Reply-To"] = in_reply_to
        m["References"] = " ".join(references)
    m.set_content(body, subtype="plain", charset="utf-8")
    return base64.urlsafe_b64encode(m.as_bytes()).decode().rstrip("=")


@dataclass
class ParsedDraft:
    sender: str
    to: list[str]
    cc: list[str]
    bcc: list[str]
    subject: str
    body: str | None  # the text/plain part; None if there is none
    message_id: str | None
    has_html: bool = False
    attachments: list[str] = field(default_factory=list)  # file names (never downloaded or stored)
    in_reply_to: str | None = None
    references: list[str] = field(default_factory=list)


def _addrs(values) -> list[str]:
    out: list[str] = []
    for _, a in getaddresses([str(v) for v in values or []]):
        a = a.strip().lower()
        if a and a not in out:
            out.append(a)
    return out


def parse_raw(raw: str) -> ParsedDraft:
    data = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    msg = message_from_bytes(data, policy=policy.default)
    body, has_html, attachments = None, False, []
    for part in msg.walk() if msg.is_multipart() else [msg]:
        if part.is_multipart():
            continue
        disposition = (part.get_content_disposition() or "").lower()
        if disposition == "attachment" or part.get_filename():
            attachments.append(str(part.get_filename() or "attachment"))
            continue
        ctype = part.get_content_type()
        if ctype == "text/plain" and body is None:
            body = part.get_content().replace("\r\n", "\n")
        elif ctype == "text/html":
            has_html = True
        elif ctype != "text/plain":
            attachments.append(ctype)  # inline images etc.: not supported for sending
    return ParsedDraft(
        sender=(_addrs(msg.get_all("From")) or [""])[0], to=_addrs(msg.get_all("To")), cc=_addrs(msg.get_all("Cc")),
        bcc=_addrs(msg.get_all("Bcc")), subject=str(msg.get("Subject") or "").strip(),  # folding can leave a leading space; payloads strip too
        body=body,
        message_id=_single_message_id(msg),
        has_html=has_html, attachments=attachments,
        in_reply_to=(str(msg.get("In-Reply-To")).strip() if msg.get("In-Reply-To") else None),
        references=msg_ids(str(msg.get("References") or "")),
    )  # fmt: skip


def msg_ids(header: str) -> list[str]:
    """The <msg-id>s in a References/In-Reply-To value, in order, without repeats or junk."""
    out: list[str] = []
    for m in re.findall(r"<[^<>\s]{1,460}>", header or ""):
        if _MSGID.match(m) and m not in out:
            out.append(m)
    return out


def normalise_body(text: str | None) -> str:
    """Line endings and trailing whitespace only; anything else is a real difference."""
    return (text or "").replace("\r\n", "\n").rstrip()
