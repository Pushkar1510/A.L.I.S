"""Turn Gmail API messages into safe, plain data. Pure functions; no network.

- Headers: RFC 2047 encoded words decoded; addresses parsed with the standard library.
- Bodies: base64url decoded with the part's charset; text/plain preferred; HTML is reduced to
  plain text (scripts, styles, images and links' targets dropped), so nothing is ever rendered
  and no remote image is ever fetched.
- Attachments: metadata only (name, type, size). Their content is never downloaded.
- Quoted history ("On … wrote:", "> …", forwarded headers) and signatures are separated, so
  analysis looks at what the sender actually wrote in this message.
"""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.header import decode_header, make_header
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser

MAX_BODY_CHARS = 20_000


@dataclass
class Address:
    name: str | None
    email: str | None

    def display(self) -> str:
        return self.name or self.email or "(unknown)"


@dataclass
class Attachment:
    filename: str
    mime_type: str
    size: int


@dataclass
class ParsedMessage:
    id: str
    thread_id: str
    sender: Address
    to: list[Address]
    cc: list[Address]
    reply_to: list[Address]
    subject: str
    date: datetime | None
    snippet: str
    labels: list[str]
    body_text: str = ""  # whole decoded text (capped)
    new_text: str = ""  # without quoted history/signature
    body_format: str = "none"  # plain | html | none
    attachments: list[Attachment] = field(default_factory=list)
    headers: dict[str, str] = field(default_factory=dict)
    truncated: bool = False

    @property
    def unread(self) -> bool:
        return "UNREAD" in self.labels


def decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    try:
        text = str(make_header(decode_header(value)))
    except (UnicodeDecodeError, LookupError, ValueError, binascii.Error):
        text = value
    return " ".join(text.split())


def parse_addresses(value: str | None) -> list[Address]:
    out = []
    for name, email in getaddresses([decode_mime_header(value)] if value else []):
        name, email = decode_mime_header(name) or None, (email or "").strip().lower() or None
        if name or email:
            out.append(Address(name, email if email and "@" in email else None))
    return out


def _headers(payload: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for h in payload.get("headers") or []:
        if isinstance(h, dict) and h.get("name"):
            out.setdefault(str(h["name"]).lower(), str(h.get("value") or ""))
    return out


def _b64(data: str | None) -> bytes:
    if not data:
        return b""
    try:
        return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
    except (binascii.Error, ValueError):
        return b""


def _charset(headers: dict[str, str]) -> str:
    m = re.search(r'charset="?([A-Za-z0-9_.:-]+)', headers.get("content-type", ""), re.I)
    return m.group(1) if m else "utf-8"


def _decode(data: bytes, charset: str) -> str:
    try:
        return data.decode(charset, errors="replace")
    except LookupError:
        return data.decode("utf-8", errors="replace")


class _TextExtractor(HTMLParser):
    """HTML -> text. Keeps visible text and line breaks; drops scripts, styles, images, head."""

    _SKIP = {"script", "style", "head", "title", "noscript", "template", "svg"}
    _BREAK = {"br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "blockquote", "hr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag in self._BREAK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _TextExtractor()
    try:
        p.feed(html)
        p.close()
    except Exception:  # malformed HTML: fall back to stripping tags
        return _tidy(re.sub(r"<[^>]+>", " ", html))
    return _tidy("".join(p.parts))


def _tidy(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = "".join(ch for ch in text if ch in "\n\t" or ch >= " ")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _walk(part: dict, plain: list[str], html: list[str], atts: list[Attachment], depth: int = 0) -> None:
    if depth > 20 or not isinstance(part, dict):
        return
    mime = str(part.get("mimeType") or "").lower()
    headers = _headers(part)
    body = part.get("body") or {}
    filename = decode_mime_header(part.get("filename"))
    disposition = headers.get("content-disposition", "").lower()
    if filename or body.get("attachmentId") or disposition.startswith("attachment"):
        atts.append(Attachment(filename or "(unnamed)", mime or "application/octet-stream", int(body.get("size") or 0)))
        return  # never decoded or downloaded
    if mime.startswith("multipart/"):
        for sub in part.get("parts") or []:
            _walk(sub, plain, html, atts, depth + 1)
        return
    if mime == "text/plain":
        plain.append(_decode(_b64(body.get("data")), _charset(headers)))
    elif mime == "text/html":
        html.append(_decode(_b64(body.get("data")), _charset(headers)))


_QUOTE_START = re.compile(
    r"^\s*(?:On\s.{1,200}\swrote:\s*$|-{2,}\s*Original Message\s*-{2,}|-{5,}\s*Forwarded message\s*-{5,}"
    r"|From:\s.+\n\s*(?:Sent|Date):\s|_{10,}\s*$)",
    re.I | re.M,
)
_SIGNATURE = re.compile(r"^(?:--\s*|Sent from my \w+.*|Get Outlook for \w+.*)$", re.I | re.M)


def strip_quoted(text: str) -> str:
    """The part of a message its sender wrote now: no quoted replies, forwarded blocks or signature."""
    m = _QUOTE_START.search(text)
    if m:
        text = text[: m.start()]
    lines = [line for line in text.split("\n") if not line.lstrip().startswith(">")]
    text = "\n".join(lines)
    sig = _SIGNATURE.search(text)
    if sig:
        text = text[: sig.start()]
    return _tidy(text)


def parse_message(raw: dict) -> ParsedMessage:
    payload = raw.get("payload") or {}
    h = _headers(payload)
    date = None
    if raw.get("internalDate"):
        try:
            date = datetime.fromtimestamp(int(raw["internalDate"]) / 1000, UTC)
        except (ValueError, OverflowError):
            date = None
    if date is None and h.get("date"):
        try:
            date = parsedate_to_datetime(h["date"])
            date = date if date.tzinfo else date.replace(tzinfo=UTC)
        except (TypeError, ValueError):
            date = None
    plain: list[str] = []
    html: list[str] = []
    atts: list[Attachment] = []
    if payload:
        _walk(payload, plain, html, atts)
    if plain and any(p.strip() for p in plain):
        text, fmt = _tidy("\n\n".join(plain)), "plain"
    elif html:
        text, fmt = html_to_text("\n".join(html)), "html"
    else:
        text, fmt = "", "none"
    truncated = len(text) > MAX_BODY_CHARS
    text = text[:MAX_BODY_CHARS]
    senders = parse_addresses(h.get("from"))
    return ParsedMessage(
        id=str(raw.get("id") or ""), thread_id=str(raw.get("threadId") or raw.get("id") or ""),
        sender=senders[0] if senders else Address(None, None),
        to=parse_addresses(h.get("to")), cc=parse_addresses(h.get("cc")), reply_to=parse_addresses(h.get("reply-to")),
        subject=decode_mime_header(h.get("subject")) or "(no subject)", date=date,
        snippet=_tidy(_unescape(raw.get("snippet") or ""))[:300], labels=[str(x) for x in raw.get("labelIds") or []],
        body_text=text, new_text=strip_quoted(text) if text else "", body_format=fmt, attachments=atts,
        headers={k: v[:500] for k, v in h.items() if k in ("list-unsubscribe", "precedence", "auto-submitted", "list-id")},
        truncated=truncated,
    )  # fmt: skip


def _unescape(s: str) -> str:
    import html as _html

    return _html.unescape(s)


def headers_of(raw: dict) -> dict[str, str]:
    """All top-level headers of a Gmail API message (lower-case names, first value), for building
    replies from Gmail's own data (Phase 9.2). Held in memory only."""
    return _headers(raw.get("payload") or {})
