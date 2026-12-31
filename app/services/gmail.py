"""Read-only Gmail over a selected Google account. This is the ONLY application code that calls Gmail.

- Every result names the account it came from; each account is read with its own token only.
- Fields come from Gmail; categories, deadlines and action items come from email_analysis rules
  that quote their evidence. Nothing is guessed. If something can't be retrieved,
  GmailUnavailable is raised and callers must say so.
- Email content is held in memory for one request and never stored or logged (logs carry
  counts only). Attachments are listed (name, type, size), never downloaded.
- Nothing here can change the mailbox: GmailAPI only allows GET on read endpoints.
- Email content is untrusted data. It is never executed or followed, and action items are
  suggestions only (no task or reminder is created).
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime
from urllib.parse import quote
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator

from app.integrations.google.connector import GoogleConnector
from app.integrations.google.errors import AccountUnavailable
from app.integrations.google.gmail_api import GmailUnavailable
from app.integrations.google.gmail_parse import Address, ParsedMessage, parse_message
from app.services import email_analysis as ea
from app.services.accounts import AccountOut
from app.services.calendar import AccountRef
from app.services.errors import InvalidOperationError, NotFoundError

logger = logging.getLogger(__name__)

MAX_RAW_QUERY = 200
_TERM = re.compile(r"^[^\x00-\x1f\"(){}\\]{1,100}$")


class Person(BaseModel):
    name: str | None = None
    email: str | None = None

    @classmethod
    def of(cls, a: Address) -> Person:
        return cls(name=a.name, email=a.email)


class AttachmentInfo(BaseModel):
    filename: str
    mime_type: str
    size: int
    downloaded: bool = False  # ALIS never downloads attachments


class EmailSummary(BaseModel):
    id: str
    thread_id: str
    sender: Person
    to: list[Person] = Field(default_factory=list)
    subject: str
    date: datetime | None
    snippet: str
    unread: bool
    from_me: bool = False
    category: str
    reasons: list[str]
    response_expected: bool
    deadline: ea.Deadline | None = None
    deadline_note: str = ea.NO_DEADLINE
    action_items: list[ea.ActionItem] = Field(default_factory=list)
    summary: str
    automated: bool = False
    attachment_count: int = 0
    link: str
    analysed_from: str  # "snippet" (list views) or "body"
    # WAITING FOR RESPONSE only: who is expected to answer (never you). Empty: not determined.
    waiting_on: list[Person] = Field(default_factory=list)


class EmailDetail(EmailSummary):
    cc: list[Person] = Field(default_factory=list)
    reply_to: list[Person] = Field(default_factory=list)
    body_text: str  # sanitised plain text (HTML converted, scripts/images removed)
    body_format: str
    body_truncated: bool
    attachments: list[AttachmentInfo] = Field(default_factory=list)
    untrusted_content: bool = True  # instructions inside are never followed


class EmailList(BaseModel):
    account: AccountRef
    query: str
    messages: list[EmailSummary]
    next_page_token: str | None = None
    result_size_estimate: int | None = None
    skipped: int = 0  # listed but couldn't be read (e.g. deleted meanwhile)


class ThreadMessage(BaseModel):
    id: str
    sender: Person
    date: datetime | None
    from_me: bool
    unread: bool
    summary: str
    new_text: str  # what this message added (quoted history removed)
    attachment_count: int = 0


class ThreadView(BaseModel):
    account: AccountRef
    id: str
    subject: str
    participants: list[Person]
    message_count: int
    messages: list[ThreadMessage]  # oldest first
    latest: ThreadMessage | None
    latest_from_me: bool
    waiting_for_response: bool
    category: str
    reasons: list[str]
    action_items: list[ea.ActionItem] = Field(default_factory=list)
    deadline_note: str = ea.NO_DEADLINE
    summary: str  # extractive, from the retrieved messages only
    truncated: bool = False
    link: str


class BriefingSection(BaseModel):
    title: str
    category: str
    total: int
    items: list[EmailSummary]


class Briefing(BaseModel):
    account: AccountRef
    generated_at: datetime
    unread_examined: int
    more_unread: bool
    sections: list[BriefingSection]
    waiting_truncated: bool = False  # the waiting search stopped at gmail_waiting_scan sent messages
    note: str = "Each conversation appears in one section only. Nothing was changed in your mailbox."


class WaitingResult(BaseModel):
    items: list[EmailSummary]  # newest first (then by thread id)
    lookback_days: int
    examined: int  # conversations examined
    truncated: bool = False  # more sent mail in the look-back than gmail_waiting_scan


class ActionItemList(BaseModel):
    account: AccountRef
    query: str
    examined: int
    items: list[ea.ActionItem]
    note: str = "Suggestions only: no tasks or reminders were created. Ask ALIS to add one if you want it."


class EmailSearch(BaseModel):
    """Structured search. Values are validated and quoted; `query` (raw Gmail syntax) is optional."""

    sender: str | None = None
    to: str | None = None
    subject: str | None = None
    keywords: str | None = None
    after: date | None = None
    before: date | None = None
    unread: bool | None = None
    has_attachment: bool | None = None
    in_inbox: bool = False
    query: str | None = None
    max_results: int | None = Field(default=None, ge=1, le=100)
    page_token: str | None = Field(default=None, max_length=200, pattern=r"^[A-Za-z0-9_\-]+$")

    @field_validator("sender", "to", "subject", "keywords")
    @classmethod
    def _term(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if re.search(r"[\x00-\x1f\x7f]", v):
            raise ValueError("Use plain text on one line.")
        v = " ".join(v.split())
        if not v:
            return None
        if not _TERM.match(v):
            raise ValueError("Use plain words (no quotes, brackets or control characters), at most 100 characters.")
        return v

    @field_validator("query")
    @classmethod
    def _raw(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        if re.search(r"[\x00-\x1f\x7f]", v):
            raise ValueError("Gmail query must be plain text on one line.")
        v = " ".join(v.split())
        if len(v) > MAX_RAW_QUERY:
            raise ValueError(f"Gmail query must be at most {MAX_RAW_QUERY} characters of plain text.")
        return v

    def build(self) -> str:
        if self.after and self.before and self.after >= self.before:
            raise InvalidOperationError("'after' must be earlier than 'before'.")
        parts: list[str] = []

        def term(op: str, value: str) -> str:
            return f'{op}:"{value}"' if " " in value else f"{op}:{value}"

        if self.sender:
            parts.append(term("from", self.sender))
        if self.to:
            parts.append(term("to", self.to))
        if self.subject:
            parts.append(term("subject", self.subject))
        if self.keywords:
            parts.append(self.keywords)
        if self.after:
            parts.append(f"after:{self.after:%Y/%m/%d}")
        if self.before:
            parts.append(f"before:{self.before:%Y/%m/%d}")
        if self.unread is True:
            parts.append("is:unread")
        elif self.unread is False:
            parts.append("is:read")
        if self.has_attachment:
            parts.append("has:attachment")
        if self.in_inbox:
            parts.append("in:inbox")
        if self.query:
            parts.append(f"({self.query})")
        if not parts:
            raise InvalidOperationError("Give at least one search term (sender, subject, keywords, dates, unread or query).")
        return " ".join(parts)


def gmail_link(account_email: str | None, thread_id: str) -> str:
    user = f"?authuser={quote(account_email)}" if account_email else ""
    return f"https://mail.google.com/mail/{user}#all/{quote(thread_id)}"


class GmailService:
    def __init__(self, connector: GoogleConnector, clock, default_timezone: str, settings) -> None:
        self.connector, self.clock, self.default_tz, self.settings = connector, clock, default_timezone, settings

    # ---------- account selection

    def account(self, selector: str) -> AccountOut:
        try:
            acc = self.connector.accounts.get(selector)
        except NotFoundError as exc:
            raise AccountUnavailable(str(exc), not_found=True) from None
        if acc.status != "disconnected" and acc.has_credentials:
            self.connector.require(acc, "gmail")
        return acc

    def connected(self) -> list[AccountOut]:
        return [a for a in self.connector.accounts.list("google")
                if a.status != "disconnected" and a.permissions.get("gmail")]  # fmt: skip

    def status(self, selector: str) -> dict:
        try:
            acc = self.connector.accounts.get(selector)
        except NotFoundError as exc:
            raise AccountUnavailable(str(exc), not_found=True) from None
        connected = acc.status == "connected" and acc.has_credentials
        gmail = bool(acc.permissions.get("gmail"))
        hint = None
        if not gmail:
            hint = f"/api/accounts/google/connect?label={acc.label}&permissions=gmail"
        elif not connected:
            hint = f"/api/accounts/google/connect?label={acc.label}"
        return {"account": self._ref(acc).model_dump(), "status": acc.status, "gmail": gmail and connected,
                "gmail_permission_granted": gmail, "calendar": bool(acc.permissions.get("calendar")) and connected,
                "read_only": True, "connect_hint": hint}  # fmt: skip

    @staticmethod
    def _ref(acc: AccountOut) -> AccountRef:
        return AccountRef(id=acc.id, label=acc.label, email=acc.email)

    def _tz(self, acc: AccountOut) -> ZoneInfo:
        try:
            return ZoneInfo(acc.timezone or self.default_tz)
        except Exception:
            return ZoneInfo(self.default_tz)

    def _now(self, acc: AccountOut) -> datetime:
        return self.clock().astimezone(self._tz(acc))

    def _limit(self, n: int | None) -> int:
        return max(1, min(n or self.settings.gmail_max_results, 100))

    # ---------- raw access (all through connector.call -> GmailAPI, read-only)

    async def _list(self, acc: AccountOut, q: str, limit: int, page_token: str | None = None) -> dict:
        return await self.connector.call(acc, lambda tok: self.connector.gmail.list_messages(
            tok, q=q, max_results=limit, page_token=page_token))  # fmt: skip

    async def _get(self, acc: AccountOut, message_id: str, fmt: str) -> dict:
        try:
            return await self.connector.call(acc, lambda tok: self.connector.gmail.get_message(tok, message_id, fmt))
        except ValueError:
            raise InvalidOperationError("That isn't a valid Gmail message id.") from None

    async def _get_many(self, acc: AccountOut, ids: list[str], fmt: str) -> tuple[list[ParsedMessage], int]:
        sem = asyncio.Semaphore(self.settings.gmail_fetch_concurrency)

        async def one(mid: str) -> ParsedMessage | None:
            async with sem:
                try:
                    return parse_message(await self._get(acc, mid, fmt))
                except GmailUnavailable as exc:
                    if exc.http_status == 404:  # deleted between list and get
                        return None
                    raise

        results = await asyncio.gather(*(one(i) for i in ids))
        got = [r for r in results if r is not None]
        return got, len(results) - len(got)

    def _my_addresses(self, acc: AccountOut) -> set[str]:
        return {acc.email.lower()} if acc.email else set()

    def _from_me(self, acc: AccountOut, m: ParsedMessage) -> bool:
        return "SENT" in m.labels or bool(acc.email and m.sender.email == acc.email.lower())

    def _summary(self, acc: AccountOut, m: ParsedMessage, source: str) -> EmailSummary:
        tz = self._tz(acc)
        from_me = self._from_me(acc, m)
        a = ea.analyse(m, acc.email, tz, self._now(acc), from_me=from_me)
        link = gmail_link(acc.email, m.thread_id)
        for item in a.action_items:
            item.link = link
        return EmailSummary(
            id=m.id, thread_id=m.thread_id, sender=Person.of(m.sender), to=[Person.of(x) for x in m.to[:20]],
            subject=m.subject or "(no subject)", date=m.date.astimezone(tz) if m.date else None, snippet=m.snippet,
            unread=m.unread, from_me=from_me, category=a.category, reasons=a.reasons,
            response_expected=a.response_expected, deadline=a.deadline, deadline_note=a.deadline_note,
            action_items=a.action_items, summary=a.summary, automated=a.automated,
            attachment_count=len(m.attachments), link=link, analysed_from=source,
        )  # fmt: skip

    async def _listing(self, acc: AccountOut, q: str, limit: int, page_token: str | None, fmt: str) -> EmailList:
        data = await self._list(acc, q, limit, page_token)
        ids = [str(x.get("id")) for x in (data.get("messages") or []) if isinstance(x, dict) and x.get("id")][:limit]
        msgs, skipped = await self._get_many(acc, ids, fmt)
        source = "body" if fmt == "full" else "snippet"
        out = [self._summary(acc, m, source) for m in msgs]
        out.sort(key=lambda s: s.date or datetime.min.replace(tzinfo=self._tz(acc)), reverse=True)
        logger.info("Gmail %s account %s: listed %d message(s).", acc.label, acc.id, len(out))
        return EmailList(account=self._ref(acc), query=q, messages=out, next_page_token=data.get("nextPageToken"),
                         result_size_estimate=data.get("resultSizeEstimate"), skipped=skipped)  # fmt: skip

    # ---------- public operations

    async def inbox(self, selector: str, limit: int | None = None, page_token: str | None = None) -> EmailList:
        acc = self.account(selector)
        return await self._listing(acc, "in:inbox", self._limit(limit), page_token, "metadata")

    async def unread(self, selector: str, limit: int | None = None, page_token: str | None = None) -> EmailList:
        acc = self.account(selector)
        return await self._listing(acc, "in:inbox is:unread", self._limit(limit), page_token, "metadata")

    async def search(self, selector: str, search: EmailSearch, analyse_bodies: bool = False) -> EmailList:
        acc = self.account(selector)
        q = search.build()
        return await self._listing(acc, q, self._limit(search.max_results), search.page_token,
                                   "full" if analyse_bodies else "metadata")  # fmt: skip

    async def message(self, selector: str, message_id: str) -> EmailDetail:
        acc = self.account(selector)
        m = parse_message(await self._get(acc, message_id, "full"))
        s = self._summary(acc, m, "body")
        return EmailDetail(
            **s.model_dump(), cc=[Person.of(x) for x in m.cc[:50]], reply_to=[Person.of(x) for x in m.reply_to],
            body_text=m.body_text, body_format=m.body_format, body_truncated=m.truncated,
            attachments=[AttachmentInfo(filename=a.filename, mime_type=a.mime_type, size=a.size) for a in m.attachments],
        )  # fmt: skip

    async def thread(self, selector: str, thread_id: str) -> ThreadView:
        acc = self.account(selector)
        try:
            raw = await self.connector.call(acc, lambda tok: self.connector.gmail.get_thread(tok, thread_id, "full"))
        except ValueError:
            raise InvalidOperationError("That isn't a valid Gmail conversation id.") from None
        return self._thread_view(acc, raw)

    def _thread_view(self, acc: AccountOut, raw: dict) -> ThreadView:
        tz = self._tz(acc)
        parsed = [parse_message(m) for m in (raw.get("messages") or []) if isinstance(m, dict)]
        parsed = [m for m in parsed if "TRASH" not in m.labels and "SPAM" not in m.labels]
        floor = datetime.min.replace(tzinfo=tz)
        parsed.sort(key=lambda m: m.date or floor)  # chronological
        cap = self.settings.gmail_thread_max_messages
        truncated = len(parsed) > cap
        parsed = parsed[-cap:]
        tid = str(raw.get("id") or (parsed[0].thread_id if parsed else ""))
        msgs = [ThreadMessage(id=m.id, sender=Person.of(m.sender), date=m.date.astimezone(tz) if m.date else None,
                              from_me=self._from_me(acc, m), unread=m.unread, summary=ea.summarize_text(m),
                              new_text=m.new_text[:4000], attachment_count=len(m.attachments)) for m in parsed]  # fmt: skip
        people: dict[str, Person] = {}
        for m in parsed:
            for a in [m.sender, *m.to, *m.cc]:
                if a.email and a.email not in people:
                    people[a.email] = Person.of(a)
        latest = msgs[-1] if msgs else None
        latest_raw = parsed[-1] if parsed else None
        link = gmail_link(acc.email, tid)
        if latest_raw is None:
            return ThreadView(account=self._ref(acc), id=tid, subject="(empty conversation)", participants=[], message_count=0,
                              messages=[], latest=None, latest_from_me=False, waiting_for_response=False, category=ea.FYI,
                              reasons=["The conversation has no readable messages."], summary="", link=link)  # fmt: skip
        if latest.from_me:
            exp = ea.expected_response(latest_raw, self._my_addresses(acc) | {latest_raw.sender.email or ""})
            category = ea.WAITING if exp.expects_response else ea.FYI
            reasons = [exp.reason + ("; no reply yet." if exp.expects_response else "")]
            items, note = [], ea.NO_DEADLINE
        else:
            a = ea.analyse(latest_raw, acc.email, tz, self._now(acc))
            category, reasons, items, note = a.category, a.reasons, a.action_items, a.deadline_note
            for i in items:
                i.link = link
        lines = []
        for m in msgs[-6:]:
            who = "You" if m.from_me else m.sender.name or m.sender.email or "(unknown)"
            when = f"{m.date:%d %b %H:%M}" if m.date else "?"
            lines.append(f"{who} ({when}): {m.summary or '(no text)'}")
        summary = (f"{len(msgs)} message(s)" + (f", showing the last {len(lines)}" if len(msgs) > len(lines) else "") + ". "
                   + " | ".join(lines))  # fmt: skip
        logger.info("Gmail %s account %s: read a conversation of %d message(s).", acc.label, acc.id, len(msgs))
        return ThreadView(account=self._ref(acc), id=tid, subject=latest_raw.subject or parsed[0].subject or "(no subject)",
                          participants=list(people.values())[:50], message_count=len(msgs), messages=msgs, latest=latest,
                          latest_from_me=latest.from_me, waiting_for_response=category == ea.WAITING, category=category,
                          reasons=reasons, action_items=items, deadline_note=note, summary=summary[:2000],
                          truncated=truncated, link=link)  # fmt: skip

    async def latest_thread(self, selector: str, search: EmailSearch | None) -> ThreadView | None:
        acc = self.account(selector)
        q = search.build() if search else "in:inbox"
        data = await self._list(acc, q, 1)
        first = next((x for x in (data.get("messages") or []) if isinstance(x, dict) and x.get("threadId")), None)
        if not first:
            return None
        raw = await self.connector.call(acc, lambda tok: self.connector.gmail.get_thread(tok, str(first["threadId"]), "full"))
        return self._thread_view(acc, raw)

    def waiting_lookback_days(self) -> int:
        return max(self.settings.gmail_waiting_lookback_days, self.settings.gmail_waiting_days)

    async def waiting(self, selector: str, limit: int | None = None, exclude: set[str] | None = None) -> list[EmailSummary]:
        """Conversations where you wrote last and someone else owes a reply (newest first, at most `limit`)."""
        return (await self.waiting_scan(selector, exclude))[0].items[: self._limit(limit)]

    async def waiting_scan(self, selector: str, exclude: set[str] | None = None) -> tuple[WaitingResult, AccountOut]:
        """Every conversation, within the look-back, where your latest meaningful message asks something.

        Sent mail from the last `waiting_lookback_days` is listed newest first, across pages, up to
        `gmail_waiting_scan` messages; each of their conversations is read as metadata. The search window
        is not the overdue threshold: gmail_waiting_days only decides when a conversation is overdue.
        A later reply from someone else ends the wait; automatic messages (out-of-office, bounces,
        lists) don't count as replies.
        """
        acc = self.account(selector)
        lookback, scan = self.waiting_lookback_days(), self.settings.gmail_waiting_scan
        q = f"in:sent newer_than:{lookback}d"
        seen, thread_ids = set(exclude or ()), []
        listed, page, truncated = 0, None, False
        for _ in range(20):  # hard stop on pagination
            data = await self._list(acc, q, min(100, scan - listed), page)
            refs = [x for x in data.get("messages") or [] if isinstance(x, dict)]
            listed += len(refs)
            for x in refs:
                t = x.get("threadId")
                if t and t not in seen:
                    seen.add(t)
                    thread_ids.append(str(t))
            page = data.get("nextPageToken")
            if not page or not refs:
                break
            if listed >= scan:
                truncated = True
                break
        sem = asyncio.Semaphore(self.settings.gmail_fetch_concurrency)

        async def one(tid: str) -> dict | None:
            async with sem:
                try:
                    return await self.connector.call(acc, lambda tok: self.connector.gmail.get_thread(tok, tid, "metadata"))
                except GmailUnavailable as exc:
                    if exc.http_status == 404:
                        return None
                    raise

        async def full(mid: str) -> ParsedMessage | None:
            async with sem:
                try:
                    return parse_message(await self._get(acc, mid, "full"))
                except GmailUnavailable as exc:
                    if exc.http_status == 404:
                        return None
                    raise

        me = self._my_addresses(acc)
        candidates: list[ParsedMessage] = []
        for thread in await asyncio.gather(*(one(t) for t in thread_ids)):
            if not thread:
                continue
            msgs = sorted((parse_message(m) for m in thread.get("messages") or [] if isinstance(m, dict)),
                          key=lambda m: m.date or datetime.min.replace(tzinfo=self._tz(acc)))  # fmt: skip
            # The latest message that counts: automatic messages from others aren't answers.
            meaningful = [m for m in msgs if self._from_me(acc, m) or not ea.is_automated(m)[0]]
            if not meaningful or not self._from_me(acc, meaningful[-1]):
                continue
            last = meaningful[-1]
            if not any(a.email and a.email not in me for a in [*last.to, *last.cc]):
                continue  # sent only to yourself
            candidates.append(last)
        # Only my latest message is read in full, to judge whether it asks anything; it isn't stored.
        out: list[EmailSummary] = []
        for mine in await asyncio.gather(*(full(m.id) for m in candidates)):
            if mine is None:
                continue
            exp = ea.expected_response(mine, me | {mine.sender.email or ""})
            if not exp.expects_response:
                continue
            item = self._summary(acc, mine, "body")
            item.category, item.response_expected = ea.WAITING, False
            item.waiting_on = [Person.of(p) for p in [*mine.to, *mine.cc] if p.email in exp.waiting_on]
            item.reasons = [exp.reason + "; no reply in this conversation yet."]
            item.action_items, item.deadline, item.deadline_note = [], None, ea.NO_DEADLINE
            out.append(item)
        out.sort(key=lambda w: (-(w.date.timestamp() if w.date else 0), w.thread_id))
        logger.info("Gmail %s account %s: waiting over %d conversation(s), %d found, truncated %s.",
                    acc.label, acc.id, len(thread_ids), len(out), truncated)  # fmt: skip
        return WaitingResult(items=out, lookback_days=lookback, examined=len(thread_ids), truncated=truncated), acc

    async def briefing(self, selector: str, section_limit: int | None = None, scan: int | None = None) -> Briefing:
        acc = self.account(selector)
        per = section_limit or self.settings.gmail_briefing_section_limit
        scan = max(1, min(scan or self.settings.gmail_briefing_scan, 100))
        data = await self._list(acc, "in:inbox is:unread", scan)
        ids = [str(x["id"]) for x in (data.get("messages") or []) if isinstance(x, dict) and x.get("id")][:scan]
        msgs, _ = await self._get_many(acc, ids, "full")
        summaries = sorted((self._summary(acc, m, "body") for m in msgs),
                           key=lambda s: s.date or datetime.min.replace(tzinfo=self._tz(acc)), reverse=True)  # fmt: skip
        # One section per conversation: the most important category of its unread messages wins.
        best: dict[str, EmailSummary] = {}
        for s in summaries:
            cur = best.get(s.thread_id)
            if cur is None or ea.priority(s.category) < ea.priority(cur.category):
                best[s.thread_id] = s
        buckets: dict[str, list[EmailSummary]] = {c: [] for c in ea.CATEGORIES}
        for s in best.values():
            buckets[s.category].append(s)
        waiting, _ = await self.waiting_scan(selector, exclude=set(best))
        buckets[ea.WAITING] = waiting.items
        titles = [(ea.URGENT, "Important unread"), (ea.REPLY, "Needs your reply"), (ea.ACTION, "Action required"),
                  (ea.WAITING, "Waiting for others"), (ea.FYI, "For your information")]  # fmt: skip
        sections = []
        for cat, title in titles:
            items = sorted(buckets[cat], key=lambda s: s.date or datetime.min.replace(tzinfo=self._tz(acc)), reverse=True)
            sections.append(BriefingSection(title=title, category=cat, total=len(items), items=items[:per]))
        logger.info("Gmail %s account %s: briefing over %d unread message(s).", acc.label, acc.id, len(msgs))
        return Briefing(account=self._ref(acc), generated_at=self._now(acc), unread_examined=len(msgs),
                        more_unread=bool(data.get("nextPageToken")), sections=sections,
                        waiting_truncated=waiting.truncated)  # fmt: skip

    async def action_items(self, selector: str, search: EmailSearch | None = None, limit: int | None = None) -> ActionItemList:
        acc = self.account(selector)
        q = search.build() if search else "in:inbox newer_than:14d"
        n = max(1, min(limit or self.settings.gmail_action_scan, 100))
        data = await self._list(acc, q, n)
        ids = [str(x["id"]) for x in (data.get("messages") or []) if isinstance(x, dict) and x.get("id")][:n]
        msgs, _ = await self._get_many(acc, ids, "full")
        items: list[ea.ActionItem] = []
        for m in msgs:
            s = self._summary(acc, m, "body")
            if s.category in (ea.URGENT, ea.ACTION, ea.REPLY):
                items.extend(s.action_items)
        items.sort(key=lambda i: (i.deadline is None or i.deadline.date is None,
                                  i.deadline.date if i.deadline and i.deadline.date else date.max,
                                  -(i.received.timestamp() if i.received else 0)))  # fmt: skip
        return ActionItemList(account=self._ref(acc), query=q, examined=len(msgs), items=items[:50])
