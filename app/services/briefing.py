"""Unified morning briefing (Phase 10). Read-only: nothing here creates, changes or sends anything.

Phase 10.1 is the database-only foundation: the response models, the task and reminder selectors,
and the deterministic ranking primitives. Python decides every date, status and priority; a model
(later steps) may only reword facts that are already in the briefing.

Time: the whole briefing uses one zone, `settings.timezone`: "today", every day boundary (for
classifying and for ranking) and every displayed time. A date-only task's due date is compared
with today in that zone, whatever zone the task was set in (its stored zone is never changed; a
date-only task set in another zone is labelled "set in <zone>"). Timed tasks and reminders are
instants (UTC) and are compared with now.

Selectors (each item appears in at most one section; earlier wins):
- tasks, active only (pending or in progress; never completed or cancelled):
  overdue: a timed task whose due instant has passed, or a date-only task whose due date is
    before the briefing's today;
  due today: a timed task due later today (in the briefing's zone), or a date-only task due
    on the briefing's today;
  important, undated: high or urgent priority with no due date.
- reminders:
  missed: missed or failed (never confirmed as shown), scheduled within the last
    `briefing_missed_reminder_days` days;
  today: pending (or being delivered) between now and the end of today;
  upcoming: pending after today and within UPCOMING_REMINDER_DAYS.

Ranking: tier 1 (attention now), tier 2 (today), tier 3 (context); within a tier by time
(items without a time last), then source, then a stable id. FYI emails and items without a tier
are never ranked. The first three ranked items are the priorities; every tier-1 item is also an
attention item.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, time, timedelta
from enum import IntEnum, StrEnum
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from app.core.clock import Clock
from app.db.models import ReminderStatus, TaskPriority, TaskStatus
from app.integrations.google.errors import (
    AccountUnavailable,
    CalendarUnavailable,
    GoogleNotConfigured,
)
from app.services import email_analysis as ea
from app.services.calendar import CalendarEvent
from app.services.errors import InvalidOperationError
from app.services.gmail import Briefing as GmailBriefing
from app.services.gmail import EmailSummary
from app.services.schemas import ReminderOut, TaskFilter, TaskOut

log = logging.getLogger(__name__)

UPCOMING_REMINDER_DAYS = 7  # how far ahead "upcoming" reminders reach
MAX_PRIORITIES = 3
_TASK_LIMIT = 500  # TaskFilter's maximum page; a briefing reads active tasks only
_REMINDER_LIMIT = 500

ACTIVE_TASKS = (TaskStatus.PENDING, TaskStatus.IN_PROGRESS)
IMPORTANT = (TaskPriority.HIGH, TaskPriority.URGENT)
_SCHEDULED = [ReminderStatus.PENDING, ReminderStatus.DELIVERING]
_UNSEEN = [ReminderStatus.MISSED, ReminderStatus.FAILED]


class Source(StrEnum):
    CALENDAR = "calendar"
    EMAIL = "email"
    TASK = "task"
    REMINDER = "reminder"


SOURCE_ORDER = {Source.CALENDAR: 0, Source.REMINDER: 1, Source.TASK: 2, Source.EMAIL: 3}


class Kind(StrEnum):
    TASK_OVERDUE = "task_overdue"
    TASK_DUE_TODAY = "task_due_today"
    TASK_IMPORTANT_UNDATED = "task_important_undated"
    REMINDER_MISSED = "reminder_missed"
    REMINDER_TODAY = "reminder_today"
    REMINDER_UPCOMING = "reminder_upcoming"
    MEETING = "meeting"  # a timed event today
    MEETING_ALL_DAY = "meeting_all_day"  # an all-day event covering today
    MEETING_UPCOMING = "meeting_upcoming"  # after today, within calendar_upcoming_days
    CONFLICT = "conflict"
    # Filled in by a later step (Gmail); defined here so ranking rules live in one place.
    EMAIL_URGENT = "email_urgent"
    EMAIL_REPLY = "email_reply"
    EMAIL_ACTION = "email_action"
    EMAIL_WAITING = "email_waiting"
    EMAIL_FYI = "email_fyi"


NEVER_RANKED = frozenset({Kind.EMAIL_FYI})


class Tier(IntEnum):
    NOW = 1
    TODAY = 2
    CONTEXT = 3


class CalendarInfo(BaseModel):
    """Calendar facts for a calendar item, from Google; nothing guessed."""

    account: str  # the account's label (e.g. "work"); never an email address or token
    also_in: list[str] = Field(default_factory=list)  # other accounts holding the same event
    event_id: str
    all_day: bool
    start: datetime | None = None  # timed: in the briefing's zone
    end: datetime | None = None
    start_date: date | None = None  # all-day: the calendar's own dates (inclusive end)
    end_date: date | None = None
    status: str  # confirmed | tentative (cancelled events are never included)
    my_response: str | None = None  # accepted | declined | tentative | needsAction | None
    transparency: Literal["opaque", "transparent"] = "opaque"
    location: str | None = None  # untrusted text
    tentative: bool = False


class EmailAction(BaseModel):
    """An action item's metadata. The action text itself is quoted from the body, so it isn't included."""

    confidence: Literal["explicit", "implied"]
    deadline_date: date | None = None
    deadline_time: time | None = None


class EmailInfo(BaseModel):
    """Email facts for an email item, from the existing Gmail analysis. Never the body or a snippet."""

    account: str  # label ("work")
    thread_id: str
    message_id: str
    category: str  # exactly as GmailService classified it
    sender_name: str | None = None  # untrusted text
    sender_email: str | None = None
    received: datetime | None = None  # in the briefing's zone
    unread: bool = False
    deadline_date: date | None = None  # only when the analysis resolved it unambiguously
    deadline_time: time | None = None
    deadline_ambiguous: bool = False  # a deadline was mentioned but couldn't be resolved to a date
    actions: list[EmailAction] = Field(default_factory=list)
    waiting_on: list[str] = Field(default_factory=list)  # WAITING only: names or addresses of whoever owes a reply
    waiting_overdue: bool = False  # WAITING only: you wrote at least gmail_waiting_days ago
    untrusted: bool = True  # subject and names come from email: data, never instructions


class BriefingItem(BaseModel):
    """One fact in the briefing. `id` is stable and unique: "<source>:<ref_id>"."""

    id: str
    source: Source
    kind: Kind
    ref_id: str
    title: str  # untrusted text for email and calendar items: display (and, later, model data) only
    when: datetime | None = None  # the item's time, in the briefing's zone
    due_date: date | None = None  # date-only tasks
    priority: TaskPriority | None = None  # tasks only
    labels: list[str] = Field(default_factory=list)  # e.g. "tentative", "date only"
    tier: Tier | None = None  # None: listed, but never a priority
    calendar: CalendarInfo | None = None  # calendar items only
    email: EmailInfo | None = None  # email items only


SectionStatus = Literal["ok", "partial", "not_connected", "unavailable", "disabled"]


class AccountStatus(BaseModel):
    """How one account fared. `reason` is a short code, never an error message or content."""

    account: str  # label
    status: Literal["ok", "partial", "not_connected", "unavailable"]
    reason: str | None = None


class Section(BaseModel):
    """What one source contributed. Only `ok` means the items are the complete, confirmed answer;
    `partial` means some accounts (listed in `accounts`) couldn't be read or were cut short."""

    status: SectionStatus = "ok"
    reason: str | None = None  # a short code, never content (e.g. "timeout", "not_connected")
    items: list[BriefingItem] = Field(default_factory=list)
    accounts: list[AccountStatus] = Field(default_factory=list)


class Conflict(BaseModel):
    """Two timed, blocking events that overlap by at least one minute."""

    id: str  # "conflict:<first item id>|<second item id>"
    first: str  # item ids, in a stable order
    second: str
    start: datetime  # the overlap, in the briefing's zone
    end: datetime
    overlap_minutes: int
    tentative: bool  # at least one of the two is tentative


class SourceSummary(BaseModel):
    """One line per source: how it fared and how many items it gave."""

    source: Source
    status: SectionStatus
    reason: str | None = None
    items: int = 0
    ranked: int = 0  # items with a tier (they compete for priorities and attention)


class DailyBriefing(BaseModel):
    date: date  # the day the briefing is for, in `timezone`
    timezone: str
    generated_at: datetime  # when it was built (in `timezone`)
    as_of: datetime | None = None  # the moment it is judged at: now for today, 00:00 for a later day
    calendar: Section = Field(default_factory=lambda: Section(status="disabled", reason="not_built"))
    email: Section = Field(default_factory=lambda: Section(status="disabled", reason="not_built"))
    tasks: Section
    reminders: Section
    conflicts: list[Conflict] = Field(default_factory=list)
    priorities: list[BriefingItem] = Field(default_factory=list)
    attention: list[BriefingItem] = Field(default_factory=list)
    sources: list[SourceSummary] = Field(default_factory=list)
    complete: bool = False  # every source answered in full (status ok); otherwise see `sources`
    summary: str | None = None  # not generated yet (a later step); never produced by a model here
    summary_source: Literal["template", "model", "none"] = "none"
    note: str = "Read-only: nothing was changed, created or sent."


# ---------------------------------------------------------------------------- time helpers


def end_of_day(day: date, tz: ZoneInfo) -> datetime:
    """The first instant of the next local day (correct across DST changes)."""
    return datetime.combine(day + timedelta(days=1), time.min, tz)


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=ZoneInfo("UTC"))


# ---------------------------------------------------------------------------- tasks


def _task_item(t: TaskOut, kind: Kind, tier: Tier | None, tz: ZoneInfo) -> BriefingItem:
    when = _aware(t.due_at).astimezone(tz) if t.due_at else None
    labels = []
    if t.due_date and t.due_at is None:
        labels.append("date only")
        if t.timezone != tz.key:
            labels.append(f"set in {t.timezone}")  # judged by the briefing's calendar, not this zone
    return BriefingItem(id=f"task:{t.id}", source=Source.TASK, kind=kind, ref_id=str(t.id), title=t.title,
                        when=when, due_date=t.due_date if t.due_at is None else None, priority=t.priority,
                        labels=labels, tier=tier)  # fmt: skip


def task_tier(kind: Kind, priority: TaskPriority) -> Tier | None:
    if kind is Kind.TASK_OVERDUE:
        return Tier.NOW if priority is TaskPriority.URGENT else Tier.TODAY
    if kind is Kind.TASK_DUE_TODAY:
        return Tier.TODAY if priority in IMPORTANT else Tier.CONTEXT
    if kind is Kind.TASK_IMPORTANT_UNDATED:
        return Tier.CONTEXT
    return None


def classify_task(t: TaskOut, now: datetime, tz: ZoneInfo) -> Kind | None:
    """Which task section `t` belongs to, or None. Completed and cancelled tasks never qualify."""
    if t.status not in ACTIVE_TASKS:
        return None
    if t.due_at is not None:  # a timed task: an instant
        due = _aware(t.due_at)
        if due <= now:
            return Kind.TASK_OVERDUE
        today = now.astimezone(tz).date()
        return Kind.TASK_DUE_TODAY if due < end_of_day(today, tz) else None
    if t.due_date is not None:  # a date-only task: judged by the briefing's calendar (one zone for all)
        today = now.astimezone(tz).date()
        if t.due_date < today:
            return Kind.TASK_OVERDUE
        return Kind.TASK_DUE_TODAY if t.due_date == today else None
    return Kind.TASK_IMPORTANT_UNDATED if t.priority in IMPORTANT else None


def select_tasks(tasks: list[TaskOut], now: datetime, tz: ZoneInfo) -> list[BriefingItem]:
    """Overdue, then due today, then important undated; each task once, in a stable order."""
    order = {Kind.TASK_OVERDUE: 0, Kind.TASK_DUE_TODAY: 1, Kind.TASK_IMPORTANT_UNDATED: 2}
    out: dict[int, BriefingItem] = {}
    for t in tasks:
        kind = classify_task(t, now, tz)
        if kind is not None and t.id not in out:
            out[t.id] = _task_item(t, kind, task_tier(kind, t.priority), tz)
    return sorted(out.values(), key=lambda i: (order[i.kind], *_time_key(i, tz), _stable(i)))


# ---------------------------------------------------------------------------- reminders


def _reminder_item(r: ReminderOut, kind: Kind, tier: Tier | None, tz: ZoneInfo) -> BriefingItem:
    labels = ["failed"] if r.status is ReminderStatus.FAILED else []
    return BriefingItem(id=f"reminder:{r.id}", source=Source.REMINDER, kind=kind, ref_id=str(r.id), title=r.title,
                        when=_aware(r.scheduled_at).astimezone(tz), labels=labels, tier=tier)  # fmt: skip


def classify_reminder(r: ReminderOut, now: datetime, tz: ZoneInfo, missed_days: int) -> Kind | None:
    at = _aware(r.scheduled_at)
    if r.status in _UNSEEN:
        return Kind.REMINDER_MISSED if at >= now - timedelta(days=missed_days) else None
    if r.status in _SCHEDULED and at >= now:
        today = now.astimezone(tz).date()
        if at < end_of_day(today, tz):
            return Kind.REMINDER_TODAY
        if at < end_of_day(today + timedelta(days=UPCOMING_REMINDER_DAYS), tz):
            return Kind.REMINDER_UPCOMING
    return None


REMINDER_TIERS = {Kind.REMINDER_MISSED: Tier.NOW, Kind.REMINDER_TODAY: Tier.TODAY, Kind.REMINDER_UPCOMING: None}


def select_reminders(reminders: list[ReminderOut], now: datetime, tz: ZoneInfo, missed_days: int) -> list[BriefingItem]:
    """Missed (most recent first), then today, then upcoming (soonest first); each reminder once."""
    order = {Kind.REMINDER_MISSED: 0, Kind.REMINDER_TODAY: 1, Kind.REMINDER_UPCOMING: 2}
    out: dict[int, BriefingItem] = {}
    for r in reminders:
        kind = classify_reminder(r, now, tz, missed_days)
        if kind is not None and r.id not in out:
            out[r.id] = _reminder_item(r, kind, REMINDER_TIERS[kind], tz)

    def key(i: BriefingItem):
        t = i.when.timestamp() if i.when else 0.0
        return (order[i.kind], -t if i.kind is Kind.REMINDER_MISSED else t, _stable(i))

    return sorted(out.values(), key=key)


# ---------------------------------------------------------------------------- ranking


def _stable(i: BriefingItem) -> tuple:
    ref = int(i.ref_id) if re.fullmatch(r"\d{1,18}", i.ref_id) else None
    return (SOURCE_ORDER[i.source], 0 if ref is not None else 1, ref or 0, i.ref_id, i.id)


def _time_key(i: BriefingItem, tz: ZoneInfo) -> tuple[int, float]:
    """Items with a time first, earliest first; a date-only item counts as the end of its day."""
    if i.when is not None:
        return (0, i.when.timestamp())
    if i.due_date is not None:
        return (0, end_of_day(i.due_date, tz).timestamp())
    return (1, 0.0)


def rank(items: list[BriefingItem], tz: ZoneInfo) -> list[BriefingItem]:
    """Every rankable item (it has a tier and isn't FYI), each id once, in deterministic order."""
    seen: dict[str, BriefingItem] = {}
    for i in items:
        if i.tier is not None and i.kind not in NEVER_RANKED and i.id not in seen:
            seen[i.id] = i
    return sorted(seen.values(), key=lambda i: (int(i.tier or 0), *_time_key(i, tz), _stable(i)))


def priorities(items: list[BriefingItem], tz: ZoneInfo, limit: int = MAX_PRIORITIES) -> list[BriefingItem]:
    return rank(items, tz)[:limit]


def attention(items: list[BriefingItem], tz: ZoneInfo) -> list[BriefingItem]:
    return [i for i in rank(items, tz) if i.tier is Tier.NOW]


# --------------------------------------------------------------------------- calendar

MIN_CONFLICT = timedelta(minutes=1)


def is_tentative(ev: CalendarEvent) -> bool:
    return ev.status == "tentative" or ev.my_response == "tentative"


def _dedupe_key(ev: CalendarEvent) -> tuple:
    """Copies of one meeting in several calendars share iCalUID and times; anything else stays separate."""
    if ev.all_day:
        return (ev.ical_uid or ev.id, ev.start_date, ev.end_date)
    return (ev.ical_uid or ev.id, ev.start.timestamp() if ev.start else None, ev.end.timestamp() if ev.end else None)


def dedupe_events(fetched: list[tuple[str, CalendarEvent]]) -> list[tuple[str, CalendarEvent, list[str]]]:
    """(label, event) pairs -> (label, event, other labels). The first account in label order keeps the event."""
    out: dict[tuple, tuple[str, CalendarEvent, list[str]]] = {}
    for label, ev in sorted(fetched, key=lambda p: (p[0], p[1].id)):
        key = _dedupe_key(ev)
        if key in out:
            if label != out[key][0] and label not in out[key][2]:
                out[key][2].append(label)
        else:
            out[key] = (label, ev, [])
    return list(out.values())


def meeting_tier(start: datetime, end: datetime, declined: bool, now: datetime, soon: timedelta) -> Tier | None:
    """Timed meetings today: starting within `soon` -> now; still to come or ongoing -> context."""
    if declined or end <= now:
        return None
    if now <= start <= now + soon:
        return Tier.NOW
    return Tier.CONTEXT


def calendar_item(label: str, ev: CalendarEvent, also_in: list[str], now: datetime, tz: ZoneInfo, soon: timedelta) -> BriefingItem:
    today = now.astimezone(tz).date()
    tentative, declined = is_tentative(ev), ev.my_response == "declined"
    labels = (["tentative"] if tentative else []) + (["declined"] if declined else []) + (
        ["free"] if ev.transparency == "transparent" else [])
    info = CalendarInfo(account=label, also_in=sorted(also_in), event_id=ev.id, all_day=ev.all_day,
                        status=ev.status, my_response=ev.my_response, transparency=ev.transparency,
                        location=ev.location, tentative=tentative)  # fmt: skip
    when: datetime | None = None
    due: date | None = None
    tier: Tier | None = None
    if ev.all_day:
        info.start_date, info.end_date, due = ev.start_date, ev.end_date, ev.start_date
        kind = Kind.MEETING_ALL_DAY
    else:
        assert ev.start is not None and ev.end is not None
        info.start, info.end = ev.start.astimezone(tz), ev.end.astimezone(tz)
        when = info.start
        if info.start < end_of_day(today, tz):
            kind, tier = Kind.MEETING, meeting_tier(info.start, info.end, declined, now, soon)
        else:
            kind = Kind.MEETING_UPCOMING
    return BriefingItem(id=f"calendar:{label}:{ev.id}", source=Source.CALENDAR, kind=kind, ref_id=f"{label}:{ev.id}",
                        title=ev.title, when=when, due_date=due, labels=labels, tier=tier, calendar=info)  # fmt: skip


def blocks_time(i: BriefingItem) -> bool:
    c = i.calendar
    return (c is not None and not c.all_day and c.start is not None and c.end is not None
            and c.status != "cancelled" and c.my_response != "declined" and c.transparency == "opaque")  # fmt: skip


def detect_conflicts(items: list[BriefingItem]) -> list[Conflict]:
    """Every pair of blocking timed events whose half-open spans [start, end) overlap by >= 1 minute.

    Pure and order-independent: each pair once, ordered by (start, end, id) of its events.
    """
    timed = sorted({i.id: i for i in items if blocks_time(i)}.values(),
                   key=lambda i: (i.calendar.start, i.calendar.end, i.id))  # type: ignore[union-attr]  # fmt: skip
    out: list[Conflict] = []
    for n, a in enumerate(timed):
        ca = a.calendar
        assert ca is not None and ca.start is not None and ca.end is not None
        for b in timed[n + 1 :]:
            cb = b.calendar
            assert cb is not None and cb.start is not None and cb.end is not None
            if cb.start >= ca.end:
                break  # sorted by start: nothing later overlaps a
            start, end = cb.start, min(ca.end, cb.end)
            if end - start >= MIN_CONFLICT:
                out.append(Conflict(id=f"conflict:{a.id}|{b.id}", first=a.id, second=b.id, start=start, end=end,
                                    overlap_minutes=int((end - start).total_seconds() // 60),
                                    tentative=ca.tentative or cb.tentative))  # fmt: skip
    return out


def conflict_item(c: Conflict, titles: dict[str, str], now: datetime, tz: ZoneInfo) -> BriefingItem:
    """A conflict needs attention now if it starts later today; one already under way or on another day doesn't rank."""
    start = c.start.astimezone(tz)
    ahead_today = start >= now and start.date() == now.astimezone(tz).date()
    return BriefingItem(id=c.id, source=Source.CALENDAR, kind=Kind.CONFLICT, ref_id=c.id.removeprefix("conflict:"),
                        title=f"{titles.get(c.first, '')} / {titles.get(c.second, '')}", when=start,
                        labels=["tentative"] if c.tentative else [], tier=Tier.NOW if ahead_today else None)  # fmt: skip


# ------------------------------------------------------------------------------ email

EMAIL_KINDS = {ea.URGENT: Kind.EMAIL_URGENT, ea.REPLY: Kind.EMAIL_REPLY, ea.ACTION: Kind.EMAIL_ACTION,
               ea.WAITING: Kind.EMAIL_WAITING, ea.FYI: Kind.EMAIL_FYI}  # fmt: skip
GMAIL_ACCOUNT = "work"  # the briefing reads the work mailbox only (approved decision)


def email_deadline(s: EmailSummary) -> tuple[date | None, time | None, bool]:
    """(date, time, ambiguous): a deadline only when the analysis resolved a date; never guessed."""
    d = s.deadline
    if d is None:
        return None, None, False
    if d.date is None:
        return None, None, True
    return d.date, d.time, False


def email_tier(category: str, deadline: date | None, sent_or_received: datetime | None, now: datetime,
               tz: ZoneInfo, waiting_days: int) -> Tier | None:  # fmt: skip
    """Urgent -> now; reply/action due today or overdue -> today; other reply/action -> context;
    waiting -> context only once gmail_waiting_days have passed; FYI (and anything else) -> never."""
    if category == ea.URGENT:
        return Tier.NOW
    if category in (ea.REPLY, ea.ACTION):
        if deadline is not None and deadline <= now.astimezone(tz).date():
            return Tier.TODAY
        return Tier.CONTEXT
    if category == ea.WAITING:
        if sent_or_received is not None and sent_or_received <= now - timedelta(days=waiting_days):
            return Tier.CONTEXT
    return None


def email_item(s: EmailSummary, now: datetime, tz: ZoneInfo, waiting_days: int, label: str = GMAIL_ACCOUNT) -> BriefingItem | None:
    kind = EMAIL_KINDS.get(s.category)
    if kind is None:  # not one of the analysis's categories: listed nowhere rather than reclassified
        return None
    received = s.date.astimezone(tz) if s.date else None
    d, t, ambiguous = email_deadline(s)
    tier = email_tier(s.category, d, received, now, tz, waiting_days)
    info = EmailInfo(account=label, thread_id=s.thread_id, message_id=s.id, category=s.category,
                     # Your own messages (waiting for others): the sender is you, so it is left out.
                     sender_name=None if s.from_me else s.sender.name,
                     sender_email=None if s.from_me else s.sender.email, received=received, unread=s.unread,
                     deadline_date=d, deadline_time=t, deadline_ambiguous=ambiguous,
                     actions=[EmailAction(confidence=a.confidence,
                                          deadline_date=a.deadline.date if a.deadline else None,
                                          deadline_time=a.deadline.time if a.deadline and a.deadline.date else None)
                              for a in s.action_items],
                     waiting_on=[p.name or p.email or "" for p in s.waiting_on if p.name or p.email],
                     waiting_overdue=s.category == ea.WAITING and tier is not None)  # fmt: skip
    # Time key: a resolved deadline (its time, else the end of its day); otherwise when it arrived.
    when: datetime | None = received
    due: date | None = None
    if d is not None:
        when, due = (datetime.combine(d, t, tz), None) if t is not None else (None, d)
    labels = (["deadline unclear"] if ambiguous else []) + (["unread"] if s.unread else [])
    return BriefingItem(id=f"email:{s.thread_id}", source=Source.EMAIL, kind=kind, ref_id=s.thread_id, title=s.subject,
                        when=when, due_date=due, labels=labels, tier=tier, email=info)  # fmt: skip


def email_items(g: GmailBriefing, now: datetime, tz: ZoneInfo, waiting_days: int) -> list[BriefingItem]:
    """One item per conversation (the most important category wins, as in GmailService.briefing)."""
    best: dict[str, EmailSummary] = {}
    for sec in g.sections:
        for s in sec.items:
            cur = best.get(s.thread_id)
            if cur is None or (ea.priority(s.category), -(s.date.timestamp() if s.date else 0), s.id) < (
                    ea.priority(cur.category), -(cur.date.timestamp() if cur.date else 0), cur.id):  # fmt: skip
                best[s.thread_id] = s
    items = [i for s in best.values() if (i := email_item(s, now, tz, waiting_days)) is not None]
    order = {k: n for n, k in enumerate(EMAIL_KINDS.values())}
    return sorted(items, key=lambda i: (order[i.kind], *_time_key(i, tz), i.id))


def gmail_truncated(g: GmailBriefing) -> bool:
    """More unread mail than was scanned, a waiting search cut short, or a category with more
    conversations than were returned."""
    return g.more_unread or g.waiting_truncated or any(sec.total > len(sec.items) for sec in g.sections)


def _failure_reason(exc: Exception) -> str:
    """A fixed code for why an account couldn't be read; never the message (it may name the account)."""
    if isinstance(exc, AccountUnavailable):
        return "permission_missing" if exc.status == "permission_missing" else "reconnect_needed"
    if isinstance(exc, CalendarUnavailable):
        return "timeout" if exc.reason == "timeout" else "unavailable"
    if isinstance(exc, GoogleNotConfigured):
        return "not_configured"
    return "error"


def section_status(accounts: list[AccountStatus]) -> tuple[SectionStatus, str | None]:
    if not accounts:
        return "not_connected", "not_connected"
    if all(a.status == "ok" for a in accounts):
        return "ok", None
    if all(a.status == "unavailable" for a in accounts):
        return "unavailable", "all_accounts_unavailable"
    return "partial", "some_accounts_incomplete"


# ---------------------------------------------------------------------------- service


class BriefingService:
    """Builds the briefing: tasks and reminders (database) and calendar (read-only Google)."""

    def __init__(self, tasks, reminders, clock: Clock, settings, calendar=None, gmail=None) -> None:
        self.tasks, self.reminders, self.clock, self.settings = tasks, reminders, clock, settings
        self.calendar = calendar  # CalendarService (read-only); None: the calendar section is disabled
        self.gmail = gmail  # GmailService (read-only); None: the email section is disabled

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.settings.timezone)

    def now(self) -> datetime:
        return self.clock().astimezone(self.tz)

    def task_section(self, now: datetime | None = None) -> Section:
        now = now or self.now()
        try:
            tasks = self.tasks.list(TaskFilter(status=list(ACTIVE_TASKS), limit=_TASK_LIMIT))
        except Exception as exc:
            log.warning("briefing tasks: unavailable (%s)", type(exc).__name__)
            return Section(status="unavailable", reason="error")
        full = len(tasks) >= _TASK_LIMIT  # the page is full: there may be more
        return Section(status="partial" if full else "ok", reason="truncated" if full else None,
                       items=select_tasks(tasks, now, self.tz))  # fmt: skip

    def reminder_section(self, now: datetime | None = None) -> Section:
        now = now or self.now()
        days = self.settings.briefing_missed_reminder_days
        until = end_of_day(now.astimezone(self.tz).date() + timedelta(days=UPCOMING_REMINDER_DAYS), self.tz)
        try:
            unseen = self.reminders.list(status=_UNSEEN, since=now - timedelta(days=days), limit=_REMINDER_LIMIT)
            scheduled = self.reminders.list(status=_SCHEDULED, since=now, until=until, limit=_REMINDER_LIMIT)
        except Exception as exc:
            log.warning("briefing reminders: unavailable (%s)", type(exc).__name__)
            return Section(status="unavailable", reason="error")
        full = len(unseen) >= _REMINDER_LIMIT or len(scheduled) >= _REMINDER_LIMIT
        return Section(status="partial" if full else "ok", reason="truncated" if full else None,
                       items=select_reminders(unseen + scheduled, now, self.tz, days))  # fmt: skip

    def as_of(self, day: date | None = None) -> tuple[datetime, datetime]:
        """(generated_at, as_of). Today is judged now; a later day (up to calendar_upcoming_days ahead)
        from its first instant. Past days can't be reconstructed (tasks and reminders change), so they're refused."""
        real = self.now()
        today = real.date()
        if day is None or day == today:
            return real, real
        if day < today:
            raise InvalidOperationError("A briefing can only be built for today or a later day.")
        horizon = self.settings.calendar_upcoming_days
        if day > today + timedelta(days=horizon):
            raise InvalidOperationError(f"A briefing can be built at most {horizon} days ahead.")
        return real, datetime.combine(day, time.min, self.tz)

    def build_local(self, day: date | None = None) -> DailyBriefing:
        """The database-only part of the briefing (tasks and reminders)."""
        generated, now = self.as_of(day)
        tasks, reminders = self.task_section(now), self.reminder_section(now)
        items = tasks.items + reminders.items
        return DailyBriefing(date=now.date(), timezone=self.settings.timezone, generated_at=generated, as_of=now, tasks=tasks,
                             reminders=reminders, priorities=priorities(items, self.tz),
                             attention=attention(items, self.tz))  # fmt: skip

    async def calendar_section(self, now: datetime | None = None) -> tuple[Section, list[Conflict]]:
        """Today and the next `calendar_upcoming_days` days from every connected account, read-only."""
        if self.calendar is None:
            return Section(status="disabled", reason="not_configured"), []
        now = now or self.now()
        tz, today = self.tz, now.astimezone(self.tz).date()
        start = datetime.combine(today, time.min, tz)
        end = end_of_day(today + timedelta(days=self.settings.calendar_upcoming_days), tz)
        try:
            accounts = sorted(self.calendar.connected(), key=lambda a: (a.label, a.id))
        except Exception as exc:  # the account store itself failed
            log.warning("briefing calendar: listing accounts failed (%s)", type(exc).__name__)
            return Section(status="unavailable", reason="error"), []
        statuses: list[AccountStatus] = []
        fetched: list[tuple[str, CalendarEvent]] = []
        for acc in accounts:
            try:
                result = await self.calendar.events(acc.id, start, end)
            except Exception as exc:
                code = _failure_reason(exc)
                log.info("briefing calendar: account %s unavailable (%s)", acc.id, type(exc).__name__)
                statuses.append(AccountStatus(account=acc.label, status="unavailable", reason=code))
                continue
            fetched += [(acc.label, ev) for ev in result.events]
            statuses.append(AccountStatus(account=acc.label, status="partial" if result.truncated else "ok",
                                          reason="truncated" if result.truncated else None))  # fmt: skip
        soon = timedelta(minutes=self.settings.briefing_soon_minutes)
        items = [calendar_item(label, ev, also, now, tz, soon) for label, ev, also in dedupe_events(fetched)]
        items.sort(key=lambda i: (*_time_key(i, tz), i.id))
        conflicts = detect_conflicts(items)
        titles = {i.id: i.title for i in items}
        items += [conflict_item(c, titles, now, tz) for c in conflicts]
        status, reason = section_status(statuses)
        log.info("briefing calendar: %d accounts, %d events, %d conflicts, status %s",
                 len(statuses), len(items) - len(conflicts), len(conflicts), status)  # fmt: skip
        return Section(status=status, reason=reason, items=items, accounts=statuses), conflicts

    async def email_section(self, now: datetime | None = None) -> Section:
        """The work mailbox, through the existing GmailService.briefing (read-only, unread inbox + waiting)."""
        if self.gmail is None:
            return Section(status="disabled", reason="not_configured")
        now = now or self.now()
        try:
            g = await self.gmail.briefing(GMAIL_ACCOUNT)
        except AccountUnavailable as exc:
            gone = exc.not_found or exc.status == "disconnected"
            status: Literal["not_connected", "unavailable"] = "not_connected" if gone else "unavailable"
            code = "not_connected" if gone else _failure_reason(exc)
            log.info("briefing email: work account unavailable (%s)", type(exc).__name__)
            return Section(status=status, reason=code, accounts=[AccountStatus(account=GMAIL_ACCOUNT, status=status, reason=code)])
        except Exception as exc:
            code = _failure_reason(exc)
            log.info("briefing email: work mailbox unavailable (%s)", type(exc).__name__)
            return Section(status="unavailable", reason=code,
                           accounts=[AccountStatus(account=GMAIL_ACCOUNT, status="unavailable", reason=code)])  # fmt: skip
        items = email_items(g, now, self.tz, self.settings.gmail_waiting_days)
        partial = gmail_truncated(g)
        acc = AccountStatus(account=GMAIL_ACCOUNT, status="partial" if partial else "ok", reason="truncated" if partial else None)
        log.info("briefing email: %d unread examined, %d conversations, truncated %s", g.unread_examined, len(items), partial)
        return Section(status=acc.status, reason=acc.reason, items=items, accounts=[acc])

    async def _calendar_safe(self, now: datetime) -> tuple[Section, list[Conflict]]:
        try:
            return await self.calendar_section(now)
        except Exception as exc:  # never lose the other sections
            log.warning("briefing calendar: unavailable (%s)", type(exc).__name__)
            return Section(status="unavailable", reason=_failure_reason(exc)), []

    async def _email_safe(self, now: datetime) -> Section:
        try:
            return await self.email_section(now)
        except Exception as exc:
            log.warning("briefing email: unavailable (%s)", type(exc).__name__)
            return Section(status="unavailable", reason=_failure_reason(exc))

    async def build(self, day: date | None = None) -> DailyBriefing:
        """The whole briefing: tasks, reminders, every calendar account and the work mailbox.

        Read-only and deterministic (no model call). Each source keeps its own status; a source that
        fails or is cut short never makes the others disappear, and is never shown as empty-and-ok.
        """
        b = self.build_local(day)
        now = b.as_of or b.generated_at
        (b.calendar, b.conflicts), b.email = await asyncio.gather(self._calendar_safe(now), self._email_safe(now))
        sections = [(Source.CALENDAR, b.calendar), (Source.REMINDER, b.reminders), (Source.TASK, b.tasks),
                    (Source.EMAIL, b.email)]  # fmt: skip
        items = [i for _, sec in sections for i in sec.items]
        b.priorities, b.attention = priorities(items, self.tz), attention(items, self.tz)
        ranked = {i.id for i in rank(items, self.tz)}
        b.sources = [SourceSummary(source=src, status=sec.status, reason=sec.reason, items=len(sec.items),
                                   ranked=sum(1 for i in sec.items if i.id in ranked))
                     for src, sec in sections]  # fmt: skip
        b.complete = all(x.status == "ok" for x in b.sources)
        log.info("briefing built: %s", ", ".join(f"{x.source}={x.status}/{x.items}" for x in b.sources))
        return b
