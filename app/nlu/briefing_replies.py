"""Phase 10.7: chat replies for the daily briefing, written from a built DailyBriefing (deterministic).

A focused reply ("top priorities", "meeting conflicts", ...) reads only the briefing it is given; a
source that couldn't be read is always said so, never shown as empty. Titles and subjects are
untrusted text and are cleaned (one line, bounded) before they're shown.
"""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

from app.services.briefing import DailyBriefing, Kind, Section
from app.services.briefing_summary import (
    attention_line,
    gap_sentence,
    item_phrase,
    priorities_line,
    safe_title,
)

Focus = str  # full | priorities | calendar | conflicts | email | overdue
MAX_LINES = 8
READ_ONLY = "Nothing was changed, created or sent."
AMBIGUOUS = re.compile(r"\bbriefings?\b|\bbrief\s+me\b", re.I)  # not "a brief meeting"
_MAIL = re.compile(r"\b(?:inbox|e-?mails?|mails?|gmail)\b", re.I)

CLARIFY = ("Do you mean your daily briefing for today (meetings, email, tasks and reminders)? Ask “give me my "
           "daily briefing”. For another day, ask about it directly, for example “what meetings do I have "
           "tomorrow?”, and for emails on a topic, ask “show emails about …”.")  # fmt: skip


_REQUEST = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|hey|alis|please|first|actually|wait|sorry)[\s,.!]+)*"
    r"(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
    r"(?:give|show|get|tell|brief|what|what's|whats|which|do|does|any|am|are|is|briefing|today'?s|daily|morning)\b"
    r"|\?\s*$",
    re.I,
)
STILL_WAITING = "Your email reply is still waiting for its text: send it whenever you're ready."
STILL_OPEN = "Your earlier email question is still open: answer it whenever you're ready."


def is_request(message: str) -> bool:
    """Phrased as a request or question ("give me…", "what…", "…?"), not a statement such as reply text."""
    return bool(_REQUEST.search(message))


def focus_of(message: str) -> Focus:
    m = message.lower()
    if re.search(r"\b(?:conflict|clash|overlap|double[\s-]+booked)", m):
        return "conflicts"
    if re.search(r"\b(?:priorit|important|focus\s+on|needs\s+my\s+attention)", m) and not re.search(r"\be-?mails?\b", m):
        return "priorities"
    if re.search(r"\be-?mails?\b", m):
        return "email"
    if re.search(r"\boverdue\b", m):
        return "overdue"
    if re.search(r"\bmeetings?\b", m):
        return "calendar"
    return "full"


def is_ambiguous(message: str) -> bool:
    """Mentions a briefing but isn't a clear request for today's (another day, a topic)."""
    return bool(AMBIGUOUS.search(message)) and not _MAIL.search(message)


def _hm(dt: datetime | None, tz: ZoneInfo) -> str:
    return dt.astimezone(tz).strftime("%H:%M") if dt else ""


def _cant_read(name: str, sec: Section) -> str | None:
    if sec.status == "unavailable":
        return f"I couldn't read your {name} right now, so I can't say what's there."
    if sec.status == "not_connected":
        return f"Your {name} isn't connected, so I can't say what's there."
    if sec.status == "disabled":
        return f"Your {name} isn't set up for the briefing."
    return None


def _more(lines: list[str], total: int) -> list[str]:
    return lines + ([f"…and {total - len(lines)} more."] if total > len(lines) else [])


def priorities(b: DailyBriefing) -> str:
    tz = ZoneInfo(b.timezone)
    out = [x for x in (gap_sentence(b), priorities_line(b, tz), attention_line(b, tz)) if x]
    return "\n".join(out)


def calendar(b: DailyBriefing) -> str:
    tz = ZoneInfo(b.timezone)
    if (msg := _cant_read("calendar", b.calendar)) is not None:
        return msg
    meetings = [i for i in b.calendar.items if i.kind is Kind.MEETING and "declined" not in i.labels]
    all_day = [i for i in b.calendar.items if i.kind is Kind.MEETING_ALL_DAY]
    partial = b.calendar.status == "partial"
    if not meetings and not all_day:
        return ("I found no meetings today, but some calendar results are missing." if partial
                else "You have no meetings today on your connected calendars.")  # fmt: skip
    lines = [f"Meetings today ({len(meetings)}):"] if meetings else []
    for i in meetings[:MAX_LINES]:
        c = i.calendar
        span = f"{_hm(c.start, tz)}–{_hm(c.end, tz)}" if c and c.start and c.end else _hm(i.when, tz)
        tags = [x for x in i.labels if x in ("tentative", "free")]
        lines.append(f"• {span} {safe_title(i.title)}" + (f" ({', '.join(tags)})" if tags else ""))
    lines = _more(lines, len(meetings) + 1) if meetings else lines
    if all_day:
        lines.append("All day: " + ", ".join(safe_title(i.title) for i in all_day[:MAX_LINES]) + ".")
    today = [c for c in b.conflicts if c.start.astimezone(tz).date() == b.date]
    if today:
        lines.append(f"{len(today)} clash{'es' if len(today) != 1 else ''} today; ask about meeting conflicts for details.")
    if partial:
        lines.append("Some calendar results are missing.")
    return "\n".join(lines)


def conflicts(b: DailyBriefing) -> str:
    tz = ZoneInfo(b.timezone)
    if (msg := _cant_read("calendar", b.calendar)) is not None:
        return msg
    titles = {i.id: i for i in b.calendar.items}
    today = [c for c in b.conflicts if c.start.astimezone(tz).date() == b.date]
    partial = b.calendar.status == "partial"
    if not today:
        return ("I found no meeting clashes today, but some calendar results are missing." if partial
                else "No meeting clashes today on your connected calendars.")  # fmt: skip
    lines = [f"Meeting clashes today ({len(today)}):"]
    for c in today[:MAX_LINES]:
        a, z = titles.get(c.first), titles.get(c.second)
        names = " and ".join(f"{safe_title(x.title)} ({_hm(x.calendar.start, tz)}–{_hm(x.calendar.end, tz)})"
                             for x in (a, z) if x is not None and x.calendar)  # fmt: skip
        lines.append(f"• {names} overlap by {c.overlap_minutes} min from {_hm(c.start, tz)}"
                     + (" (tentative)" if c.tentative else ""))  # fmt: skip
    lines = _more(lines, len(today) + 1)
    if partial:
        lines.append("Some calendar results are missing, so there may be more.")
    return "\n".join(lines)


_EMAIL_HEADINGS = [(Kind.EMAIL_URGENT, "Urgent"), (Kind.EMAIL_REPLY, "Needs your reply"),
                   (Kind.EMAIL_ACTION, "Action required"), (Kind.EMAIL_WAITING, "Waiting on others (overdue)")]  # fmt: skip


def email(b: DailyBriefing) -> str:
    if (msg := _cant_read("work email", b.email)) is not None:
        return msg
    lines: list[str] = []
    for kind, heading in _EMAIL_HEADINGS:
        items = [i for i in b.email.items if i.kind is kind and (kind is not Kind.EMAIL_WAITING or (i.email and i.email.waiting_overdue))]
        if not items:
            continue
        lines.append(f"{heading} ({len(items)}):")
        for i in items[:MAX_LINES]:
            e = i.email
            who = f" from {safe_title(e.sender_name)}" if e and e.sender_name else ""
            due = f", due {e.deadline_date:%d %b}" if e and e.deadline_date else (", deadline unclear" if e and e.deadline_ambiguous else "")
            lines.append(f"• “{safe_title(i.title)}”{who}{due}")
        if len(items) > MAX_LINES:
            lines.append(f"…and {len(items) - MAX_LINES} more.")
    partial = b.email.status == "partial"
    if not lines:
        return ("No unread work emails need your attention, but some email results are missing." if partial
                else "No unread work emails need your attention.")  # fmt: skip
    if partial:
        lines.append("Some email results are missing, so there may be more.")
    return "\n".join(lines)


def overdue(b: DailyBriefing) -> str:
    tz = ZoneInfo(b.timezone)
    tasks = [i for i in b.tasks.items if i.kind is Kind.TASK_OVERDUE]
    missed = [i for i in b.reminders.items if i.kind is Kind.REMINDER_MISSED]
    lines: list[str] = []
    if (msg := _cant_read("tasks", b.tasks)) is not None:
        lines.append(msg)
    elif tasks:
        lines.append(f"Overdue tasks ({len(tasks)}):")
        lines += _more([f"• {item_phrase(i, tz).removeprefix('overdue task ')}" for i in tasks[:MAX_LINES]], len(tasks))
    else:
        lines.append("No overdue tasks" + (", but some task results are missing." if b.tasks.status == "partial" else "."))
    if (msg := _cant_read("reminders", b.reminders)) is not None:
        lines.append(msg)
    elif missed:
        lines.append(f"Missed reminders ({len(missed)}):")
        lines += _more([f"• {item_phrase(i, tz).removeprefix('missed reminder ')}" for i in missed[:MAX_LINES]], len(missed))
    else:
        lines.append("No missed reminders" + (", but some reminder results are missing." if b.reminders.status == "partial" else "."))
    return "\n".join(lines)


RENDER = {"priorities": priorities, "calendar": calendar, "conflicts": conflicts, "email": email, "overdue": overdue}


def freshness(b: DailyBriefing, now: datetime) -> str:
    tz = ZoneInfo(b.timezone)
    minutes = max(0, int((now - b.generated_at).total_seconds() // 60))
    ago = "just now" if minutes < 1 else f"{minutes} min ago"
    return f"From your briefing for {b.date:%A %d %B}, built at {_hm(b.generated_at, tz)} ({ago}):"
