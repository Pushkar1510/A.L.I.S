"""Turn a calendar question into a structured, validated query. Deterministic: no model involved.

The model only says "this is a calendar question". Which account, which days, which kind of
question and which search words come from the user's own text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from app.nlu.commands import _DATEISH
from app.nlu.dates import Resolution
from app.services.matching import STOPWORDS

Kind = Literal["events", "next", "availability", "search"]


@dataclass
class CalendarQuery:
    kind: Kind
    start: date
    end: date  # inclusive
    span: str  # "today", "tomorrow", "this week", "Friday, 1 January"...
    keyword: str | None = None
    account_label: str | None = None  # "work" / "personal" if the user named one


_NEXT = re.compile(r"\bnext\s+(?:meeting|event|call|appointment)\b|\bwhat(?:'s|\s+is)\s+next\b|\bcoming\s+up\s+next\b", re.I)
_FREE = re.compile(r"\b(?:free|available|availability|busy|open\s+slots?|free\s+slots?)\b", re.I)
_LABEL = re.compile(r"\b(work|office|personal|private|home)\b(?:\s+(?:calendar|account|google))?", re.I)
_KEYWORD = re.compile(
    r"\b(?:with|about|for|called|titled|named|regarding|re)\s+(?:the\s+|my\s+|a\s+|an\s+|our\s+)?"
    r"(?P<k>[^?.!,]+?)(?=\s+(?:this|next|today|tonight|tomorrow|on|at|in|from|between|before|after|during|by)\b|[?.!,]|$)",
    re.I,
)
_EXTRA_STOP = {"meeting", "meetings", "event", "events", "calendar", "call", "calls", "any", "work", "personal",
               "office", "schedule", "agenda", "appointments", "appointment", "today", "tomorrow", "week"}  # fmt: skip


def account_label_in(message: str) -> str | None:
    m = _LABEL.search(message)
    if not m:
        return None
    return "work" if m.group(1).lower() in ("work", "office") else "personal"


def keyword_in(message: str) -> str | None:
    for m in _KEYWORD.finditer(message):
        text = _DATEISH.sub(" ", m.group("k"))
        words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'&+-]*", text) if w.lower() not in STOPWORDS | _EXTRA_STOP]
        if words:
            return " ".join(words)[:100]
    return None


def parse_calendar_query(message: str, res: Resolution, today: date) -> CalendarQuery:
    m = message.lower()
    label = account_label_in(message)
    end_of_week = today + timedelta(days=6 - today.weekday())
    if re.search(r"\bnext\s+week\b", m):
        start, end, span = end_of_week + timedelta(days=1), end_of_week + timedelta(days=7), "next week"
    elif re.search(r"\bthis\s+week\b|\brest\s+of\s+(?:the\s+)?week\b", m):
        start, end, span = today, end_of_week, "this week"
    elif res.date is not None:
        start = end = res.date
        span = "today" if res.date == today else "tomorrow" if res.date == today + timedelta(days=1) else None
    else:
        start = end = today
        span = "today"
    if span is None:
        span = f"{start:%A}, {start.day} {start:%B}"

    if _NEXT.search(message):
        return CalendarQuery("next", today, today + timedelta(days=14), "the next two weeks", account_label=label)
    if _FREE.search(message):
        return CalendarQuery("availability", start, end, span, account_label=label)
    kw = keyword_in(message)
    if kw:
        if span == "today" and res.date is None and "today" not in m:
            start, end, span = today, today + timedelta(days=30), "the next 30 days"
        return CalendarQuery("search", start, end, span, keyword=kw, account_label=label)
    return CalendarQuery("events", start, end, span, account_label=label)
