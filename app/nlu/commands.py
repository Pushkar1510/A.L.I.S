"""Deterministic extraction of task/reminder command details from the user's own words.

Priority, status, new title, list ranges and the target reference are read from the message
with plain rules. The model may suggest a target reference, but it is only accepted if its
words actually appear in the message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from app.db.models import TaskPriority, TaskStatus
from app.services.matching import STOPWORDS, tokens

_PRIORITY = [
    (TaskPriority.URGENT, re.compile(r"\b(?:urgent|asap|critical|top\s+priority)\b", re.I)),
    (TaskPriority.HIGH, re.compile(r"\bhigh(?:\s+priority)?\b|\bimportant\b", re.I)),
    (TaskPriority.LOW, re.compile(r"\blow(?:\s+priority)?\b|\bnot\s+urgent\b", re.I)),
    (TaskPriority.NORMAL, re.compile(r"\b(?:normal|medium|regular)(?:\s+priority)?\b", re.I)),
]
_IN_PROGRESS = re.compile(r"\b(?:in\s+progress|started|start(?:ing)?\s+(?:on|working)|working\s+on)\b", re.I)
_REOPEN = re.compile(r"\b(?:reopen|re-open|mark\b[^.?!]*\b(?:pending|not\s+done|open))\b", re.I)
_RENAME = re.compile(r"\brename\b(?P<old>.*?)\bto\s+[\"“']?(?P<new>[^\"”'.?!]+)", re.I)
_DESCRIPTION = re.compile(r"\b(?:description|notes?|details?)\s*[:\-]\s*(?P<d>.+)$", re.I)


def priority_in(message: str) -> TaskPriority | None:
    # "not urgent" must win over "urgent"
    if re.search(r"\bnot\s+urgent\b", message, re.I):
        return TaskPriority.LOW
    for prio, rx in _PRIORITY:
        if rx.search(message):
            return prio
    return None


def status_change_in(message: str) -> TaskStatus | None:
    if _REOPEN.search(message):
        return TaskStatus.PENDING
    if _IN_PROGRESS.search(message):
        return TaskStatus.IN_PROGRESS
    return None


def rename_in(message: str) -> tuple[str, str] | None:
    m = _RENAME.search(message)
    if not m:
        return None
    new = " ".join(m.group("new").split()).strip()
    return (m.group("old").strip(), new) if new else None


def description_in(message: str) -> str | None:
    m = _DESCRIPTION.search(message)
    return m.group("d").strip() if m else None


# ------------------------------------------------------------------ list filters


@dataclass
class ListFilter:
    statuses: list[TaskStatus] | None = None
    priorities: list[TaskPriority] | None = None
    due_from: date | None = None
    due_to: date | None = None
    include_undated: bool = True
    include_overdue: bool = True
    label: str | None = None  # e.g. "this week"


def list_filter(message: str, today: date) -> ListFilter:
    f = ListFilter()
    m = message.lower()
    if re.search(r"\b(?:completed|done|finished)\b", m):
        f.statuses = [TaskStatus.COMPLETED]
    elif re.search(r"\bcancel+ed\b", m):
        f.statuses = [TaskStatus.CANCELLED]
    elif re.search(r"\bin\s+progress\b", m):
        f.statuses = [TaskStatus.IN_PROGRESS]
    elif re.search(r"\ball\s+(?:my\s+)?tasks\b", m):
        f.statuses = None
    else:  # "pending", "open", "what do I need to do": everything still to do
        f.statuses = [TaskStatus.PENDING, TaskStatus.IN_PROGRESS]
    prio = priority_in(message)
    if prio and re.search(r"\b(?:urgent|high|low|normal|priority|important)\b", m):
        f.priorities = [TaskPriority.URGENT, TaskPriority.HIGH] if prio == TaskPriority.HIGH else [prio]

    end_of_week = today + timedelta(days=6 - today.weekday())
    if re.search(r"\boverdue\b", m):
        f.due_to, f.include_undated, f.label = today - timedelta(days=1), False, "overdue"
    elif re.search(r"\btoday\b", m):
        f.due_to, f.include_undated, f.label = today, False, "today"
    elif re.search(r"\btomorrow\b", m):
        f.due_from = f.due_to = today + timedelta(days=1)
        f.include_undated, f.include_overdue, f.label = False, False, "tomorrow"
    elif re.search(r"\bthis\s+week\b|\bby\s+(?:the\s+)?end\s+of\s+(?:the\s+)?week\b", m):
        f.due_to, f.include_undated, f.label = end_of_week, False, "this week"
    elif re.search(r"\bnext\s+week\b", m):
        f.due_from, f.due_to = end_of_week + timedelta(days=1), end_of_week + timedelta(days=7)
        f.include_undated, f.include_overdue, f.label = False, False, "next week"
    elif re.search(r"\bthis\s+month\b", m):
        nxt = (today.replace(day=28) + timedelta(days=4)).replace(day=1)
        f.due_to, f.include_undated, f.label = nxt - timedelta(days=1), False, "this month"
    if f.due_to and not f.due_from and not f.include_overdue:
        f.due_from = today
    return f


# ------------------------------------------------------------------ target reference

_DATEISH = re.compile(
    r"\b(?:today|tonight|tomorrow|tmrw|yesterday|next|this|coming|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|am|pm|noon|midnight|morning|evening|afternoon|week|"
    r"month|day|days|hours?|minutes?|before|after|\d+(?::\d+)?(?:st|nd|rd|th)?)\b",
    re.I,
)


def target_reference(message: str, model_target: str | None = None) -> str:
    """Words that identify which existing item the user means.

    A model-suggested reference is kept only for the words that occur in the message, so
    the model cannot point an operation at an item the user never mentioned.
    """
    msg_tokens = tokens(message)
    if model_target:
        grounded = [w for w in re.findall(r"[A-Za-z0-9]+", model_target) if tokens(w) & msg_tokens]
        if grounded:
            return " ".join(grounded)
    text = message
    rn = rename_in(message)
    if rn:
        text = rn[0]  # "rename X to Y": the target is X
    text = re.split(r"\b(?:to|as|for|until|by)\b\s+(?=\S)", text, maxsplit=1, flags=re.I)[0] if re.search(
        r"\b(?:change|move|reschedule|push|postpone|rename|mark|make|set|shift)\b", text, re.I
    ) else text
    text = _DATEISH.sub(" ", text)
    words = [w for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOPWORDS]
    return " ".join(words)


_TITLE_PREFIX = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:(?:add|create|make)\s+(?:a\s+|an\s+)?(?:new\s+)?(?:task|to-?do)(?:\s+(?:to|for|called|named))?\s*:?\s*"
    r"|new\s+(?:task|to-?do)\s*:?\s*"
    r"|remind\s+me\s+(?:to\s+|about\s+)?)",
    re.I,
)
_TITLE_CUT = re.compile(
    r"\s+(?:by|on|at|due|before|after|until|tomorrow|today|tonight|next|this|in\s+\d|in\s+(?:a|an|one|two|three)\b"
    r"|(?:a|an|one|two|three|four|five|\d+)\s+(?:minute|hour|day|week)s?\b)\b.*$",
    re.I,
)


_QUOTED_TITLE = re.compile(r"[\"“']([^\"”']{2,120})[\"”']")
_REMIND_WHAT = re.compile(r"\bremind\s+me\b.*?\b(?:to|about|that)\s+(?P<t>.+)$", re.I)


def fallback_title(message: str) -> str | None:
    """A title from the user's own words, used only when the model gives none."""
    q = _QUOTED_TITLE.search(message)
    if q:
        text = q.group(1)
    else:
        r = _REMIND_WHAT.search(message)
        text = r.group("t") if r else _TITLE_PREFIX.sub("", message.strip())
        text = re.sub(r"\bto\s+my\s+to-?do\s+list\b", "", text, flags=re.I)
        text = _TITLE_CUT.sub("", " " + text)
    text = text.strip(" .,!?:;\"'“”")
    text = re.sub(r"^(?:to|about)\s+", "", text, flags=re.I)
    if not text or not tokens(text) or _REMIND_ONLY.match(text):
        return None
    return (text[0].upper() + text[1:])[:120]


_REMIND_ONLY = re.compile(r"^remind\s+me\b", re.I)


# ------------------------------------------------------------------ snooze durations

_NUMWORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty-five": 45, "forty five": 45, "sixty": 60, "ninety": 90,
}  # fmt: skip
_NUM = r"\d{1,4}|" + "|".join(sorted((re.escape(k) for k in _NUMWORDS), key=len, reverse=True))
_DURATION = re.compile(
    rf"\b(?:(?P<half>half\s+an?\s+hour)|(?P<n>{_NUM})\s*(?P<unit>minutes?|mins?|m|hours?|hrs?|h)\b"
    rf"(?:\s+and\s+(?:a\s+)?(?P<andhalf>half))?)",
    re.I,
)
_BARE_MINUTES = re.compile(r"^\s*(?:for\s+)?(\d{1,4})\s*[.!]?\s*$")


def snooze_minutes_in(message: str, allow_bare_number: bool = False) -> int | None:
    """Snooze length in minutes from the user's own words, or None. Never guessed.

    "for 15 minutes", "5 min", "an hour", "half an hour", "1 hour and a half", "2h".
    A bare number ("15") counts only when it answers "for how long?".
    """
    m = _DURATION.search(message)
    if m:
        if m.group("half"):
            return 30
        raw = m.group("n").lower()
        n = int(raw) if raw.isdigit() else _NUMWORDS[" ".join(raw.split())]
        unit = m.group("unit").lower()
        minutes = n * 60 if unit.startswith("h") else n
        if m.group("andhalf") and unit.startswith("h"):
            minutes += 30
        return minutes if minutes >= 1 else None
    if allow_bare_number:
        b = _BARE_MINUTES.match(message)
        if b and int(b.group(1)) >= 1:
            return int(b.group(1))
    return None


def without_duration(message: str) -> str:
    """The message with the snooze duration removed (so "15 minutes" is not part of the target)."""
    return _DURATION.sub(" ", message)
