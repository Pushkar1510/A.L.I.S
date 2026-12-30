"""Find the task/reminder a user refers to by words ("the report task").

Deterministic: token overlap between the reference and each title. Returns ALL best
matches; callers must ask the user when there is more than one.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")

STOPWORDS = {
    "a", "an", "the", "my", "me", "i", "to", "for", "of", "on", "in", "at", "by", "and", "or", "it", "is",
    "this", "that", "please", "task", "tasks", "todo", "to-do", "reminder", "reminders", "item", "one",
    "mark", "as", "set", "make", "change", "update", "move", "rename", "complete", "completed", "done",
    "finish", "finished", "delete", "remove", "cancel", "cancelled", "show", "view", "open", "details",
    "deadline", "due", "date", "priority", "urgent", "high", "low", "normal", "with", "about", "from",
    "reschedule", "postpone", "push", "get", "rid", "what", "whats", "status", "progress", "started",
    "start", "working", "be", "should", "can", "you", "now", "again", "back", "instead", "new",
    "have", "ve", "just", "need", "already", "list", "pending", "upcoming", "all", "remind", "it",
    "snooze", "snoozed", "dismiss", "dismissed", "acknowledge", "missed",
}  # fmt: skip
_WORD = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def tokens(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS}


def best_matches(reference: str, items: Sequence[T], title_of) -> list[T]:
    """Items whose titles share the most tokens with `reference` (ties all returned)."""
    ref = tokens(reference)
    if not ref:
        return []
    scored = [(len(ref & tokens(title_of(it))), it) for it in items]
    top = max((s for s, _ in scored), default=0)
    if top == 0:
        return []
    best = [it for s, it in scored if s == top]
    # Prefer items that contain every reference token, if that narrows it down.
    full = [it for it in best if ref <= tokens(title_of(it))]
    return full or best


def is_full_match(reference: str, title: str) -> bool:
    """Every word the user used appears in the title (only then may we act without asking)."""
    ref = tokens(reference)
    return bool(ref) and ref <= tokens(title)
