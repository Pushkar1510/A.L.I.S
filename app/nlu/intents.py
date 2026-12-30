"""Intent categories and deterministic intent rules.

Rules are checked before the model's opinion. When a rule matches, it wins: a 4B model
confusing "remind me" with a calendar invite is exactly the failure we are guarding against.
"""

import re
from enum import StrEnum


class Intent(StrEnum):
    GENERAL = "general_conversation"
    CREATE_TASK = "create_task"
    CREATE_REMINDER = "create_reminder"
    CREATE_CALENDAR_EVENT = "create_calendar_event"
    DRAFT_EMAIL = "draft_email"
    SUMMARIZE_EMAIL = "summarize_email"
    QUERY_CALENDAR = "query_calendar"


_S = r"[^.?!\n]*"  # stay within a sentence

# Ordered by priority: the first matching rule wins.
_RULES: list[tuple[Intent, re.Pattern[str]]] = [
    (Intent.CREATE_REMINDER, re.compile(rf"\bremind\s+me\b|\b(?:set|create|add|make)\b{_S}\b(?:reminder|alarm)\b", re.I)),
    (Intent.SUMMARIZE_EMAIL, re.compile(rf"\b(?:summari[sz]e|tl;?dr|recap)\b{_S}\b(?:e-?mails?|mail|thread)\b", re.I)),
    (Intent.DRAFT_EMAIL, re.compile(rf"\b(?:draft|write|compose|reply\s+to|respond\s+to)\b{_S}\be-?mail\b", re.I)),
    (
        Intent.CREATE_CALENDAR_EVENT,
        re.compile(
            rf"\b(?:schedule|book|set\s+up|arrange|organi[sz]e)\b{_S}\b(?:meeting|call|event|appointment|session|sync|interview|lunch|dinner|catch-?up)\b"
            rf"|\b(?:send|create)\b{_S}\binvite\b|\b(?:calendar\s+)?invitation\b|\badd\b{_S}\bto\s+(?:my\s+)?calendar\b",
            re.I,
        ),
    ),
    (Intent.CREATE_TASK, re.compile(rf"\b(?:add|create|make|new)\b{_S}\b(?:task|to-?do)\b|\bto-?do\s+list\b", re.I)),
    (
        Intent.QUERY_CALENDAR,
        re.compile(
            rf"\b(?:what(?:'s|\s+is)?|do\s+i\s+have|show|check|any)\b{_S}\b(?:calendar|agenda|meetings?|schedule)\b"
            r"|\bam\s+i\s+(?:free|busy|available)\b",
            re.I,
        ),
    ),
]


def rule_intent(message: str) -> Intent | None:
    for intent, pattern in _RULES:
        if pattern.search(message):
            return intent
    return None


def decide_intent(rule: Intent | None, model: Intent | None) -> Intent:
    """Rule beats model; model beats default."""
    if rule is not None:
        return rule
    return model or Intent.GENERAL
