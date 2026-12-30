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
    # Phase 4: task and reminder management
    LIST_TASKS = "list_tasks"
    GET_TASK = "get_task"
    UPDATE_TASK = "update_task"
    COMPLETE_TASK = "complete_task"
    CANCEL_TASK = "cancel_task"
    DELETE_TASK = "delete_task"
    LIST_REMINDERS = "list_reminders"
    UPDATE_REMINDER = "update_reminder"
    CANCEL_REMINDER = "cancel_reminder"
    UNDO = "undo"
    # Phase 5: delivered reminders
    SNOOZE_REMINDER = "snooze_reminder"
    DISMISS_REMINDER = "dismiss_reminder"
    # Phase 6: changing external calendar data. Always refused in code (read-only phase).
    MODIFY_CALENDAR_EVENT = "modify_calendar_event"


# Intents that change stored data.
MUTATING_INTENTS = {
    Intent.CREATE_TASK, Intent.CREATE_REMINDER, Intent.UPDATE_TASK, Intent.COMPLETE_TASK, Intent.CANCEL_TASK,
    Intent.DELETE_TASK, Intent.UPDATE_REMINDER, Intent.CANCEL_REMINDER, Intent.UNDO,
    Intent.SNOOZE_REMINDER, Intent.DISMISS_REMINDER,
}  # fmt: skip

_S = r"[^.?!\n]*"  # stay within a sentence
_TASK = r"(?:task|to-?do|item)"
_REM = r"reminders?"

# Ordered by priority: the first matching rule wins.
_RULES: list[tuple[Intent, re.Pattern[str]]] = [
    (Intent.UNDO, re.compile(r"^\s*(?:please\s+)?(?:undo|revert)\b|\bundo\s+(?:that|it|the\s+last|my\s+last)\b|\btake\s+that\s+back\b", re.I)),
    # Reminder management (before creation: "cancel my Rahul reminder" also contains "reminder").
    (Intent.SNOOZE_REMINDER, re.compile(r"\bsnooze\b", re.I)),
    (Intent.DISMISS_REMINDER, re.compile(rf"\b(?:dismiss|acknowledge)\b|\bclear\b{_S}\b{_REM}\b", re.I)),
    (Intent.CANCEL_REMINDER, re.compile(rf"\b(?:cancel|delete|remove|stop|turn\s+off|drop)\b{_S}\b{_REM}\b", re.I)),
    (Intent.UPDATE_REMINDER, re.compile(rf"\b(?:change|move|update|reschedule|push|postpone|shift|edit)\b{_S}\b{_REM}\b", re.I)),
    (Intent.LIST_REMINDERS, re.compile(
        rf"\b(?:show|list|what\s+are|what's|whats|which|any|view|see|upcoming|my)\b{_S}\b{_REM}\b"
        rf"|\bwhat\s+{_REM}\b|\bmissed\b{_S}\b{_REM}\b|\b{_REM}\b{_S}\b(?:missed|miss)\b",
        re.I,
    )),
    (Intent.CREATE_REMINDER, re.compile(rf"\bremind\s+me\b|\b(?:set|create|add|make)\b{_S}\b(?:reminder|alarm)\b", re.I)),
    (Intent.SUMMARIZE_EMAIL, re.compile(rf"\b(?:summari[sz]e|tl;?dr|recap)\b{_S}\b(?:e-?mails?|mail|thread)\b", re.I)),
    (Intent.DRAFT_EMAIL, re.compile(rf"\b(?:draft|write|compose|reply\s+to|respond\s+to)\b{_S}\be-?mail\b", re.I)),
    # Changing/answering existing calendar events (not tasks or reminders, matched above).
    (
        Intent.MODIFY_CALENDAR_EVENT,
        re.compile(
            rf"^(?!.*\b(?:tasks?|to-?dos?|reminders?)\b)(?:.*?)"
            rf"(?:\b(?:cancel|delete|remove|move|reschedule|postpone|push\s+back|shift|edit|update|change|rename|extend|shorten)\b{_S}\b(?:meetings?|events?|calls?|appointments?|invites?|invitations?|1:1|one-on-one|syncs?|stand-?ups?|catch-?ups?|interviews?|demos?)\b"
            rf"|\b(?:accept|decline|reject|rsvp|respond\s+to|reply\s+to)\b{_S}\b(?:meetings?|events?|invites?|invitations?)\b"
            rf"|\b(?:add|invite|remove)\b{_S}\b(?:to|from)\b{_S}\b(?:meetings?|events?|calls?|syncs?|invites?)\b)",
            re.I,
        ),
    ),
    (
        Intent.CREATE_CALENDAR_EVENT,
        re.compile(
            rf"\b(?:schedule|book|set\s+up|arrange|organi[sz]e)\b{_S}\b(?:meeting|call|event|appointment|session|sync|interview|lunch|dinner|catch-?up)\b"
            rf"|\b(?:send|create)\b{_S}\binvite\b|\b(?:calendar\s+)?invitation\b|\badd\b{_S}\bto\s+(?:my\s+)?calendar\b",
            re.I,
        ),
    ),
    # Task management.
    (Intent.CREATE_TASK, re.compile(rf"\b(?:add|create|make|new)\b{_S}\b{_TASK}s?\b(?!\s+(?:urgent|high|low|done|completed))|\badd\b{_S}\bto\s+(?:my\s+)?to-?do\s+list\b|\bnew\s+{_TASK}\b", re.I)),
    (Intent.DELETE_TASK, re.compile(rf"\b(?:delete|remove|get\s+rid\s+of|erase)\b{_S}\b{_TASK}\b", re.I)),
    (Intent.CANCEL_TASK, re.compile(rf"\b(?:cancel|drop|abandon)\b{_S}\b{_TASK}\b", re.I)),
    (
        Intent.COMPLETE_TASK,
        re.compile(
            rf"\bmark\b{_S}\b(?:as\s+)?(?:done|complete|completed|finished)\b"
            rf"|\b(?:complete|tick\s+off|check\s+off|close)\b{_S}\b{_TASK}\b"
            rf"|\bi(?:'ve|\s+have)?\s+(?:just\s+)?(?:finished|completed|done\s+with)\b{_S}\b{_TASK}\b",
            re.I,
        ),
    ),
    (
        Intent.UPDATE_TASK,
        re.compile(
            rf"\b(?:change|move|update|rename|reschedule|push|postpone|set|make|mark)\b{_S}\b(?:{_TASK}|deadline|due|priority|urgent|high\s+priority|low\s+priority|in\s+progress)\b",
            re.I,
        ),
    ),
    (
        Intent.LIST_TASKS,
        re.compile(
            rf"\b(?:show|list|what\s+are|what's|whats|view|see|display|give\s+me)\b{_S}\b{_TASK}s\b|\b{_TASK}\s+list\b"
            rf"|\bwhat\s+(?:do\s+)?i\s+(?:need|have)\s+to\s+(?:do|finish|complete|get\s+done)\b"
            rf"|\bwhat(?:'s|\s+is)\s+(?:due|overdue|pending)\b|\b(?:pending|open|overdue|outstanding)\s+{_TASK}s\b",
            re.I,
        ),
    ),
    (Intent.GET_TASK, re.compile(rf"\b(?:show|view|open|details\s+(?:of|for|on)|tell\s+me\s+about|status\s+of)\b{_S}\b{_TASK}\b", re.I)),
    (
        Intent.QUERY_CALENDAR,
        re.compile(
            rf"\b(?:what(?:'s|\s+is)?|do\s+i\s+have|show|check|any|list|when)\b{_S}\b(?:calendar|agenda|meetings?|schedule|events?)\b"
            r"|\bam\s+i\s+(?:free|busy|available)\b|\bnext\s+(?:meeting|event|call)\b"
            r"|\bfree\s+(?:time|slots?|periods?)\b|\b(?:my\s+)?availability\b",
            re.I,
        ),
    ),
]  # fmt: skip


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
