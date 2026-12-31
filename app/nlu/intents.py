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
    # Phase 7: reading Gmail (read-only), and changing it (always refused in code).
    QUERY_EMAIL = "query_email"
    MODIFY_EMAIL = "modify_email"
    # Phase 9.1: the Gmail draft made in this conversation. Showing it reads; "send" only prepares
    # an approval (chat can never approve or send).
    SHOW_DRAFT = "show_draft"
    SEND_DRAFT = "send_draft"
    REPLY_EMAIL = "reply_email"  # Phase 9.2
    REPLY_ALL_EMAIL = "reply_all_email"
    FORWARD_EMAIL = "forward_email"
    DAILY_BRIEFING = "daily_briefing"  # Phase 10: the unified daily briefing (read-only)


# Intents that change stored data.
MUTATING_INTENTS = {
    Intent.CREATE_TASK, Intent.CREATE_REMINDER, Intent.UPDATE_TASK, Intent.COMPLETE_TASK, Intent.CANCEL_TASK,
    Intent.DELETE_TASK, Intent.UPDATE_REMINDER, Intent.CANCEL_REMINDER, Intent.UNDO,
    Intent.SNOOZE_REMINDER, Intent.DISMISS_REMINDER,
}  # fmt: skip

_S = r"[^.?!\n]*"  # stay within a sentence
_TASK = r"(?:task|to-?do|item)"
_REM = r"reminders?"

_NOT_QUESTION = (r"^(?!\s*(?:do|did|does|should|must|have|has|who|which|what|when|any|is|are|was|were)\b)"
                 r"(?!.*\b(?:needs?\s+(?:a\s+|my\s+)?(?:reply|response|answer)|waiting\s+(?:on|for))\b)")

# Phase 10: the daily briefing. Only clear briefing questions about today, never a request to do
# something, about a task by name, or about another day (those keep their own rules: tasks, Gmail, Calendar).
_NO_ACTION_OR_OTHER_DAY = (
    r"^(?!.*\b(?:add|create|make|new|send|draft|write|reply|respond|forward|schedule|book|remind|cancel|delete|"
    r"remove|move|reschedule|mark|complete|snooze|dismiss|accept|decline|tomorrow|yesterday|tonight|"
    r"update|change|rename|edit|set|postpone|push|shift|finish|close|tasks?|to-?dos?|"
    r"next\s+(?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|last\s+week|"
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)day)\b)"
)
BRIEFING_CUES = (
    r"\b(?:daily|morning|day'?s|today'?s)\s+(?:briefing|brief|summary|overview|rundown|digest)\b"
    r"|^\s*(?:(?:please|can\s+you|could\s+you)\s+)?(?:give\s+me\s+|show\s+me\s+|get\s+me\s+)?(?:my\s+|a\s+|the\s+)?"
    r"briefing(?:\s+for\s+today)?(?:\s+please)?\s*[.?!]?\s*$"
    r"|^\s*(?:please\s+)?brief\s+me(?:\s+(?:on|for)\s+(?:today|my\s+day))?(?:\s+please)?\s*[.?!]?\s*$"
    r"|\bwhat(?:'s|\s+is)\s+important\s+(?:for\s+)?today\b|\bwhat\s+(?:should|do)\s+i\s+(?:focus\s+on|prioriti[sz]e)\b"
    r"|\btop\s+(?:three\s+|3\s+)?priorit(?:y|ies)\b|\bmy\s+priorities\b"
    r"|\b(?:meeting|calendar|schedule|scheduling)\s+(?:conflicts?|clash(?:es)?|overlaps?)\b"
    r"|\b(?:conflicts?|clash(?:es)?|overlap(?:s|ping)?)\b[^.?!\n]*\b(?:meetings?|calendar|schedule)\b"
    r"|\bmeetings?\b[^.?!\n]*\b(?:conflict|clash|overlap)\w*\b|\bdouble[\s-]+booked\b"
    r"|\bdo\s+i\s+have\s+(?:any\s+)?meetings?\s+today\b|\bany\s+meetings?\s+today\b"
    r"|\b(?:which|what)\s+e-?mails?\s+(?:need|require)s?\s+(?:my\s+)?attention\b"
    r"|\be-?mails?\s+(?:that\s+)?(?:need|require)s?\s+(?:my\s+)?attention\b|\bwhat\s+needs\s+my\s+attention\b"
    r"|\bwhat(?:'s|\s+is)\s+overdue\s+today\b|\boverdue\s+today\b"
)

# Ordered by priority: the first matching rule wins.
_RULES: list[tuple[Intent, re.Pattern[str]]] = [
    (Intent.UNDO, re.compile(r"^\s*(?:please\s+)?(?:undo|revert)\b|\bundo\s+(?:that|it|the\s+last|my\s+last)\b|\btake\s+that\s+back\b", re.I)),
    (Intent.DAILY_BRIEFING, re.compile(_NO_ACTION_OR_OTHER_DAY + rf"(?:.*?)(?:{BRIEFING_CUES})", re.I)),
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
    # The whole message must be the request: a pasted email that says "send this email" doesn't match.
    (Intent.SEND_DRAFT, re.compile(
        r"^\s*(?:ok(?:ay)?[,.]?\s+|please\s+|now\s+)?(?:go\s+ahead\s+and\s+)?send\s+(?:this|that|the|my)\s+"
        r"(?:e-?mail|draft|message)(?:\s+(?:now|please|for\s+approval))?\s*[.!]?\s*$", re.I)),
    (Intent.SHOW_DRAFT, re.compile(
        r"^\s*(?:please\s+)?(?:show|view|see|open|display|read)\s+(?:me\s+)?(?:the|that|my|this)\s+(?:e-?mail\s+)?draft\b[^.?!\n]*[.?!]?\s*$",
        re.I)),
    # Phase 9.2: answering or forwarding one email (a draft + an approval; never sent from chat).
    # Not questions about replies ("do I need to reply?", "who is waiting for a response?").
    (Intent.REPLY_ALL_EMAIL, re.compile(
        _NOT_QUESTION + r"(?!.*\breply\s+to\s+all\s+(?:of\s+)?(?:my|the|these|those|unread|e-?mails|messages)\b)(?:.*?)"
        r"\b(?:reply(?:[\s-]+to)?[\s-]+(?:all|every(?:one|body))|respond\s+to\s+(?:all|every(?:one|body))"
        r"|answer\s+(?:all|every(?:one|body))|reply\s+all)\b", re.I)),
    (Intent.FORWARD_EMAIL, re.compile(
        _NOT_QUESTION + r"(?!.*\b(?:settings?|filters?|rules?|auto-?forward(?:ing)?|forwarding)\b)(?:.*?)"
        r"(?:\b(?:forward|fwd)\b|\bsend\s+(?:this|that|the)\s+(?:conversation|thread)\s+to\b"
        r"|\bpass\s+(?:this|that|it)\s+(?:on|along)\s+to\b)", re.I)),
    (Intent.REPLY_EMAIL, re.compile(
        _NOT_QUESTION + r"(?:.*?)(?:\b(?:reply|respond|write\s+back|answer)\b(?!\s+all\b)\s+(?:to|saying|that|and|with|back|telling)\b"
        r"|\b(?:draft|write|prepare|send)\s+(?:a\s+|an\s+|the\s+)?(?:reply|response|answer)\b"
        r"|^\s*(?:please\s+)?tell\s+(?!me\b|us\b)(?:them|him|her|[a-z][\w'-]+)\s+(?:that\b|i\b|i'|we\b|we'|it\b))", re.I)),
    # Changing the mailbox: always refused (read-only). Not when it's about a task/reminder/draft.
    (Intent.MODIFY_EMAIL, re.compile(
        r"^(?!.*\b(?:tasks?|to-?dos?|reminders?|draft|drafting|compose|write)\b)(?:.*?)"
        rf"(?:\b(?:send|forward|archive|delete|trash|bin|unsubscribe|star|unstar|flag|snooze|move|label|block|spam|filter)\b{_S}\b(?:e-?mails?|mails?|messages?|inbox|threads?|newsletters?)\b"
        rf"|\bmark\b{_S}\b(?:e-?mails?|mails?|messages?|threads?|inbox|everything|them|it|all)\b{_S}\b(?:as\s+)?(?:read|unread|important|spam|done)\b"
        rf"|\b(?:e-?mails?|mails?|messages?)\b{_S}\bas\s+(?:read|unread|spam)\b"
        rf"|\b(?:send|reply|respond)\b{_S}\b(?:to\s+)?(?:him|her|them|it|the\s+client|my\s+manager)\b{_S}\b(?:saying|that|now)\b"
        rf"|\b(?:clean\s+up|empty|clear)\b{_S}\b(?:inbox|trash|spam)\b"
        rf"|\b(?:change|update|set\s+up|create|add)\b{_S}\b(?:gmail|e-?mail)\s+(?:settings?|filters?|labels?|signature|forwarding|vacation|auto-?reply)\b)",
        re.I,
    )),
    (Intent.SUMMARIZE_EMAIL, re.compile(rf"\b(?:summari[sz]e|tl;?dr|recap)\b{_S}\b(?:e-?mails?|mail|thread)\b", re.I)),
    (Intent.DRAFT_EMAIL, re.compile(rf"\b(?:draft|write|compose|reply\s+to|respond\s+to)\b{_S}\be-?mail\b", re.I)),
    # Reading Gmail (read-only). Before task rules: "what tasks are mentioned in my emails?".
    (Intent.QUERY_EMAIL, re.compile(
        r"^(?!.*\b(?:add|create|make|remind)\b)(?:.*?)"
        rf"(?:\b(?:check|show|list|read|any|find|search|look\s+for|look\s+up|what|which|who|how\s+many|get|fetch|open|see|view|give\s+me|tell\s+me|do\s+i\s+have|have\s+i\s+got|got|new|unread|latest|recent|important)\b{_S}\b(?:e-?mails?|inbox|mails?|gmail|mailbox)\b"
        rf"|\b(?:e-?mails?|inbox|mails?)\b{_S}\b(?:from|about|regarding|mention(?:ed|ing|s)?|where|that|with)\b"
        r"|\b(?:do|did)\s+i\s+(?:need|have)\s+to\s+(?:reply|respond|answer)\b|\bneed(?:s)?\s+(?:a\s+|my\s+)?(?:reply|response|answer)\b"
        r"|\b(?:anything|anyone|who)\b[^.?!\n]*\b(?:reply|respond)\s+to\b|\bwaiting\s+(?:on|for)\b[^.?!\n]*\b(?:reply|response|replies|answers?|to\s+(?:reply|respond|get\s+back))\b"
        r"|\b(?:inbox|e-?mail|morning)\s+(?:briefing|summary|digest|overview)\b|\bbrief\s+me\b[^.?!\n]*\b(?:inbox|e-?mails?|mail)\b"
        r"|\bsummari[sz]e\b[^.?!\n]*\b(?:discussion|conversation\s+with|conversation\s+about|e-?mail\s+conversation|chain)\b)",
        re.I,
    )),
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
