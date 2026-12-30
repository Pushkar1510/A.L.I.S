"""Deterministic replies for action intents.

The model does not write these, so it cannot claim that something was created,
scheduled or sent.
"""

from __future__ import annotations

from datetime import date, time

from app.nlu.intents import Intent
from app.nlu.proposals import ActionProposal

_NOUN = {
    Intent.CREATE_REMINDER: "reminder",
    Intent.CREATE_CALENDAR_EVENT: "event",
    Intent.CREATE_TASK: "task",
}


def fmt_date(d: date, today: date) -> str:
    s = f"{d:%A}, {d.day} {d:%B}"
    return s if d.year == today.year else f"{s} {d.year}"


def fmt_time(t: time) -> str:
    h = t.hour % 12 or 12
    suffix = "AM" if t.hour < 12 else "PM"
    return f"{h} {suffix}" if t.minute == 0 else f"{h}:{t.minute:02d} {suffix}"


def _option(field: str, value: str, today: date) -> str:
    return fmt_date(date.fromisoformat(value), today) if field == "due_date" else fmt_time(time.fromisoformat(value))


def _question_for(p: ActionProposal, field: str) -> str:
    if field == "due_date":
        return "Which date would you like?"
    if p.intent == Intent.CREATE_REMINDER:
        return "What time would you like me to remind you?"
    return "What time should it be?"


def render(p: ActionProposal, today: date) -> str:
    noun = _NOUN.get(p.intent, "item")
    title = f"“{p.title}”" if p.title else f"the {noun}"

    if p.issues:
        issue = p.issues[0]
        return f"{issue.message} {_question_for(p, issue.field)}"

    if p.ambiguities:
        a = p.ambiguities[0]
        if a.options:
            opts = [_option(a.field, o, today) for o in a.options]
            joined = ", ".join(opts[:-1]) + f" or {opts[-1]}" if len(opts) > 1 else opts[0]
            return f"{a.question} {joined}?"
        return a.question

    if "title" in p.missing_fields:
        if p.intent == Intent.CREATE_REMINDER:
            return "What would you like me to remind you about?"
        return f"What should the {noun} be called?"

    when_date = fmt_date(p.due_date, today) if p.due_date else None
    when_time = fmt_time(p.due_time) if p.due_time else None

    if p.intent == Intent.CREATE_REMINDER:
        if "due_date" in p.missing_fields:
            return f"When would you like me to remind you about {title}?"
        if "due_time" in p.missing_fields:
            lead = "I'd suggest" if p.derived_from_date else "Noted:"
            return f"{lead} {when_date}, for {title}. What time would you like me to remind you?"
        return (
            f"Here's the reminder: {title} on {when_date} at {when_time}. "
            "I haven't set it. Reminders aren't connected yet, so nothing has been created."
        )

    if p.intent == Intent.CREATE_CALENDAR_EVENT:
        if "due_date" in p.missing_fields:
            return f"Which day should {title} be?"
        if "due_time" in p.missing_fields:
            return f"What time should {title} start on {when_date}?"
        return (
            f"Here's the event I'd propose: {title} on {when_date} at {when_time}. "
            "I can't add it to your calendar yet, so nothing has been scheduled."
        )

    # Task
    due = f", due {when_date}" + (f" at {when_time}" if when_time else "") if when_date else ""
    return f"Here's the task I'd propose: {title}{due}. I haven't saved it. Task storage isn't connected yet."
