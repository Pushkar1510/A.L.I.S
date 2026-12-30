"""Deterministic replies for action intents.

The model does not write these, so it cannot claim that something was created,
scheduled or sent.
"""

from __future__ import annotations

from datetime import date, time

from app.nlu.intents import Intent
from app.nlu.proposals import ActionProposal

_ACTION_WORDS = {
    Intent.CREATE_TASK: "adding the task",
    Intent.CREATE_REMINDER: "saving the reminder",
    Intent.UPDATE_TASK: "updating",
    Intent.COMPLETE_TASK: "completing",
    Intent.CANCEL_TASK: "cancelling",
    Intent.DELETE_TASK: "deleting",
    Intent.UPDATE_REMINDER: "updating the reminder",
    Intent.CANCEL_REMINDER: "cancelling the reminder",
    Intent.SNOOZE_REMINDER: "snoozing the reminder",
    Intent.DISMISS_REMINDER: "dismissing the reminder",
}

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
        if a.field == "target_id":
            listed = "; ".join(f"{i}. {o.label}" for i, o in enumerate(p.target_options, 1))
            return f"{a.question} {listed}? (Reply with the number.)"
        if a.options:
            opts = [_option(a.field, o, today) for o in a.options]
            joined = ", ".join(opts[:-1]) + f" or {opts[-1]}" if len(opts) > 1 else opts[0]
            return f"{a.question} {joined}?"
        return a.question

    if p.awaiting_confirmation:
        what = p.target_options[0].label if p.target_options else title
        if p.intent == Intent.DELETE_TASK:
            return f"Delete the task {what}? Reply yes or no."
        return f"That message is long, so I'll check first: should I go ahead with {_ACTION_WORDS.get(p.intent, 'this')} {what}? Reply yes or no."

    if "snooze_minutes" in p.missing_fields:
        what = p.target_options[0].label if p.target_id is not None and p.target_options else "it"
        return f"For how long should I snooze {what}? 5, 15 or 30 minutes, or another duration."

    if "changes" in p.missing_fields:
        return f"What would you like to change about {p.target_ref and f'“{p.target_ref}”' or 'it'}? (Due date, time, priority or name.)"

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


# ------------------------------------------------------------------ results of executed operations
# These describe what the database actually committed. They never say a reminder was
# delivered or shown: only the scheduler records that, after the notifier confirms it.

NOT_DELIVERED = (
    "I'll keep it on file, but I can't send notifications right now (the scheduler or desktop "
    "notifications are unavailable), so check your reminders list."
)
WILL_NOTIFY = "You'll get a desktop notification at that time, as long as ALIS is running."
UNDO_HINT = "Say “undo” to reverse that."


def task_line(t, today: date) -> str:
    due = ""
    if t.due_date:
        due = f", due {fmt_date(t.due_date, today)}" + (f" at {fmt_time(t.due_time)}" if t.due_time else "")
        if t.due_date < today and t.status in ("pending", "in_progress"):
            due += " (overdue)"
    prio = f" [{t.priority}]" if t.priority != "normal" else ""
    status = f" ({t.status.replace('_', ' ')})" if t.status not in ("pending",) else ""
    return f"“{t.title}”{prio}{due}{status}"


_STATUS_NOTE = {
    "delivering": " (being shown now)",
    "delivered": " (notification shown)",
    "dismissed": " (dismissed)",
    "cancelled": " (cancelled)",
    "missed": " (missed: ALIS wasn't running in time)",
    "failed": " (notification failed)",
}


def reminder_line(r, today: date) -> str:
    local = r.scheduled_local
    note = _STATUS_NOTE.get(str(r.status), "")
    if str(r.status) == "pending" and getattr(r, "attempts", 0):
        note = " (notification failed; retrying)"
    return f"“{r.title}” on {fmt_date(local.date(), today)} at {fmt_time(local.time())}{note}"


def task_list(tasks, today: date, label: str | None) -> str:
    scope = f" for {label}" if label else ""
    if not tasks:
        return f"You have no matching tasks{scope}."
    lines = "\n".join(f"{i}. {task_line(t, today)}" for i, t in enumerate(tasks, 1))
    return f"Here are your tasks{scope}:\n{lines}"


def reminder_list(reminders, today: date, label: str | None = None, notifications: bool = False) -> str:
    if label == "missed":
        if not reminders:
            return "You haven't missed any reminders."
        lines = "\n".join(f"{i}. {reminder_line(r, today)}" for i, r in enumerate(reminders, 1))
        return f"Reminders that weren't shown to you:\n{lines}\n(Say “dismiss …” or “snooze … for 15 minutes”.)"
    scope = f" for {label}" if label else ""
    if not reminders:
        return f"You have no reminders{scope}." if label else "You have no upcoming reminders."
    lines = "\n".join(f"{i}. {reminder_line(r, today)}" for i, r in enumerate(reminders, 1))
    head = f"Your reminders{scope}:" if label else "Your upcoming reminders:"
    tail = "" if notifications else "\n(Stored only: desktop notifications aren't available right now.)"
    return f"{head}\n{lines}{tail}"
