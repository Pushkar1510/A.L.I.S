"""Apply a user's follow-up answer to a proposal that is awaiting clarification."""

from __future__ import annotations

import re
from datetime import date, datetime, time

from app.nlu.commands import priority_in, snooze_minutes_in, status_change_in, without_duration
from app.nlu.dates import Resolution
from app.nlu.intents import Intent
from app.nlu.proposals import ActionProposal, Issue, finalize
from app.services.matching import best_matches

_CANCEL = re.compile(r"^\s*(?:cancel|never\s*mind|forget\s+it|stop|no\s+thanks?)\b", re.I)
_ORDINALS = {"first": 0, "1st": 0, "former": 0, "second": 1, "2nd": 1, "latter": 1, "third": 2, "3rd": 2}
_CHOICE = re.compile(r"\b(first|1st|former|second|2nd|latter|third|3rd)\b", re.I)
_MERIDIEM = re.compile(r"^\s*(?:in\s+the\s+)?(am|pm|morning|afternoon|evening|night)\b", re.I)


MAX_ANSWER_WORDS = 12


def looks_like_answer(message: str) -> bool:
    """Short replies ("9 AM", "the second one", "Thursday at 10") can answer a clarification.

    Longer messages are new requests or conversation; letting them fill a pending proposal
    would let an incidental time ("my dentist is at 3 PM, any tips?") hijack it.
    """
    return 0 < len(message.split()) <= MAX_ANSWER_WORDS


_YES = re.compile(r"^\s*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|confirm(?:ed)?|do\s+it|go\s+ahead|please\s+do|delete\s+it)\b", re.I)
_NO = re.compile(r"^\s*(?:no|nope|nah|don'?t|do\s+not|keep\s+it)\b", re.I)
_NUMBER = re.compile(r"^\s*(?:#|no\.?\s*|number\s+|option\s+)?(\d{1,2})\s*[.)]?\s*$", re.I)


def is_yes(message: str) -> bool:
    return bool(_YES.match(message))


def is_no(message: str) -> bool:
    return bool(_NO.match(message))


def is_cancel(message: str) -> bool:
    return bool(_CANCEL.match(message))


def _choice(message: str) -> int | None:
    n = _NUMBER.match(message)
    if n:
        return int(n.group(1)) - 1
    m = _CHOICE.search(message)
    return _ORDINALS[m.group(1).lower()] if m else None


def _meridiem(message: str) -> str | None:
    m = _MERIDIEM.match(message)
    if not m:
        return None
    return "am" if m.group(1).lower() in ("am", "morning") else "pm"


def apply_followup(p: ActionProposal, message: str, res: Resolution, now: datetime) -> ActionProposal | None:
    """Return the updated proposal, or None if the message doesn't answer anything."""
    p = p.model_copy(deep=True)
    changed = False
    idx, mer = _choice(message), _meridiem(message)

    # Snooze/dismiss target existing reminders; dates in the answer are not changes.
    no_dates = p.intent in (Intent.SNOOZE_REMINDER, Intent.DISMISS_REMINDER)
    if p.intent == Intent.SNOOZE_REMINDER:
        choosing = p.target_id is None and bool(p.target_options)
        # While a reminder is being chosen, a bare "2" picks option 2; afterwards it means 2 minutes.
        minutes = snooze_minutes_in(message, allow_bare_number=not choosing)
        if minutes is not None:
            p.snooze_minutes, changed = minutes, True
    if no_dates:
        res = Resolution()

    # New explicit values always win (the user may also be correcting themselves).
    if res.date is not None:
        p.due_date, changed = res.date, True
        p.ambiguities = [a for a in p.ambiguities if a.field != "due_date"]
        p.issues = [i for i in p.issues if i.field != "due_date"]
        p.derived_from_date = p.derived_from_time = None
    if res.time is not None:
        p.due_time, changed = res.time, True
        p.ambiguities = [a for a in p.ambiguities if a.field != "due_time"]
        p.issues = [i for i in p.issues if i.field != "due_time"]

    # Picking one of the offered options.
    remaining = []
    for a in p.ambiguities:
        if a.field == "target_id":  # handled below, by record choice
            remaining.append(a)
            continue
        pick: str | None = None
        if a.options and idx is not None and idx < len(a.options):
            pick = a.options[idx]
        elif a.field == "due_time" and a.options and mer:
            pick = next((o for o in a.options if (int(o[:2]) >= 12) == (mer == "pm")), None)
        if pick is None:
            remaining.append(a)
            continue
        changed = True
        if a.field == "due_date":
            p.due_date = date.fromisoformat(pick)
        else:
            p.due_time = time.fromisoformat(pick)
    p.ambiguities = remaining

    # Choosing which record was meant ("the second", "2", or words from its title).
    if p.target_id is None and p.target_options:
        chosen = None
        if idx is not None and 0 <= idx < len(p.target_options):
            chosen = p.target_options[idx]
        else:
            words = without_duration(message) if p.intent == Intent.SNOOZE_REMINDER else message
            named = best_matches(words, p.target_options, lambda o: o.label)
            if len(named) == 1:
                chosen = named[0]
        if chosen is not None:
            p.target_id, p.target_options, changed = chosen.id, [chosen], True  # keep its label
            p.ambiguities = [a for a in p.ambiguities if a.field != "target_id"]

    # Changes supplied as an answer to "what would you like to change?"
    if p.intent in (Intent.UPDATE_TASK, Intent.CREATE_TASK):
        prio = priority_in(message)
        if prio is not None:
            p.priority, changed = prio, True
        st = status_change_in(message)
        if st is not None and p.intent == Intent.UPDATE_TASK:
            p.new_status, changed = st, True

    # New problems in the answer (e.g. an invalid date) replace old ones for that field.
    if res.date_errors or res.time_errors:
        changed = True
        fields = {"due_date"} if res.date_errors else set()
        fields |= {"due_time"} if res.time_errors else set()
        p.issues = [i for i in p.issues if i.field not in fields]
        for m in res.date_errors:
            p.issues.append(Issue(field="due_date", message=m))
        for m in res.time_errors:
            p.issues.append(Issue(field="due_time", message=m))

    # Answering "what should it be about?"
    if not changed and "title" in p.missing_fields and not res.found and message.strip() and not message.rstrip().endswith("?"):
        p.title, changed = message.strip(), True

    return finalize(p, now) if changed else None
