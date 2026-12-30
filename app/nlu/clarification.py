"""Apply a user's follow-up answer to a proposal that is awaiting clarification."""

from __future__ import annotations

import re
from datetime import date, datetime, time

from app.nlu.dates import Resolution
from app.nlu.proposals import ActionProposal, Issue, finalize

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


def is_cancel(message: str) -> bool:
    return bool(_CANCEL.match(message))


def _choice(message: str) -> int | None:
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
