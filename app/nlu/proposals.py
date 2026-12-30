"""Structured action proposals and their validation.

Python, not the model, decides which fields are missing and whether the proposal is
complete. Only the application services execute a complete proposal (local tasks and
reminders); email and calendar proposals are never executed.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo
from typing import Literal

from pydantic import BaseModel, Field, field_serializer, field_validator

from app.db.models import TaskPriority, TaskStatus
from app.nlu.dates import Resolution
from app.nlu.intents import Intent

Status = Literal["proposed", "awaiting_clarification", "unsupported", "executed", "cancelled", "failed"]

REQUIRED_FIELDS: dict[Intent, list[str]] = {
    Intent.CREATE_REMINDER: ["title", "due_date", "due_time"],
    Intent.CREATE_CALENDAR_EVENT: ["title", "due_date", "due_time"],
    Intent.CREATE_TASK: ["title"],
    Intent.GET_TASK: ["target_id"],
    Intent.COMPLETE_TASK: ["target_id"],
    Intent.CANCEL_TASK: ["target_id"],
    Intent.DELETE_TASK: ["target_id"],
    Intent.UPDATE_TASK: ["target_id", "changes"],
    Intent.CANCEL_REMINDER: ["target_id"],
    Intent.UPDATE_REMINDER: ["target_id", "changes"],
    Intent.SNOOZE_REMINDER: ["target_id", "snooze_minutes"],
    Intent.DISMISS_REMINDER: ["target_id"],
}

# Intents that refer to an existing record rather than creating one.
TARGETED_INTENTS = {
    Intent.GET_TASK, Intent.COMPLETE_TASK, Intent.CANCEL_TASK, Intent.DELETE_TASK, Intent.UPDATE_TASK,
    Intent.CANCEL_REMINDER, Intent.UPDATE_REMINDER, Intent.SNOOZE_REMINDER, Intent.DISMISS_REMINDER,
}  # fmt: skip


class TargetOption(BaseModel):
    id: int
    label: str


class Ambiguity(BaseModel):
    field: Literal["due_date", "due_time", "target_id"]
    question: str
    options: list[str] = Field(default_factory=list)  # ISO dates, HH:MM, or record ids


class Issue(BaseModel):
    field: Literal["due_date", "due_time", "title", "target_id"]
    message: str
    code: Literal["invalid", "past", "dst_gap"] = "invalid"


class ActionProposal(BaseModel):
    intent: Intent
    title: str | None = None
    due_date: date | None = None
    due_time: time | None = None
    timezone: str
    status: Status = "awaiting_clarification"
    missing_fields: list[str] = Field(default_factory=list)
    ambiguities: list[Ambiguity] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
    derived_from_date: date | None = None  # e.g. the deadline a reminder was computed from
    derived_from_time: time | None = None
    notes: list[str] = Field(default_factory=list)
    requires_confirmation: bool = True  # email/calendar: always; local tasks/reminders: see awaiting_confirmation
    # Phase 4: task/reminder management
    priority: TaskPriority | None = None
    description: str | None = Field(default=None, max_length=4000)
    new_title: str | None = Field(default=None, max_length=200)
    new_status: TaskStatus | None = None
    task_id: int | None = None  # reminder linked to this task
    target_kind: Literal["task", "reminder"] | None = None
    target_ref: str | None = Field(default=None, max_length=200)  # the user's words for the target
    target_id: int | None = None
    target_options: list[TargetOption] = Field(default_factory=list)
    awaiting_confirmation: bool = False  # e.g. delete: waits for an explicit "yes"
    # Phase 8: the approval request prepared for this confirmation (set by application code only).
    approval_id: str | None = Field(default=None, pattern=r"^[0-9a-f-]{36}$")
    snooze_minutes: int | None = Field(default=None, ge=1, le=7 * 24 * 60)  # only ever from the user's words

    def has_changes(self) -> bool:
        return any(
            v is not None for v in (self.due_date, self.due_time, self.priority, self.new_title, self.new_status)
        )

    @field_validator("title")
    @classmethod
    def clean_title(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = " ".join(v.split())[:120]
        return v or None

    @field_serializer("due_time", "derived_from_time")
    def _hhmm(self, v: time | None) -> str | None:
        return v.strftime("%H:%M") if v else None


def build_proposal(intent: Intent, title: str | None, res: Resolution, timezone: str, now: datetime) -> ActionProposal:
    ambiguities: list[Ambiguity] = []
    if res.date is None and res.date_question:
        ambiguities.append(
            Ambiguity(field="due_date", question=res.date_question, options=[d.isoformat() for d in res.date_options])
        )
    if res.time is None and res.time_options:
        ambiguities.append(
            Ambiguity(
                field="due_time",
                question=res.time_question or "Which time did you mean:",
                options=[t.strftime("%H:%M") for t in res.time_options],
            )
        )
    elif res.time is None and res.vague_time:
        part = "tonight" if res.vague_time == "tonight" else f"in the {res.vague_time}"
        ambiguities.append(Ambiguity(field="due_time", question=f"What time {part} works?"))

    issues = [Issue(field="due_date", message=m) for m in res.date_errors]
    issues += [Issue(field="due_time", message=m) for m in res.time_errors]

    proposal = ActionProposal(
        intent=intent,
        title=title,
        due_date=res.date,
        due_time=res.time,
        timezone=timezone,
        ambiguities=ambiguities,
        issues=issues,
        derived_from_date=res.anchor_date if res.from_offset else None,
        derived_from_time=res.anchor_time if res.from_offset else None,
    )
    return finalize(proposal, now)


def finalize(p: ActionProposal, now: datetime) -> ActionProposal:
    """Recompute missing fields, past-date checks and status from the proposal's own fields."""
    if p.intent not in REQUIRED_FIELDS:
        return p
    today = now.date()
    p.issues = [i for i in p.issues if i.code not in ("past", "dst_gap")]
    p.notes = [n for n in p.notes if not n.startswith("DST:")]
    _check_dst(p)
    if p.due_date is not None and p.due_date < today:
        p.issues.append(Issue(field="due_date", code="past", message=f"{p.due_date:%A, %-d %B} has already passed."))
    elif p.due_date == today and p.due_time is not None and p.due_time <= now.time().replace(tzinfo=None):
        p.issues.append(Issue(field="due_time", code="past", message="That time has already passed today."))

    pending = {a.field for a in p.ambiguities} | {i.field for i in p.issues}
    p.missing_fields = [
        f
        for f in REQUIRED_FIELDS[p.intent]
        if f not in pending and ((not p.has_changes()) if f == "changes" else getattr(p, f) is None)
    ]
    waiting = p.missing_fields or p.ambiguities or p.issues or p.awaiting_confirmation
    p.status = "awaiting_clarification" if waiting else "proposed"
    return p


def _check_dst(p: ActionProposal) -> None:
    """Local wall-clock times can be skipped or repeated at DST transitions.

    - Skipped (e.g. 02:30 when clocks jump 02:00 -> 03:00): rejected, user is asked again.
    - Repeated (e.g. 01:30 when clocks fall back): the first occurrence (fold=0) is used and noted.
    """
    if p.due_date is None or p.due_time is None:
        return
    zone = ZoneInfo(p.timezone)
    naive = datetime.combine(p.due_date, p.due_time)
    first, second = naive.replace(tzinfo=zone, fold=0), naive.replace(tzinfo=zone, fold=1)
    roundtrip = first.astimezone(UTC).astimezone(zone).replace(tzinfo=None)
    if roundtrip != naive:
        p.issues.append(
            Issue(
                field="due_time",
                code="dst_gap",
                message=f"{p.due_time:%H:%M} doesn't exist on {p.due_date:%-d %B} in {p.timezone}: the clocks skip it for daylight saving.",
            )
        )
    elif first.utcoffset() != second.utcoffset():
        p.notes.append(
            f"DST: {p.due_time:%H:%M} occurs twice on {p.due_date:%-d %B} in {p.timezone}; using the first occurrence ({first.tzname()})."
        )
