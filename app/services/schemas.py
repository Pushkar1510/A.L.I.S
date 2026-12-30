"""Validated inputs and outputs for task/reminder operations.

Every operation (REST or natural language) goes through these models before touching the
database. Model output never reaches the database without passing through them.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.db.models import ReminderStatus, TaskPriority, TaskStatus

_REQUEST_ID = r"^[A-Za-z0-9_.:-]{1,64}$"


def _valid_tz(v: str | None) -> str | None:
    if v is None:
        return v
    try:
        ZoneInfo(v)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown timezone: {v}") from exc
    return v


def _clean(v: str | None) -> str | None:
    if v is None:
        return None
    v = " ".join(v.split())
    return v or None


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------ tasks


class TaskCreate(_Strict):
    title: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING
    due_date: date | None = None
    due_time: time | None = None
    timezone: str | None = None  # defaults to the app timezone
    request_id: str | None = Field(default=None, pattern=_REQUEST_ID)

    _tz = field_validator("timezone")(_valid_tz)

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        v = _clean(v)
        if not v:
            raise ValueError("Title must not be empty.")
        return v

    @model_validator(mode="after")
    def _time_needs_date(self):
        if self.due_time is not None and self.due_date is None:
            raise ValueError("due_time requires due_date.")
        if self.status == TaskStatus.COMPLETED:
            raise ValueError("Create the task, then mark it completed.")
        return self


class TaskUpdate(_Strict):
    """Only fields that are explicitly provided are changed (null clears an optional field)."""

    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    priority: TaskPriority | None = None
    status: TaskStatus | None = None
    due_date: date | None = None
    due_time: time | None = None
    timezone: str | None = None

    _tz = field_validator("timezone")(_valid_tz)

    @model_validator(mode="after")
    def _checks(self):
        if not self.model_fields_set:
            raise ValueError("No changes given.")
        for f in ("title", "priority", "status", "timezone"):
            if f in self.model_fields_set and getattr(self, f) is None:
                raise ValueError(f"{f} cannot be null.")
        if self.title is not None:
            self.title = _clean(self.title)
        return self


class TaskFilter(BaseModel):
    status: list[TaskStatus] | None = None
    priority: list[TaskPriority] | None = None
    due_from: date | None = None
    due_to: date | None = None
    include_undated: bool = True
    q: str | None = Field(default=None, max_length=200)
    limit: int = Field(default=100, ge=1, le=500)


class TaskOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: str | None
    status: TaskStatus
    priority: TaskPriority
    due_date: date | None
    due_time: time | None
    due_at: datetime | None
    timezone: str
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None


# ------------------------------------------------------------------ reminders


class ReminderCreate(_Strict):
    title: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    # Either an aware datetime, or a naive local datetime interpreted in `timezone`.
    scheduled_at: datetime
    timezone: str | None = None
    task_id: int | None = Field(default=None, ge=1)
    request_id: str | None = Field(default=None, pattern=_REQUEST_ID)

    _tz = field_validator("timezone")(_valid_tz)

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        v = _clean(v)
        if not v:
            raise ValueError("Title must not be empty.")
        return v


class ReminderUpdate(_Strict):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    scheduled_at: datetime | None = None
    timezone: str | None = None
    task_id: int | None = Field(default=None, ge=1)
    status: ReminderStatus | None = None

    _tz = field_validator("timezone")(_valid_tz)

    @model_validator(mode="after")
    def _checks(self):
        if not self.model_fields_set:
            raise ValueError("No changes given.")
        for f in ("title", "scheduled_at", "timezone", "status"):
            if f in self.model_fields_set and getattr(self, f) is None:
                raise ValueError(f"{f} cannot be null.")
        if self.status is not None and self.status not in (ReminderStatus.PENDING, ReminderStatus.CANCELLED):
            # Only the scheduler records delivery; nothing else may claim a reminder was delivered.
            raise ValueError(
                "Delivery state is managed by the scheduler; status can only be set to pending or cancelled "
                "(use /snooze or /dismiss)."
            )
        return self

    @field_validator("status", mode="before")
    @classmethod
    def _known_status(cls, v):
        if isinstance(v, str) and v not in {s.value for s in ReminderStatus}:
            raise ValueError(
                "Delivery state is managed by the scheduler; status can only be set to pending or cancelled."
            )
        return v


class ReminderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    task_id: int | None
    title: str
    description: str | None
    scheduled_at: datetime
    scheduled_local: datetime | None = None
    timezone: str
    status: ReminderStatus
    original_scheduled_at: datetime | None = None
    next_attempt_at: datetime | None = None
    attempts: int = 0
    last_error: str | None = None
    delivered_at: datetime | None = None
    dismissed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="after")
    def _local(self):
        if self.scheduled_local is None:
            self.scheduled_local = self.scheduled_at.astimezone(ZoneInfo(self.timezone))
        return self


class SnoozeRequest(_Strict):
    minutes: int = Field(ge=1, le=7 * 24 * 60, description="5, 15, 30 or any custom number of minutes")


class ReminderDeliveryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    reminder_id: int
    attempt: int
    outcome: str  # delivered | failed | interrupted | missed
    error: str | None
    notification_id: str | None
    due_at: datetime
    started_at: datetime
    finished_at: datetime | None


# ------------------------------------------------------------------ misc


class OperationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    entity_type: str
    entity_id: int
    action: str
    conversation_id: str | None
    created_at: datetime
    undone_at: datetime | None


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    intent: str | None
    created_at: datetime


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str | None
    status: str
    created_at: datetime
    updated_at: datetime


def to_utc(value: datetime, tz: str) -> datetime:
    """Aware -> UTC. Naive -> interpreted as wall-clock time in `tz` (rejects DST gaps)."""
    if value.tzinfo is not None:
        return value.astimezone(UTC)
    zone = ZoneInfo(tz)
    aware = value.replace(tzinfo=zone)
    if aware.astimezone(UTC).astimezone(zone).replace(tzinfo=None) != value:
        raise ValueError(f"{value:%H:%M} on {value:%d %b %Y} doesn't exist in {tz} (daylight-saving gap).")
    return aware.astimezone(UTC)
