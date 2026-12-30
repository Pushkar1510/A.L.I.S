"""ORM models.

Conventions:
- Every instant (created/updated/scheduled/expires) is a UTC `UTCDateTime`.
- User-facing due dates keep the user's local calendar date/time plus an explicit IANA
  `timezone`, because "due Friday" is a local-calendar concept, not an instant.
- `owner_id` is on every top-level record. It is always "local" today (single user); all
  queries filter on it so multi-user ownership can be added without a schema redesign.
- Enumerated columns are plain strings guarded by CHECK constraints.
"""

from __future__ import annotations

from datetime import date, datetime, time
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Date,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Time,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UTCDateTime, utcnow

DEFAULT_OWNER = "local"


class ConversationStatus(StrEnum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class TaskStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class TaskPriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class ReminderStatus(StrEnum):
    PENDING = "pending"  # waiting for its time (or for a retry)
    DELIVERING = "delivering"  # claimed by the scheduler; a notification attempt is in progress
    DELIVERED = "delivered"  # the desktop notification server accepted the notification
    DISMISSED = "dismissed"  # the user dismissed it
    CANCELLED = "cancelled"  # the user cancelled it before delivery
    MISSED = "missed"  # its time passed beyond the recovery window (e.g. laptop was off)
    FAILED = "failed"  # every delivery attempt failed


class DeliveryOutcome(StrEnum):
    DELIVERED = "delivered"
    FAILED = "failed"
    INTERRUPTED = "interrupted"  # ALIS stopped mid-attempt; outcome unknown, retried
    MISSED = "missed"


class ProposalStatus(StrEnum):
    PENDING = "pending"
    CONSUMED = "consumed"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


def _check(column: str, enum: type[StrEnum]) -> CheckConstraint:
    values = ", ".join(f"'{e.value}'" for e in enum)
    return CheckConstraint(f"{column} IN ({values})", name=f"{column}_valid")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_OWNER, index=True)
    title: Mapped[str | None] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(16), default=ConversationStatus.ACTIVE)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.id"
    )
    proposals: Mapped[list[PendingProposal]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )

    __table_args__ = (_check("status", ConversationStatus),)


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    intent: Mapped[str | None] = mapped_column(String(40))
    meta: Mapped[dict[str, Any] | None] = mapped_column("metadata", JSON)
    # Client-supplied idempotency key (user messages only): a resubmitted request is not re-processed.
    request_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")

    __table_args__ = (
        _check("role", MessageRole),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
        UniqueConstraint("conversation_id", "request_id", name="uq_messages_conversation_request"),
    )


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_OWNER)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), default=TaskStatus.PENDING)
    priority: Mapped[str] = mapped_column(String(16), default=TaskPriority.NORMAL)
    # Local due date/time in `timezone`; due_at is the same moment in UTC (only if a time is set).
    due_date: Mapped[date | None] = mapped_column(Date)
    due_time: Mapped[time | None] = mapped_column(Time)
    due_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    timezone: Mapped[str] = mapped_column(String(64))
    request_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    reminders: Mapped[list[Reminder]] = relationship(back_populates="task", passive_deletes=True)

    __table_args__ = (
        _check("status", TaskStatus),
        _check("priority", TaskPriority),
        Index("ix_tasks_owner_status", "owner_id", "status"),
        Index("ix_tasks_owner_due_date", "owner_id", "due_date"),
        UniqueConstraint("owner_id", "request_id", name="uq_tasks_owner_request"),
    )


class Reminder(Base):
    __tablename__ = "reminders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_OWNER)
    task_id: Mapped[int | None] = mapped_column(ForeignKey("tasks.id", ondelete="SET NULL"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    scheduled_at: Mapped[datetime] = mapped_column(UTCDateTime)  # the instant, in UTC (moves when snoozed)
    timezone: Mapped[str] = mapped_column(String(64))  # zone the user scheduled it in
    status: Mapped[str] = mapped_column(String(16), default=ReminderStatus.PENDING)
    # Delivery state (Phase 5)
    original_scheduled_at: Mapped[datetime | None] = mapped_column(UTCDateTime)  # first requested time
    next_attempt_at: Mapped[datetime | None] = mapped_column(UTCDateTime)  # when the scheduler may try next
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text)
    claimed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    delivered_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    dismissed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    request_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)

    task: Mapped[Task | None] = relationship(back_populates="reminders")
    deliveries: Mapped[list[ReminderDelivery]] = relationship(
        back_populates="reminder", cascade="all, delete-orphan", passive_deletes=True, order_by="ReminderDelivery.id"
    )

    __table_args__ = (
        _check("status", ReminderStatus),
        Index("ix_reminders_owner_status_scheduled", "owner_id", "status", "scheduled_at"),
        Index("ix_reminders_status_next_attempt", "status", "next_attempt_at"),
        UniqueConstraint("owner_id", "request_id", name="uq_reminders_owner_request"),
    )


class ReminderDelivery(Base):
    """One row per delivery attempt (or missed decision). The audit trail for notifications."""

    __tablename__ = "reminder_deliveries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reminder_id: Mapped[int] = mapped_column(ForeignKey("reminders.id", ondelete="CASCADE"))
    attempt: Mapped[int] = mapped_column(Integer)
    outcome: Mapped[str] = mapped_column(String(16))
    error: Mapped[str | None] = mapped_column(Text)
    notification_id: Mapped[str | None] = mapped_column(String(64))  # id returned by the notification server
    due_at: Mapped[datetime] = mapped_column(UTCDateTime)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    reminder: Mapped[Reminder] = relationship(back_populates="deliveries")

    __table_args__ = (
        _check("outcome", DeliveryOutcome),
        Index("ix_reminder_deliveries_reminder", "reminder_id", "id"),
    )


class PendingProposal(Base):
    """A proposal awaiting the user's clarification. Payload is a validated ActionProposal (data, never code)."""

    __tablename__ = "pending_proposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    intent: Mapped[str] = mapped_column(String(40))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    missing_fields: Mapped[list[str]] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(16), default=ProposalStatus.PENDING)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime)

    conversation: Mapped[Conversation] = relationship(back_populates="proposals")

    __table_args__ = (
        _check("status", ProposalStatus),
        Index("ix_pending_proposals_conversation_status", "conversation_id", "status"),
    )


class Operation(Base):
    """Audit/undo log: one row per change to a task or reminder, with before/after snapshots."""

    __tablename__ = "operations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_OWNER)
    conversation_id: Mapped[str | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), index=True
    )
    entity_type: Mapped[str] = mapped_column(String(16))  # task | reminder
    entity_id: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(16))  # create | update | complete | cancel | delete | snooze | dismiss
    before: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    after: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    undone_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    __table_args__ = (
        CheckConstraint("entity_type IN ('task', 'reminder')", name="entity_type_valid"),
        CheckConstraint(
            "action IN ('create', 'update', 'complete', 'cancel', 'delete', 'snooze', 'dismiss')", name="action_valid"
        ),
        Index("ix_operations_owner_created", "owner_id", "created_at"),
    )


# ------------------------------------------------------------------ Phase 6: external accounts


class AccountProvider(StrEnum):
    GOOGLE = "google"


class AccountLabel(StrEnum):
    WORK = "work"
    PERSONAL = "personal"


class AccountStatus(StrEnum):
    CONNECTED = "connected"
    EXPIRED = "expired"  # access token can't be refreshed right now (e.g. network); may recover
    REVOKED = "revoked"  # Google rejected the refresh token: the user must reconnect
    DISCONNECTED = "disconnected"  # the user disconnected it; tokens deleted
    ERROR = "error"


class ExternalAccount(Base):
    """A connected third-party account (Google today). Holds NO secrets.

    Tokens live in the OS keyring or a 0600 file outside the repository; `credential_ref` is
    only the key under which they are stored.
    """

    __tablename__ = "external_accounts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)  # UUID
    owner_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_OWNER)
    provider: Mapped[str] = mapped_column(String(16), default=AccountProvider.GOOGLE)
    label: Mapped[str] = mapped_column(String(16))
    email: Mapped[str | None] = mapped_column(String(320))
    status: Mapped[str] = mapped_column(String(16), default=AccountStatus.CONNECTED)
    credential_ref: Mapped[str | None] = mapped_column(String(128))
    scopes: Mapped[list[str]] = mapped_column(JSON, default=list)
    timezone: Mapped[str | None] = mapped_column(String(64))  # the primary calendar's zone
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_connected_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)

    __table_args__ = (
        _check("provider", AccountProvider),
        _check("label", AccountLabel),
        _check("status", AccountStatus),
        # One account per label per provider, so "work" always selects exactly one account.
        UniqueConstraint("owner_id", "provider", "label", name="uq_external_accounts_owner_provider_label"),
        Index("ix_external_accounts_owner_status", "owner_id", "status"),
    )


# ------------------------------------------------------------------ Phase 8: approvals and audit


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    EXECUTING = "executing"
    EXECUTED = "executed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    # Phase 8.2: an external action was started but whether it took effect can't be established
    # (crash, timeout). Never retried automatically; the user resolves it after checking.
    OUTCOME_UNKNOWN = "outcome_unknown"


TERMINAL_APPROVAL_STATUSES = frozenset(
    {ApprovalStatus.REJECTED, ApprovalStatus.EXPIRED, ApprovalStatus.EXECUTED, ApprovalStatus.FAILED, ApprovalStatus.CANCELLED}
)


INFLIGHT_WHERE = "fingerprint IS NOT NULL AND status IN ('executing', 'outcome_unknown')"


class ApprovalRequest(Base):
    """One proposed action awaiting (or past) an explicit approval of its exact payload.

    `payload_hash` is the SHA-256 of the canonical {action, account, payload, id, nonce};
    `signature` is an HMAC over it with a key that is not in the database. Status changes are
    conditional updates (`WHERE status = … AND version = …`), so only one caller can win a race.
    Once the request reaches a final state, any email body is replaced by its SHA-256.
    """

    __tablename__ = "approval_requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)  # random UUID4
    owner_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_OWNER)
    conversation_id: Mapped[str | None] = mapped_column(ForeignKey("conversations.id", ondelete="SET NULL"), index=True)
    action_type: Mapped[str] = mapped_column(String(48))
    account_id: Mapped[str | None] = mapped_column(String(36))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    payload_hash: Mapped[str] = mapped_column(String(64))
    nonce: Mapped[str] = mapped_column(String(64))
    signature: Mapped[str] = mapped_column(String(64))
    summary: Mapped[str] = mapped_column(String(500))
    reversible: Mapped[bool] = mapped_column(default=False)
    external: Mapped[bool] = mapped_column(default=False)
    status: Mapped[str] = mapped_column(String(16), default=ApprovalStatus.PENDING)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime)
    decided_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    approved_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    executed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    failure_reason: Mapped[str | None] = mapped_column(String(500))
    # Phase 8.2
    idempotency_key: Mapped[str | None] = mapped_column(String(64))  # passed to (future) executors
    fingerprint: Mapped[str | None] = mapped_column(String(64), index=True)  # SHA-256 of action+account+payload
    key_id: Mapped[str | None] = mapped_column(String(16))  # which approval key signed this record

    __table_args__ = (
        _check("status", ApprovalStatus),
        Index("ix_approval_requests_owner_status", "owner_id", "status"),
        # At most one in-flight (executing / outcome_unknown) request per identical action+account+payload:
        # the database itself refuses a second one, across processes and restarts (Phase 8.3, H-1).
        Index("uq_approval_requests_inflight_fingerprint", "owner_id", "fingerprint", unique=True,
              sqlite_where=text(INFLIGHT_WHERE)),  # fmt: skip
    )


class AuditEvent(Base):
    """Append-only audit trail. Database triggers reject UPDATE and DELETE on this table.

    Holds no tokens, passwords, email bodies or attachment contents: only what happened, to
    which action/account/conversation, and short non-sensitive details.
    """

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), default=DEFAULT_OWNER)
    event: Mapped[str] = mapped_column(String(32))
    action_type: Mapped[str] = mapped_column(String(64))
    approval_id: Mapped[str | None] = mapped_column(String(36), index=True)
    account_id: Mapped[str | None] = mapped_column(String(36))
    conversation_id: Mapped[str | None] = mapped_column(String(64))
    policy: Mapped[str | None] = mapped_column(String(16))
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    __table_args__ = (Index("ix_audit_events_owner_created", "owner_id", "created_at"),)
