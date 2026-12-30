"""Wiring: one object holding every service for an owner."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from app.core.clock import Clock
from app.db.models import DEFAULT_OWNER
from app.db.session import Database
from pathlib import Path

from app.security.policy import PolicyEngine
from app.services.accounts import AccountService
from app.services.approvals import ApprovalController
from app.services.conversations import ConversationService
from app.services.pending import DbPendingStore
from app.services.reminders import ReminderService
from app.services.tasks import TaskService


@dataclass
class Services:
    db: Database
    tasks: TaskService
    reminders: ReminderService
    conversations: ConversationService
    pending: DbPendingStore
    timezone: str
    approvals: ApprovalController

    @classmethod
    def build(
        cls, db: Database, clock: Clock, timezone: str, pending_ttl: timedelta = timedelta(minutes=15),
        owner_id: str = DEFAULT_OWNER, approval_ttl: timedelta | None = None, prohibited: list[str] | None = None,
        key_dir: Path | None = None,
    ) -> Services:  # fmt: skip
        from app.core.config import get_settings

        settings = get_settings()
        reminders = ReminderService(db, clock, timezone, owner_id)
        tasks = TaskService(db, clock, timezone, owner_id)
        tasks.on_undo = reminders.changed  # an undo may restore or remove a reminder
        approvals = ApprovalController(
            db, clock, tasks, reminders, AccountService(db, clock, owner_id), key_dir or settings.token_dir,
            ttl=approval_ttl or timedelta(minutes=settings.approval_ttl_minutes),
            engine=PolicyEngine(settings.prohibited_actions if prohibited is None else prohibited), owner_id=owner_id,
        )  # fmt: skip
        return cls(
            db=db,
            tasks=tasks,
            reminders=reminders,
            conversations=ConversationService(db, clock, owner_id),
            pending=DbPendingStore(db, pending_ttl, owner_id),
            timezone=timezone,
            approvals=approvals,
        )
