"""Wiring: one object holding every service for an owner."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from app.core.clock import Clock
from app.db.models import DEFAULT_OWNER
from app.db.session import Database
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

    @classmethod
    def build(
        cls, db: Database, clock: Clock, timezone: str, pending_ttl: timedelta = timedelta(minutes=15),
        owner_id: str = DEFAULT_OWNER,
    ) -> Services:  # fmt: skip
        reminders = ReminderService(db, clock, timezone, owner_id)
        tasks = TaskService(db, clock, timezone, owner_id)
        tasks.on_undo = reminders.changed  # an undo may restore or remove a reminder
        return cls(
            db=db,
            tasks=tasks,
            reminders=reminders,
            conversations=ConversationService(db, clock, owner_id),
            pending=DbPendingStore(db, pending_ttl, owner_id),
            timezone=timezone,
        )
