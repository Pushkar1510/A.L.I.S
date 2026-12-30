"""Database-backed store of proposals awaiting clarification.

Same interface and semantics as the in-memory `PendingStore`:
- at most one pending proposal per conversation,
- entries expire after `ttl` on the application clock (default 15 minutes) and are then
  marked `expired`, never returned again,
- `get` returns a fresh, re-validated copy; the stored payload is data only.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from pydantic import ValidationError
from sqlalchemy import func, select, update

from app.db.models import DEFAULT_OWNER, Conversation, PendingProposal, ProposalStatus
from app.db.session import Database
from app.nlu.proposals import ActionProposal

logger = logging.getLogger(__name__)


class DbPendingStore:
    def __init__(self, db: Database, ttl: timedelta = timedelta(minutes=15), owner_id: str = DEFAULT_OWNER):
        self.db, self.ttl, self.owner = db, ttl, owner_id

    def _owned(self, s, cid: str) -> bool:
        conv = s.get(Conversation, cid)
        return conv is not None and conv.owner_id == self.owner

    def get(self, conversation_id: str, now: datetime) -> ActionProposal | None:
        with self.db.session() as s:
            if not self._owned(s, conversation_id):
                return None
            row = s.scalars(
                select(PendingProposal)
                .where(PendingProposal.conversation_id == conversation_id, PendingProposal.status == ProposalStatus.PENDING)
                .order_by(PendingProposal.id.desc())
            ).first()
            if row is None:
                return None
            if now > row.expires_at or now < row.created_at:
                row.status = ProposalStatus.EXPIRED
                return None
            try:
                return ActionProposal.model_validate(row.payload)
            except ValidationError:
                logger.warning("Discarding unreadable pending proposal %s", row.id)
                row.status = ProposalStatus.CANCELLED
                return None

    def set(self, conversation_id: str, proposal: ActionProposal, now: datetime) -> None:
        with self.db.session() as s:
            conv = s.get(Conversation, conversation_id)
            if conv is None:
                s.add(Conversation(id=conversation_id, owner_id=self.owner, created_at=now, updated_at=now))
                s.flush()
            elif conv.owner_id != self.owner:
                return
            self._close(s, conversation_id, ProposalStatus.CANCELLED)
            s.add(
                PendingProposal(
                    conversation_id=conversation_id,
                    intent=proposal.intent.value,
                    payload=proposal.model_dump(mode="json"),
                    missing_fields=list(proposal.missing_fields),
                    status=ProposalStatus.PENDING,
                    created_at=now,
                    expires_at=now + self.ttl,
                )
            )

    def clear(self, conversation_id: str) -> None:
        with self.db.session() as s:
            self._close(s, conversation_id, ProposalStatus.CONSUMED)

    @staticmethod
    def _close(s, conversation_id: str, status: ProposalStatus) -> None:
        s.execute(
            update(PendingProposal)
            .where(PendingProposal.conversation_id == conversation_id, PendingProposal.status == ProposalStatus.PENDING)
            .values(status=status)
        )

    def __len__(self) -> int:
        with self.db.session() as s:
            return s.scalar(
                select(func.count()).select_from(PendingProposal).where(PendingProposal.status == ProposalStatus.PENDING)
            ) or 0
