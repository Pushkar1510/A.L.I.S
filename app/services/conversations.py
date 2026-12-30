"""Conversation and message persistence."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.clock import Clock
from app.db.models import DEFAULT_OWNER, Conversation, Message, MessageRole
from app.db.session import Database
from app.services.errors import NotFoundError
from app.services.schemas import ConversationOut, MessageOut


class ConversationService:
    def __init__(self, db: Database, clock: Clock, owner_id: str = DEFAULT_OWNER):
        self.db, self.clock, self.owner = db, clock, owner_id

    def _ensure(self, s: Session, cid: str) -> Conversation:
        conv = s.get(Conversation, cid)
        if conv is None:
            now = self.clock()
            conv = Conversation(id=cid, owner_id=self.owner, created_at=now, updated_at=now)
            s.add(conv)
            s.flush()
        elif conv.owner_id != self.owner:
            # Another owner's id: indistinguishable from "does not exist" and never readable.
            raise NotFoundError("No such conversation.")
        return conv

    def ensure(self, cid: str) -> None:
        with self.db.session() as s:
            self._ensure(s, cid)

    def add_message(
        self, cid: str, role: MessageRole, content: str, *, intent: str | None = None,
        meta: dict | None = None, request_id: str | None = None,
    ) -> int:  # fmt: skip
        with self.db.session() as s:
            conv = self._ensure(s, cid)
            if conv.title is None and role == MessageRole.USER:
                conv.title = content[:80]
            conv.updated_at = self.clock()
            msg = Message(
                conversation_id=cid, role=role, content=content, intent=intent, meta=meta,
                request_id=request_id, created_at=self.clock(),
            )  # fmt: skip
            s.add(msg)
            s.flush()
            return msg.id

    def reply_for_request(self, cid: str, request_id: str) -> tuple[bool, Message | None]:
        """(seen, assistant reply) for a client request id, for duplicate-submission protection."""
        with self.db.session() as s:
            conv = s.get(Conversation, cid)
            if conv is None or conv.owner_id != self.owner:
                return False, None
            user = s.scalars(
                select(Message).where(Message.conversation_id == cid, Message.request_id == request_id)
            ).first()
            if user is None:
                return False, None
            reply = s.scalars(
                select(Message)
                .where(Message.conversation_id == cid, Message.id > user.id, Message.role == MessageRole.ASSISTANT)
                .order_by(Message.id)
            ).first()
            return True, reply

    def latest_meta(self, cid: str, key: str, scan: int = 50) -> dict | None:
        """meta[key] of the most recent assistant message in this conversation that has it."""
        with self.db.session() as s:
            conv = s.get(Conversation, cid)
            if conv is None or conv.owner_id != self.owner:
                return None
            q = (select(Message.meta).where(Message.conversation_id == cid, Message.role == MessageRole.ASSISTANT)
                 .order_by(Message.id.desc()).limit(scan))  # fmt: skip
            for meta in s.scalars(q):
                if isinstance(meta, dict) and isinstance(meta.get(key), dict):
                    return dict(meta[key])
        return None

    def history(self, cid: str, limit: int = 10) -> list[MessageOut]:
        """The most recent `limit` messages, oldest first."""
        if limit <= 0:
            return []
        with self.db.session() as s:
            conv = s.get(Conversation, cid)
            if conv is None or conv.owner_id != self.owner:
                return []
            q = select(Message).where(Message.conversation_id == cid).order_by(Message.id.desc()).limit(limit)
            return [MessageOut.model_validate(m) for m in reversed(list(s.scalars(q)))]

    def get(self, cid: str) -> ConversationOut:
        with self.db.session() as s:
            conv = s.get(Conversation, cid)
            if conv is None or conv.owner_id != self.owner:
                raise NotFoundError("No such conversation.")
            return ConversationOut.model_validate(conv)

    def messages(self, cid: str, limit: int = 200, before_id: int | None = None) -> list[MessageOut]:
        self.get(cid)
        with self.db.session() as s:
            q = select(Message).where(Message.conversation_id == cid)
            if before_id:
                q = q.where(Message.id < before_id)
            q = q.order_by(Message.id.desc()).limit(limit)
            return [MessageOut.model_validate(m) for m in reversed(list(s.scalars(q)))]

    def list(self, limit: int = 50) -> list[ConversationOut]:
        with self.db.session() as s:
            q = (
                select(Conversation)
                .where(Conversation.owner_id == self.owner)
                .order_by(Conversation.updated_at.desc())
                .limit(limit)
            )
            return [ConversationOut.model_validate(c) for c in s.scalars(q)]

    def count_messages(self, cid: str) -> int:
        with self.db.session() as s:
            return s.scalar(select(func.count()).select_from(Message).where(Message.conversation_id == cid)) or 0
