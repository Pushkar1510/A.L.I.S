"""Operation history and undo.

Every change to a task or reminder writes an `operations` row in the SAME transaction as the
change, holding JSON snapshots of the record before and after. Undo is allowed only when:

- the operation has not already been undone,
- it is the most recent un-undone operation on that record (otherwise later changes would be lost),
- the record's current state still equals the operation's `after` snapshot
  (i.e. nothing else changed it since), and
- for an undone delete, the original id is still free.

Undo restores the `before` snapshot (or removes the record, for a create) and marks the
operation undone, all in one transaction. If the transaction fails, nothing is marked undone.
"""

from __future__ import annotations

from contextvars import ContextVar
from datetime import UTC, date, datetime, time
from typing import Any

from sqlalchemy import Date, Time, select
from sqlalchemy.orm import Session

from app.db.base import UTCDateTime, utcnow
from app.db.models import AuditEvent, Operation, Reminder, Task
from app.services.errors import ConflictError, NotFoundError

MODELS: dict[str, type[Task] | type[Reminder]] = {"task": Task, "reminder": Reminder}

# Phase 8.2: set by ApprovalController.auto() around an automatic local action. When present, the
# "auto_executed" audit event is written in the SAME transaction as the change and its operation
# row, so the three commit or roll back together.
AUTO_AUDIT: ContextVar[dict[str, Any] | None] = ContextVar("alis_auto_audit", default=None)


def _audit_in_tx(session: Session, op: Operation, kind: str) -> None:
    info = AUTO_AUDIT.get()
    if info is None:
        return
    session.add(AuditEvent(
        owner_id=op.owner_id, event="auto_executed", action_type=info["action"], policy="auto",
        conversation_id=info.get("conversation_id"), created_at=utcnow(),
        details={"operation_id": op.id, "entity": op.entity_type, "entity_id": op.entity_id, "change": kind,
                 "undoable": kind != "undo"},
    ))  # fmt: skip
    info["audited"] = info.get("audited", 0) + 1
_VOLATILE = {"updated_at"}


def snapshot(obj: Task | Reminder) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in obj.__table__.columns:
        v = getattr(obj, col.key)
        if isinstance(v, datetime) and v.tzinfo is not None:
            v = v.astimezone(UTC).isoformat()  # one canonical form, so comparisons are exact
        elif isinstance(v, datetime | date | time):
            v = v.isoformat()
        out[col.key] = v
    return out


def _restore_value(obj, key: str, raw: Any) -> Any:
    if raw is None:
        return None
    coltype = obj.__table__.columns[key].type
    if isinstance(coltype, UTCDateTime):
        return datetime.fromisoformat(raw)
    if isinstance(coltype, Date):
        return date.fromisoformat(raw)
    if isinstance(coltype, Time):
        return time.fromisoformat(raw)
    return raw


def apply_snapshot(obj, data: dict[str, Any]) -> None:
    for key, raw in data.items():
        if key in obj.__table__.columns and not key.startswith("_"):
            setattr(obj, key, _restore_value(obj, key, raw))


def _same(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    strip = lambda d: {k: v for k, v in (d or {}).items() if k not in _VOLATILE and not k.startswith("_")}  # noqa: E731
    return strip(a) == strip(b)


def record(
    session: Session,
    *,
    owner_id: str,
    entity: Task | Reminder,
    entity_type: str,
    action: str,
    before: dict[str, Any] | None,
    conversation_id: str | None,
) -> Operation:
    session.flush()  # ensure ids/defaults exist for the snapshot
    after = None if action == "delete" else snapshot(entity)
    op = Operation(
        owner_id=owner_id,
        conversation_id=conversation_id,
        entity_type=entity_type,
        entity_id=entity.id,
        action=action,
        before=before,
        after=after,
    )
    session.add(op)
    session.flush()
    _audit_in_tx(session, op, action)
    return op


def undo(session: Session, owner_id: str, op: Operation) -> Operation:
    if op.owner_id != owner_id:
        raise NotFoundError("No such operation.")
    if op.undone_at is not None:
        raise ConflictError("That change has already been undone.")
    later = session.scalars(
        select(Operation.id).where(
            Operation.owner_id == owner_id,
            Operation.entity_type == op.entity_type,
            Operation.entity_id == op.entity_id,
            Operation.id > op.id,
            Operation.undone_at.is_(None),
        )
    ).first()
    if later is not None:
        raise ConflictError("That record has changed since; undo the later change first.")

    model = MODELS[op.entity_type]
    current = session.get(model, op.entity_id)
    if op.action == "delete":
        if current is not None:
            raise ConflictError("Can't restore: a record with that id exists again.")
        restored = model()
        apply_snapshot(restored, op.before or {})
        session.add(restored)
        session.flush()
        for rid in (op.before or {}).get("_reminder_ids", []):
            rem = session.get(Reminder, rid)
            if rem is not None and rem.owner_id == owner_id and rem.task_id is None:
                rem.task_id = restored.id
    else:
        if current is None or current.owner_id != owner_id:
            raise ConflictError("Can't undo: that record no longer exists.")
        if not _same(snapshot(current), op.after):
            raise ConflictError("Can't undo: the record was changed since.")
        if op.action == "create":
            session.delete(current)
        else:
            apply_snapshot(current, op.before or {})
    op.undone_at = utcnow()
    session.flush()
    _audit_in_tx(session, op, "undo")
    return op


def last_undoable(session: Session, owner_id: str, conversation_id: str | None) -> Operation | None:
    q = select(Operation).where(Operation.owner_id == owner_id, Operation.undone_at.is_(None))
    if conversation_id is not None:
        q = q.where(Operation.conversation_id == conversation_id)
    return session.scalars(q.order_by(Operation.id.desc())).first()
