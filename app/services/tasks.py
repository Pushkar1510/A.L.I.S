"""Task service: the only code that changes tasks. Each public method is one transaction."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.clock import Clock
from app.db.models import DEFAULT_OWNER, Operation, Reminder, Task, TaskPriority, TaskStatus
from app.db.session import Database
from app.services import history
from app.services.errors import ConflictError, NotFoundError
from app.services.matching import best_matches
from app.services.schemas import TaskCreate, TaskFilter, TaskOut, TaskUpdate

ACTIVE = (TaskStatus.PENDING, TaskStatus.IN_PROGRESS)


class TaskResult:
    def __init__(self, task: TaskOut | None, operation_id: int | None, created: bool = True):
        self.task, self.operation_id, self.created = task, operation_id, created


def _due_at(task: Task) -> datetime | None:
    if task.due_date is None or task.due_time is None:
        return None
    zone = ZoneInfo(task.timezone)
    return datetime.combine(task.due_date, task.due_time, tzinfo=zone).astimezone(UTC)


class TaskService:
    def __init__(self, db: Database, clock: Clock, default_timezone: str, owner_id: str = DEFAULT_OWNER):
        self.db, self.clock, self.tz, self.owner = db, clock, default_timezone, owner_id
        # Called after an undo commits (undo can change reminders, so the scheduler re-reads them).
        self.on_undo = None

    # ------------------------------------------------------------------ helpers

    def _get(self, s: Session, task_id: int) -> Task:
        task = s.get(Task, task_id)
        if task is None or task.owner_id != self.owner:
            raise NotFoundError(f"No task with id {task_id}.")
        return task

    # ------------------------------------------------------------------ queries

    def get(self, task_id: int) -> TaskOut:
        with self.db.session() as s:
            return TaskOut.model_validate(self._get(s, task_id))

    def list(self, f: TaskFilter | None = None) -> list[TaskOut]:
        f = f or TaskFilter()
        with self.db.session() as s:
            q = select(Task).where(Task.owner_id == self.owner)
            if f.status:
                q = q.where(Task.status.in_([x.value for x in f.status]))
            if f.priority:
                q = q.where(Task.priority.in_([x.value for x in f.priority]))
            if f.due_from or f.due_to:
                dated = Task.due_date.is_not(None)
                if f.due_from:
                    dated = dated & (Task.due_date >= f.due_from)
                if f.due_to:
                    dated = dated & (Task.due_date <= f.due_to)
                q = q.where(or_(dated, Task.due_date.is_(None)) if f.include_undated else dated)
            if f.q:
                q = q.where(Task.title.ilike(f"%{f.q}%"))  # bound parameter, not SQL text
            q = q.order_by(Task.due_date.is_(None), Task.due_date, Task.due_time, Task.id).limit(f.limit)
            return [TaskOut.model_validate(t) for t in s.scalars(q)]

    def find(self, reference: str, statuses: tuple[TaskStatus, ...] | None = ACTIVE) -> list[TaskOut]:
        """All tasks best matching the user's words. More than one => caller must ask."""
        with self.db.session() as s:
            q = select(Task).where(Task.owner_id == self.owner)
            if statuses:
                q = q.where(Task.status.in_([x.value for x in statuses]))
            tasks = list(s.scalars(q))
            return [TaskOut.model_validate(t) for t in best_matches(reference, tasks, lambda t: t.title)]

    # ------------------------------------------------------------------ commands

    def create(self, data: TaskCreate, conversation_id: str | None = None) -> TaskResult:
        if data.request_id:
            with self.db.session() as s:
                existing = s.scalars(
                    select(Task).where(Task.owner_id == self.owner, Task.request_id == data.request_id)
                ).first()
                if existing is not None:
                    return TaskResult(TaskOut.model_validate(existing), None, created=False)
        try:
            with self.db.session() as s:
                task = Task(owner_id=self.owner, **data.model_dump(exclude={"timezone"}), timezone=data.timezone or self.tz)
                task.due_at = _due_at(task)
                now = self.clock()
                task.created_at = task.updated_at = now
                s.add(task)
                op = history.record(
                    s, owner_id=self.owner, entity=task, entity_type="task", action="create",
                    before=None, conversation_id=conversation_id,
                )  # fmt: skip
                return TaskResult(TaskOut.model_validate(task), op.id)
        except Exception as exc:  # duplicate request_id raced in between: return the winner
            if data.request_id and isinstance(exc.__cause__, IntegrityError):
                return self.create(data, conversation_id)
            raise

    def update(self, task_id: int, data: TaskUpdate, conversation_id: str | None = None) -> TaskResult:
        with self.db.session() as s:
            task = self._get(s, task_id)
            before = history.snapshot(task)
            changes = data.model_dump(exclude_unset=True)
            for key, value in changes.items():
                setattr(task, key, value)
            if task.due_time is not None and task.due_date is None:
                raise ConflictError("A due time needs a due date.")
            if "status" in changes:
                task.completed_at = self.clock() if task.status == TaskStatus.COMPLETED else None
            task.due_at = _due_at(task)
            task.updated_at = self.clock()
            if history._same(before, history.snapshot(task)):
                return TaskResult(TaskOut.model_validate(task), None)
            action = {"completed": "complete", "cancelled": "cancel"}.get(changes.get("status", ""), "update")
            op = history.record(
                s, owner_id=self.owner, entity=task, entity_type="task", action=action,
                before=before, conversation_id=conversation_id,
            )  # fmt: skip
            return TaskResult(TaskOut.model_validate(task), op.id)

    def set_priority(self, task_id: int, priority: TaskPriority, conversation_id: str | None = None) -> TaskResult:
        return self.update(task_id, TaskUpdate(priority=priority), conversation_id)

    def complete(self, task_id: int, conversation_id: str | None = None) -> TaskResult:
        current = self.get(task_id)
        if current.status == TaskStatus.COMPLETED:
            raise ConflictError(f"“{current.title}” is already completed.")
        if current.status == TaskStatus.CANCELLED:
            raise ConflictError(f"“{current.title}” was cancelled; reopen it first.")
        return self.update(task_id, TaskUpdate(status=TaskStatus.COMPLETED), conversation_id)

    def cancel(self, task_id: int, conversation_id: str | None = None) -> TaskResult:
        current = self.get(task_id)
        if current.status == TaskStatus.CANCELLED:
            raise ConflictError(f"“{current.title}” is already cancelled.")
        return self.update(task_id, TaskUpdate(status=TaskStatus.CANCELLED), conversation_id)

    def delete(self, task_id: int, conversation_id: str | None = None) -> TaskResult:
        with self.db.session() as s:
            return self.delete_in(s, task_id, conversation_id)

    def delete_in(self, s: Session, task_id: int, conversation_id: str | None = None) -> TaskResult:
        """Delete inside the caller's transaction (used by approved deletions)."""
        task = self._get(s, task_id)
        before = history.snapshot(task)
        before["_reminder_ids"] = [r.id for r in s.scalars(select(Reminder).where(Reminder.task_id == task.id))]
        out = TaskOut.model_validate(task)
        s.delete(task)
        op = history.record(
            s, owner_id=self.owner, entity=task, entity_type="task", action="delete",
            before=before, conversation_id=conversation_id,
        )  # fmt: skip
        return TaskResult(out, op.id)

    # ------------------------------------------------------------------ undo

    def undo(self, operation_id: int) -> Operation:
        with self.db.session() as s:
            op = s.get(Operation, operation_id)
            if op is None:
                raise NotFoundError(f"No operation with id {operation_id}.")
            done = history.undo(s, self.owner, op)
        self._undone()
        return done

    def undo_last(self, conversation_id: str | None) -> Operation:
        with self.db.session() as s:
            op = history.last_undoable(s, self.owner, conversation_id)
            if op is None:
                raise NotFoundError("There's nothing to undo.")
            done = history.undo(s, self.owner, op)
        self._undone()
        return done

    def _undone(self) -> None:
        if self.on_undo is not None:
            self.on_undo()

    def operations(self, limit: int = 50) -> list[Operation]:
        with self.db.session() as s:
            q = select(Operation).where(Operation.owner_id == self.owner).order_by(Operation.id.desc()).limit(limit)
            return list(s.scalars(q))
