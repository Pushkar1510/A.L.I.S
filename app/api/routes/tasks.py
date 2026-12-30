"""Task CRUD and the upcoming overview."""

from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel

from app.api.routes.deps import gated, get_services
from app.db.models import TaskPriority, TaskStatus
from app.security.policy import ActionType
from app.services.approvals import ApprovalOut
from app.services.container import Services
from app.services.schemas import ReminderOut, TaskCreate, TaskFilter, TaskOut, TaskUpdate

router = APIRouter(prefix="/api", tags=["tasks"])
Svc = Annotated[Services, Depends(get_services)]


class TaskChange(BaseModel):
    task: TaskOut
    operation_id: int | None


class PriorityBody(BaseModel):
    priority: TaskPriority


@router.get("/tasks", response_model=list[TaskOut])
def list_tasks(
    svc: Svc,
    status: Annotated[list[TaskStatus] | None, Query()] = None,
    priority: Annotated[list[TaskPriority] | None, Query()] = None,
    due_from: date | None = None,
    due_to: date | None = None,
    include_undated: bool = True,
    q: Annotated[str | None, Query(max_length=200)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
):
    return svc.tasks.list(TaskFilter(status=status, priority=priority, due_from=due_from, due_to=due_to,
                                     include_undated=include_undated, q=q, limit=limit))  # fmt: skip


@router.post("/tasks", response_model=TaskChange, status_code=201)
def create_task(body: TaskCreate, svc: Svc, response: Response):
    r = gated(svc, ActionType.TASK_CREATE, lambda: svc.tasks.create(body))
    if not r.created:
        response.status_code = 200  # duplicate request_id: the original task, unchanged
    return TaskChange(task=r.task, operation_id=r.operation_id)


@router.get("/tasks/{task_id}", response_model=TaskOut)
def get_task(task_id: int, svc: Svc):
    return svc.tasks.get(task_id)


@router.patch("/tasks/{task_id}", response_model=TaskChange)
def update_task(task_id: int, body: TaskUpdate, svc: Svc):
    r = gated(svc, ActionType.TASK_EDIT, lambda: svc.tasks.update(task_id, body))
    return TaskChange(task=r.task, operation_id=r.operation_id)


@router.put("/tasks/{task_id}/priority", response_model=TaskChange)
def set_priority(task_id: int, body: PriorityBody, svc: Svc):
    r = gated(svc, ActionType.TASK_EDIT, lambda: svc.tasks.set_priority(task_id, body.priority))
    return TaskChange(task=r.task, operation_id=r.operation_id)


@router.post("/tasks/{task_id}/complete", response_model=TaskChange)
def complete_task(task_id: int, svc: Svc):
    r = gated(svc, ActionType.TASK_COMPLETE, lambda: svc.tasks.complete(task_id))
    return TaskChange(task=r.task, operation_id=r.operation_id)


@router.post("/tasks/{task_id}/cancel", response_model=TaskChange)
def cancel_task(task_id: int, svc: Svc):
    r = gated(svc, ActionType.TASK_CANCEL, lambda: svc.tasks.cancel(task_id))
    return TaskChange(task=r.task, operation_id=r.operation_id)


@router.delete("/tasks/{task_id}", response_model=ApprovalOut, status_code=202)
def delete_task(task_id: int, svc: Svc):
    """Deleting needs an explicit approval: this only prepares it (see /api/approvals)."""
    return svc.approvals.propose(ActionType.TASK_DELETE, {"task_id": task_id})


class Upcoming(BaseModel):
    tasks: list[TaskOut]
    reminders: list[ReminderOut]
    window_days: int


@router.get("/upcoming", response_model=Upcoming)
def upcoming(svc: Svc, days: Annotated[int, Query(ge=1, le=90)] = 7):
    """Open tasks due in the next `days` days (overdue included) and pending reminders in that window."""
    now = svc.tasks.clock()
    today = now.date()
    tasks = svc.tasks.list(TaskFilter(status=[TaskStatus.PENDING, TaskStatus.IN_PROGRESS],
                                      due_to=today + timedelta(days=days), include_undated=False))  # fmt: skip
    rems = svc.reminders.list(upcoming_only=True, until=now + timedelta(days=days))
    return Upcoming(tasks=tasks, reminders=rems, window_days=days)
