"""Reminder CRUD. Stored reminders are not delivered: there is no notification system yet."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel

from app.api.routes.deps import get_services
from app.db.models import ReminderStatus
from app.services.container import Services
from app.services.schemas import ReminderCreate, ReminderOut, ReminderUpdate

router = APIRouter(prefix="/api/reminders", tags=["reminders"])
Svc = Annotated[Services, Depends(get_services)]


class ReminderChange(BaseModel):
    reminder: ReminderOut
    operation_id: int | None
    delivered: bool = False  # always false: delivery is not implemented


@router.get("", response_model=list[ReminderOut])
def list_reminders(
    svc: Svc,
    upcoming: bool = True,
    status: Annotated[list[ReminderStatus] | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
):
    return svc.reminders.list(upcoming_only=upcoming, status=status, limit=limit)


@router.post("", response_model=ReminderChange, status_code=201)
def create_reminder(body: ReminderCreate, svc: Svc, response: Response):
    r = svc.reminders.create(body)
    if not r.created:
        response.status_code = 200
    return ReminderChange(reminder=r.reminder, operation_id=r.operation_id)


@router.get("/{reminder_id}", response_model=ReminderOut)
def get_reminder(reminder_id: int, svc: Svc):
    return svc.reminders.get(reminder_id)


@router.patch("/{reminder_id}", response_model=ReminderChange)
def update_reminder(reminder_id: int, body: ReminderUpdate, svc: Svc):
    r = svc.reminders.update(reminder_id, body)
    return ReminderChange(reminder=r.reminder, operation_id=r.operation_id)


@router.post("/{reminder_id}/cancel", response_model=ReminderChange)
def cancel_reminder(reminder_id: int, svc: Svc):
    r = svc.reminders.cancel(reminder_id)
    return ReminderChange(reminder=r.reminder, operation_id=r.operation_id)


@router.delete("/{reminder_id}", response_model=ReminderChange)
def delete_reminder(reminder_id: int, svc: Svc):
    r = svc.reminders.delete(reminder_id)
    return ReminderChange(reminder=r.reminder, operation_id=r.operation_id)
