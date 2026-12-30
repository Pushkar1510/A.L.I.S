"""Reminder API: CRUD, upcoming, missed, delivery status/history, snooze and dismiss.

Delivery is done by the scheduler (app/scheduler). `status` tells you what actually happened:
"delivered" means the desktop notification server accepted the notification.
"""

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel

from app.api.routes.deps import get_services
from app.db.models import ReminderStatus
from app.services.container import Services
from app.services.schemas import ReminderCreate, ReminderDeliveryOut, ReminderOut, ReminderUpdate, SnoozeRequest

router = APIRouter(prefix="/api/reminders", tags=["reminders"])
Svc = Annotated[Services, Depends(get_services)]


class ReminderChange(BaseModel):
    reminder: ReminderOut
    operation_id: int | None
    delivered: bool = False  # true only when the scheduler confirmed the notification


def _change(r) -> "ReminderChange":
    return ReminderChange(reminder=r.reminder, operation_id=r.operation_id, delivered=r.reminder.status == "delivered")


class ReminderStatusOut(BaseModel):
    id: int
    status: ReminderStatus
    scheduled_at: datetime
    original_scheduled_at: datetime | None
    next_attempt_at: datetime | None
    attempts: int
    last_error: str | None
    delivered_at: datetime | None
    dismissed_at: datetime | None
    last_delivery: ReminderDeliveryOut | None
    scheduler_running: bool


@router.get("", response_model=list[ReminderOut])
def list_reminders(
    svc: Svc,
    upcoming: bool = True,
    status: Annotated[list[ReminderStatus] | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
):
    return svc.reminders.list(upcoming_only=upcoming, status=status, limit=limit)


@router.get("/upcoming", response_model=list[ReminderOut])
def upcoming_reminders(svc: Svc, limit: Annotated[int, Query(ge=1, le=500)] = 100):
    """Pending reminders that have not reached their time yet."""
    return svc.reminders.list(upcoming_only=True, limit=limit)


@router.get("/missed", response_model=list[ReminderOut])
def missed_reminders(svc: Svc, limit: Annotated[int, Query(ge=1, le=500)] = 100):
    """Reminders never confirmed as shown: status "missed" (too late) or "failed" (notification errors)."""
    return svc.reminders.missed(limit=limit)


@router.post("", response_model=ReminderChange, status_code=201)
def create_reminder(body: ReminderCreate, svc: Svc, response: Response):
    r = svc.reminders.create(body)
    if not r.created:
        response.status_code = 200
    return _change(r)


@router.get("/{reminder_id}", response_model=ReminderOut)
def get_reminder(reminder_id: int, svc: Svc):
    return svc.reminders.get(reminder_id)


@router.get("/{reminder_id}/status", response_model=ReminderStatusOut)
def reminder_status(reminder_id: int, svc: Svc, request: Request):
    r = svc.reminders.get(reminder_id)
    history = svc.reminders.deliveries(reminder_id, limit=1)
    return ReminderStatusOut(
        **r.model_dump(include=set(ReminderStatusOut.model_fields) - {"last_delivery", "scheduler_running"}),
        last_delivery=history[0] if history else None,
        scheduler_running=bool(request.app.state.scheduler and request.app.state.scheduler.running),
    )


@router.get("/{reminder_id}/deliveries", response_model=list[ReminderDeliveryOut])
def reminder_deliveries(reminder_id: int, svc: Svc, limit: Annotated[int, Query(ge=1, le=500)] = 100):
    """Every delivery attempt (newest first): delivered, failed, interrupted or missed."""
    return svc.reminders.deliveries(reminder_id, limit=limit)


@router.post("/{reminder_id}/snooze", response_model=ReminderChange)
def snooze_reminder(reminder_id: int, body: SnoozeRequest, svc: Svc):
    return _change(svc.reminders.snooze(reminder_id, body.minutes))


@router.post("/{reminder_id}/dismiss", response_model=ReminderChange)
def dismiss_reminder(reminder_id: int, svc: Svc):
    return _change(svc.reminders.dismiss(reminder_id))


@router.patch("/{reminder_id}", response_model=ReminderChange)
def update_reminder(reminder_id: int, body: ReminderUpdate, svc: Svc):
    r = svc.reminders.update(reminder_id, body)
    return _change(r)


@router.post("/{reminder_id}/cancel", response_model=ReminderChange)
def cancel_reminder(reminder_id: int, svc: Svc):
    r = svc.reminders.cancel(reminder_id)
    return _change(r)


@router.delete("/{reminder_id}", response_model=ReminderChange)
def delete_reminder(reminder_id: int, svc: Svc):
    r = svc.reminders.delete(reminder_id)
    return _change(r)
