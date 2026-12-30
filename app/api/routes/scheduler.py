"""Scheduler health: is it running, can it notify, what is queued."""

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/scheduler", tags=["scheduler"])


@router.get("/health")
def scheduler_health(request: Request) -> dict:
    sched = request.app.state.scheduler
    if sched is None:
        return {
            "enabled": False,
            "running": False,
            "detail": "The reminder scheduler is disabled (ALIS_SCHEDULER_ENABLED=false); reminders are stored but not delivered.",
        }
    return sched.health()
