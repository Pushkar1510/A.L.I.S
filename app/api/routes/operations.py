"""Operation history and undo."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.routes.deps import gated, get_services
from app.security.policy import ActionType
from app.services.container import Services
from app.services.schemas import OperationOut

router = APIRouter(prefix="/api", tags=["operations"])
Svc = Annotated[Services, Depends(get_services)]


@router.get("/operations", response_model=list[OperationOut])
def list_operations(svc: Svc, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    return svc.tasks.operations(limit)


@router.post("/operations/{operation_id}/undo", response_model=OperationOut)
def undo_operation(operation_id: int, svc: Svc):
    """409 if already undone, superseded by a later change, or the record changed since."""
    return gated(svc, ActionType.OPERATION_UNDO, lambda: svc.tasks.undo(operation_id))


@router.post("/undo", response_model=OperationOut)
def undo_last(svc: Svc):
    """Undo the most recent change made through the REST API or any conversation."""
    return gated(svc, ActionType.OPERATION_UNDO, lambda: svc.tasks.undo_last(None))
