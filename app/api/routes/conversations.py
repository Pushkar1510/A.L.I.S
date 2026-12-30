"""Conversation history (read-only)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from app.api.routes.deps import get_services
from app.services.container import Services
from app.services.schemas import ConversationOut, MessageOut

router = APIRouter(prefix="/api/conversations", tags=["conversations"])
Svc = Annotated[Services, Depends(get_services)]
ConvId = Annotated[str, Path(max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


@router.get("", response_model=list[ConversationOut])
def list_conversations(svc: Svc, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    return svc.conversations.list(limit)


@router.get("/{conversation_id}", response_model=ConversationOut)
def get_conversation(conversation_id: ConvId, svc: Svc):
    return svc.conversations.get(conversation_id)


@router.get("/{conversation_id}/messages", response_model=list[MessageOut])
def get_messages(
    conversation_id: ConvId, svc: Svc,
    limit: Annotated[int, Query(ge=1, le=500)] = 200, before_id: int | None = None,
):  # fmt: skip
    return svc.conversations.messages(conversation_id, limit, before_id)
