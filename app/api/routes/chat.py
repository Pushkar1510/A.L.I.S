"""POST /api/chat"""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from app.agent.assistant import Assistant
from app.agent.llm import (
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.core.config import get_settings
from app.nlu.intents import Intent
from app.nlu.proposals import ActionProposal

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=get_settings().max_message_length)
    conversation_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    # Optional client idempotency key: resubmitting the same request returns the first reply.
    request_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Message must not be empty.")
        return v


class ChatResponse(BaseModel):
    reply: str
    model: str
    status: Literal["success"] = "success"
    conversation_id: str
    intent: Intent
    proposal: ActionProposal | None = None
    data: dict[str, Any] | None = None  # e.g. the task/reminder list or record the reply describes
    operation_id: int | None = None  # set when the reply describes a committed change (undoable)
    duplicate: bool = False


def get_assistant(request: Request) -> Assistant:
    return request.app.state.assistant


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, assistant: Annotated[Assistant, Depends(get_assistant)]) -> ChatResponse:
    try:
        result = await assistant.handle(body.message, body.conversation_id, body.request_id)
    except LLMTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except (LLMModelNotFoundError, LLMUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMInvalidResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ChatResponse(
        reply=result.reply,
        model=assistant.llm.model,
        conversation_id=result.conversation_id,
        intent=result.intent,
        proposal=result.proposal,
        data=result.data,
        operation_id=result.operation_id,
        duplicate=result.meta.get("duplicate", False),
    )
