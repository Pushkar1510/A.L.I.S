"""POST /api/chat"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from app.agent.conversation import Conversation
from app.agent.llm import (
    LLMClient,
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.agent.response import clean_reply
from app.core.config import get_settings

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=get_settings().max_message_length)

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


def get_llm(request: Request) -> LLMClient:
    return request.app.state.llm


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, llm: Annotated[LLMClient, Depends(get_llm)]) -> ChatResponse:
    # Phase 1: stateless; each request is a fresh conversation.
    conversation = Conversation()
    conversation.add_user(body.message)
    try:
        raw = await llm.chat(conversation.to_messages())
        reply = clean_reply(raw)
    except LLMTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except LLMModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMInvalidResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ChatResponse(reply=reply, model=llm.model)
