"""ALIS FastAPI application."""

from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.agent.assistant import Assistant
from app.agent.state import PendingStore
from app.agent.llm import LLMClient, OllamaClient
from app.api.routes import chat
from app.core.clock import Clock, system_clock
from app.core.config import get_settings


def create_app(llm: LLMClient | None = None, clock: Clock | None = None) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.llm = llm or OllamaClient(settings)
        app.state.assistant = Assistant(
            llm=app.state.llm,
            clock=clock or system_clock(settings.timezone),
            timezone=settings.timezone,
            store=PendingStore(ttl=timedelta(minutes=settings.pending_ttl_minutes)),
        )
        yield
        await app.state.llm.aclose()

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"status": "error", "detail": exc.detail})

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(chat.router)
    return app


app = create_app()
