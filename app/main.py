"""ALIS FastAPI application."""

from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.agent.assistant import Assistant
from app.agent.llm import LLMClient, OllamaClient
from app.api.routes import chat, conversations, operations, reminders, tasks
from app.core.clock import Clock, system_clock
from app.core.config import get_settings
from app.db.session import Database, StorageError
from app.services.container import Services
from app.services.errors import ConflictError, InvalidOperationError, NotFoundError


def create_app(llm: LLMClient | None = None, clock: Clock | None = None, database: Database | None = None) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app_clock = clock or system_clock(settings.timezone)
        db = database or Database(settings.database_url, settings.database_echo)
        db.migrate()
        services = Services.build(
            db, app_clock, settings.timezone, pending_ttl=timedelta(minutes=settings.pending_ttl_minutes)
        )
        app.state.llm = llm or OllamaClient(settings)
        app.state.services = services
        app.state.assistant = Assistant(
            llm=app.state.llm,
            clock=app_clock,
            timezone=settings.timezone,
            services=services,
            history_messages=settings.chat_history_messages,
            max_direct_action_chars=settings.max_direct_action_chars,
        )
        yield
        await app.state.llm.aclose()
        if database is None:
            db.dispose()

    app = FastAPI(title=settings.app_name, version="0.4.0", lifespan=lifespan)

    def error(status: int, detail) -> JSONResponse:
        return JSONResponse(status_code=status, content={"status": "error", "detail": detail})

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return error(exc.status_code, exc.detail)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()]
        return error(422, errors)

    @app.exception_handler(NotFoundError)
    async def not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return error(404, str(exc))

    @app.exception_handler(ConflictError)
    async def conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return error(409, str(exc))

    @app.exception_handler(InvalidOperationError)
    async def invalid(_: Request, exc: InvalidOperationError) -> JSONResponse:
        return error(422, str(exc))

    @app.exception_handler(StorageError)
    async def storage(_: Request, exc: StorageError) -> JSONResponse:
        return error(503, str(exc))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(chat.router)
    app.include_router(tasks.router)
    app.include_router(reminders.router)
    app.include_router(conversations.router)
    app.include_router(operations.router)
    return app


app = create_app()
