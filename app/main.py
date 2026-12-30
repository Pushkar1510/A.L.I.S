"""ALIS FastAPI application."""

from contextlib import asynccontextmanager
from datetime import timedelta

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.agent.assistant import Assistant
from app.agent.llm import LLMClient, OllamaClient
from app.api.routes import chat, conversations, operations, reminders, scheduler, tasks
from app.core.clock import Clock, system_clock
from app.core.config import get_settings
from app.db.session import Database, StorageError
from app.scheduler.notifier import Notifier, NotifySendNotifier
from app.scheduler.scheduler import ReminderScheduler, SchedulerConfig
from app.services.container import Services
from app.services.errors import ConflictError, InvalidOperationError, NotFoundError


def _notifications_ready(sched: ReminderScheduler | None):
    if sched is None:
        return False
    return lambda: sched.running and sched.notifier.availability()[0]


def create_app(
    llm: LLMClient | None = None, clock: Clock | None = None, database: Database | None = None,
    notifier: Notifier | None = None, scheduler_enabled: bool | None = None,
) -> FastAPI:  # fmt: skip
    settings = get_settings()
    run_scheduler = settings.scheduler_enabled if scheduler_enabled is None else scheduler_enabled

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
        app.state.scheduler = None
        if run_scheduler:
            sched = ReminderScheduler(
                db, app_clock, notifier or NotifySendNotifier(timeout=settings.notification_timeout_seconds),
                SchedulerConfig.from_settings(settings),
            )
            services.reminders.on_change = sched.wake
            await sched.start()
            app.state.scheduler = sched
        app.state.assistant = Assistant(
            llm=app.state.llm,
            clock=app_clock,
            timezone=settings.timezone,
            services=services,
            history_messages=settings.chat_history_messages,
            max_direct_action_chars=settings.max_direct_action_chars,
            notifications_active=_notifications_ready(app.state.scheduler),
        )
        try:
            yield
        finally:
            if app.state.scheduler is not None:
                services.reminders.on_change = None
                await app.state.scheduler.stop()
        await app.state.llm.aclose()
        if database is None:
            db.dispose()

    app = FastAPI(title=settings.app_name, version="0.5.0", lifespan=lifespan)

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
    app.include_router(scheduler.router)
    return app


app = create_app()
