"""ALIS FastAPI application."""

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager
from datetime import UTC, timedelta

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse

from app.agent.assistant import Assistant
from app.agent.llm import LLMClient, OllamaClient
from app.api.guard import LocalRequestGuard
import httpx

from app.api.routes import (
    accounts,
    approvals,
    briefing,
    calendar,
    chat,
    conversations,
    gmail,
    gmail_drafts,
    operations,
    reminders,
    scheduler,
    tasks,
)
from app.core.clock import Clock, system_clock
from app.core import logging_safety
from app.core.config import get_settings
from app.db.session import Database, StorageError
from app.integrations.google.connector import GoogleConnector
from app.integrations.google.errors import (
    AccountUnavailable,
    CalendarUnavailable,
    GoogleNotConfigured,
    OAuthFlowError,
    ReadOnlyViolation,
)
from app.integrations.google.tokens import TokenStore, make_token_store
from app.security.keys import ApprovalKeyError
from app.services.accounts import AccountService
from app.services.calendar import CalendarService
from app.services.gmail import GmailService
from app.scheduler.notifier import Notifier, NotifySendNotifier
from app.scheduler.scheduler import ReminderScheduler, SchedulerConfig
from app.services.container import Services
from app.services.errors import ConflictError, InvalidOperationError, NotFoundError, PermissionDenied


def _approvals_startup(ctl) -> None:
    """Never retry interrupted actions (they become outcome_unknown), then expire/redact. A key
    problem disables approvals only; the rest of ALIS starts normally."""
    try:
        ctl.recover()
        ctl.sweep()
    except ApprovalKeyError as exc:
        logging.getLogger("app.approvals").warning("Approvals disabled: %s", exc)


async def _sweep_forever(ctl, every: float) -> None:
    log = logging.getLogger("app.approvals")
    while True:
        await asyncio.sleep(every)
        try:
            await run_in_threadpool(ctl.sweep)
        except ApprovalKeyError as exc:
            log.warning("Approval sweep skipped: %s", exc)
        except Exception as exc:  # noqa: BLE001 - keep sweeping; logged by class only
            log.warning("Approval sweep failed (%s)", type(exc).__name__)


def _notifications_ready(sched: ReminderScheduler | None):
    if sched is None:
        return False
    return lambda: sched.running and sched.notifier.availability()[0]


def create_app(
    llm: LLMClient | None = None, clock: Clock | None = None, database: Database | None = None,
    notifier: Notifier | None = None, scheduler_enabled: bool | None = None,
    google_transport: httpx.AsyncBaseTransport | None = None, token_store: TokenStore | None = None,
) -> FastAPI:  # fmt: skip
    settings = get_settings()
    logging_safety.install()  # never log OAuth codes/states/tokens (e.g. in the access log)
    run_scheduler = settings.scheduler_enabled if scheduler_enabled is None else scheduler_enabled

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app_clock = clock or system_clock(settings.timezone)
        db = database or Database(settings.database_url, settings.database_echo)
        db.migrate()
        services = Services.build(
            db, app_clock, settings.timezone, pending_ttl=timedelta(minutes=settings.pending_ttl_minutes)
        )
        _approvals_startup(services.approvals)
        app.state.llm = llm or OllamaClient(settings)
        app.state.services = services
        app.state.scheduler = None
        # Phase 6: Google account + read-only calendar (tokens in the keyring or a 0600 file).
        google_http = httpx.AsyncClient(
            transport=google_transport, timeout=httpx.Timeout(settings.google_http_timeout_seconds, connect=10.0),
            follow_redirects=False,
        )  # fmt: skip
        google = GoogleConnector(
            settings, AccountService(db, app_clock), token_store or make_token_store(settings.token_store, settings.token_dir),
            google_http, app_clock,
        )  # fmt: skip
        app.state.google = google
        app.state.calendar = CalendarService(google, app_clock, settings.timezone, settings)
        app.state.gmail = GmailService(google, app_clock, settings.timezone, settings)  # Phase 7: read-only
        # Phase 10: the unified daily briefing (read-only: tasks, reminders, calendar, work Gmail).
        from app.services.briefing import BriefingService

        app.state.briefing = BriefingService(services.tasks, services.reminders, app_clock, settings,
                                             app.state.calendar, app.state.gmail)  # fmt: skip
        from app.services.briefing_summary import BriefingSummarizer

        app.state.briefing_summary = BriefingSummarizer(app.state.llm, settings)  # the existing model client
        # Phase 9.1: drafts, and (only if enabled) real sending of approved emails.
        from app.integrations.google.gmail_write import GmailWriteAPI
        from app.security.policy import ActionType
        from app.services.gmail_drafts import DraftService
        from app.services.gmail_send import GmailSendExecutor

        gmail_write = GmailWriteAPI(google_http)
        app.state.drafts = DraftService(google, gmail_write, services.approvals, settings.gmail_send_enabled)
        if settings.gmail_send_enabled:
            # One executor (one send path) for new emails, replies, reply-all and forwards (Phase 9.2).
            sender = GmailSendExecutor(google, gmail_write, asyncio.get_running_loop(),
                                       timeout=6 * settings.google_http_timeout_seconds + 30,
                                       clock=lambda: app_clock().astimezone(UTC), drafts=app.state.drafts,
                                       approvals=services.approvals)  # fmt: skip
            for action in (ActionType.EMAIL_SEND, ActionType.EMAIL_REPLY, ActionType.EMAIL_REPLY_ALL, ActionType.EMAIL_FORWARD):
                services.approvals.install_executor(action, sender)
        sweeper = asyncio.create_task(_sweep_forever(services.approvals, settings.approval_sweep_seconds))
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
            calendar=app.state.calendar,
            gmail=app.state.gmail,
            drafts=app.state.drafts,
            briefing=app.state.briefing,
            briefing_summary=app.state.briefing_summary,
        )
        try:
            yield
        finally:
            sweeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sweeper
            if app.state.scheduler is not None:
                services.reminders.on_change = None
                await app.state.scheduler.stop()
        await app.state.llm.aclose()
        await google_http.aclose()
        if database is None:
            db.dispose()

    app = FastAPI(title=settings.app_name, version="0.8.2", lifespan=lifespan)
    # Phase 8.1: Host (DNS rebinding), client address and cross-site checks before any route.
    app.add_middleware(LocalRequestGuard, trusted_hosts=settings.trusted_hosts, trusted_clients=settings.trusted_clients)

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

    @app.exception_handler(ApprovalKeyError)
    async def approval_key(_: Request, exc: ApprovalKeyError) -> JSONResponse:
        return error(503, f"Approvals are unavailable: {exc}")

    @app.exception_handler(PermissionDenied)
    async def denied(_: Request, exc: PermissionDenied) -> JSONResponse:
        return error(403, str(exc))

    @app.exception_handler(GoogleNotConfigured)
    async def google_not_configured(_: Request, exc: GoogleNotConfigured) -> JSONResponse:
        return error(503, str(exc))

    @app.exception_handler(OAuthFlowError)
    async def oauth_failed(_: Request, exc: OAuthFlowError) -> JSONResponse:
        return error(400, {"code": exc.code, "message": str(exc)})

    @app.exception_handler(AccountUnavailable)
    async def account_unavailable(_: Request, exc: AccountUnavailable) -> JSONResponse:
        return error(404 if exc.not_found else 409, {"message": str(exc), "account_status": exc.status})

    @app.exception_handler(CalendarUnavailable)
    async def calendar_unavailable(_: Request, exc: CalendarUnavailable) -> JSONResponse:
        return error(502, {"message": str(exc), "reason": exc.reason, "retrieved": False})

    @app.exception_handler(ReadOnlyViolation)
    async def read_only(_: Request, exc: ReadOnlyViolation) -> JSONResponse:
        return error(403, str(exc))

    @app.exception_handler(StorageError)
    async def storage(_: Request, exc: StorageError) -> JSONResponse:
        return error(503, str(exc))

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(chat.router)
    app.include_router(tasks.router)
    app.include_router(reminders.router)
    app.include_router(conversations.router)
    app.include_router(operations.router)
    app.include_router(scheduler.router)
    app.include_router(accounts.router)
    app.include_router(calendar.router)
    app.include_router(gmail.router)
    app.include_router(briefing.router)
    app.include_router(gmail_drafts.router)
    app.include_router(approvals.router)
    app.include_router(approvals.page_router)
    return app


app = create_app()
