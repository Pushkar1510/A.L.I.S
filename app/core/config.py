"""Application configuration, loaded from environment variables (prefix ALIS_) or a .env file."""

import os
from datetime import time
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALIS_", env_file=".env", extra="ignore")

    app_name: str = "ALIS"

    # LLM backend
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b"
    # Disable chain-of-thought for ordinary conversation (faster, and reasoning is never shown).
    ollama_think: bool = False
    ollama_temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    ollama_keep_alive: str = "10m"

    # Timeouts (seconds). Generation on CPU/iGPU can be slow; connect should fail fast.
    ollama_connect_timeout: float = Field(default=5.0, gt=0)
    ollama_request_timeout: float = Field(default=120.0, gt=0)

    max_message_length: int = Field(default=8000, gt=0)

    # User's timezone (IANA name). All relative dates are resolved in this zone.
    timezone: str = "Asia/Kolkata"

    # How long a proposal awaiting clarification stays answerable.
    pending_ttl_minutes: float = Field(default=15, gt=0)

    # Phase 8: approvals. How long a prepared action stays approvable, and actions that are never
    # allowed (e.g. ["email.*", "calendar.cancel_event"]). Configuration can only make policy stricter.
    approval_ttl_minutes: float = Field(default=15, gt=0, le=24 * 60)
    prohibited_actions: list[str] = []
    # Phase 8.2: how often overdue approvals are expired and final payloads redacted (seconds).
    approval_sweep_seconds: float = Field(default=300, gt=0, le=24 * 3600)

    # Phase 8.1: the only Host names (and Origin hosts) the local server answers, and the only
    # client addresses it serves. Anything else (e.g. a DNS-rebinding hostname) is refused.
    trusted_hosts: list[str] = ["127.0.0.1", "localhost", "[::1]"]
    trusted_clients: list[str] = ["127.0.0.1", "::1"]

    @field_validator("trusted_hosts", "trusted_clients")
    @classmethod
    def no_wildcards(cls, v: list[str]) -> list[str]:
        v = [h.strip().lower() for h in v if h.strip()]
        if not v or any(h in ("*", "0.0.0.0", "::") or "*" in h for h in v):
            raise ValueError("Wildcard hosts are not allowed; ALIS is local-only.")
        return v

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown timezone: {v}") from exc
        return v

    # Persistence. Default: SQLite file in <project>/data (git-ignored).
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'alis.db'}"
    database_echo: bool = False
    # Messages from the conversation included as context for ordinary chat.
    chat_history_messages: int = Field(default=10, ge=0, le=50)
    # Messages longer than this cannot change tasks/reminders without explicit confirmation
    # (pasted emails/documents are untrusted and must not trigger database operations).
    max_direct_action_chars: int = Field(default=400, gt=0)

    # Phase 5: reminder scheduler and desktop notifications (single local process only).
    scheduler_enabled: bool = True
    # A reminder that was never attempted and is at most this late (e.g. ALIS was off) is
    # delivered right after startup; an older one is marked "missed" and not shown.
    reminder_recovery_window_minutes: float = Field(default=120, ge=0)
    # First retry after a failed notification; doubles each attempt, capped below.
    reminder_retry_interval_seconds: float = Field(default=60, gt=0)
    reminder_retry_max_interval_seconds: float = Field(default=1800, gt=0)
    # After this many failed attempts the reminder becomes "failed" (visible in the API).
    reminder_max_attempts: int = Field(default=5, ge=1, le=50)
    # The scheduler re-reads the database at least this often, even without changes.
    scheduler_reconcile_seconds: float = Field(default=60, ge=1, le=3600)
    # A reminder stuck in "delivering" longer than this is treated as interrupted.
    reminder_claim_lease_seconds: float = Field(default=120, ge=10)
    notification_urgency: Literal["low", "normal", "critical"] = "normal"
    notification_timeout_seconds: float = Field(default=10, gt=0, le=60)

    # Phase 6: Google account + read-only Calendar. Secrets come only from the environment / .env
    # (git-ignored) or a client-secrets JSON file kept outside the repository.
    google_client_id: str | None = None
    google_client_secret: SecretStr | None = None
    google_client_secrets_file: Path | None = None  # the JSON downloaded from Google Cloud Console
    google_redirect_uri: str = "http://127.0.0.1:8000/api/accounts/google/callback"
    google_allowed_labels: list[str] = ["work"]  # personal accounts are not enabled yet
    google_http_timeout_seconds: float = Field(default=20, gt=0, le=120)
    # Where OAuth tokens are kept: GNOME Keyring (Secret Service), or a 0600 file in token_dir.
    token_store: Literal["auto", "keyring", "file"] = "auto"
    token_dir: Path = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "alis"
    # Availability ("when am I free?") is computed within these local working hours.
    calendar_workday_start: time = time(9, 0)
    calendar_workday_end: time = time(18, 0)
    calendar_upcoming_days: int = Field(default=7, ge=1, le=90)
    calendar_max_events: int = Field(default=250, ge=1, le=2500)  # across all pages of one query

    # Phase 7: read-only Gmail. Email content is fetched on request, never stored.
    gmail_max_results: int = Field(default=20, ge=1, le=100)  # per list/search request
    # Phase 9.1: really send approved emails through Gmail. Off by default: approved sends are then
    # simulated, even when the gmail_write permission is granted.
    gmail_send_enabled: bool = False
    gmail_briefing_scan: int = Field(default=40, ge=1, le=100)  # unread inbox messages examined
    gmail_briefing_section_limit: int = Field(default=5, ge=1, le=50)
    # Phase 10 unified briefing: missed or failed reminders from this many past days are shown.
    briefing_missed_reminder_days: int = Field(default=7, ge=1, le=90)
    # A meeting starting within this many minutes needs attention now.
    briefing_soon_minutes: int = Field(default=60, ge=1, le=24 * 60)
    # The model's briefing summary must arrive within this many seconds, or the template is used.
    briefing_summary_timeout_seconds: float = Field(default=90.0, gt=0, le=120)  # CPU-only: ~21 s warm, ~70 s cold
    # "Waiting for response": a conversation becomes overdue once you wrote this many days ago.
    gmail_waiting_days: int = Field(default=7, ge=1, le=60)
    # How far back sent mail is searched for unanswered conversations (never less than gmail_waiting_days).
    gmail_waiting_lookback_days: int = Field(default=30, ge=1, le=365)
    # At most this many sent messages are listed (newest first, across pages); their conversations are
    # examined. When more sent mail exists in the look-back, the waiting list is reported as incomplete.
    gmail_waiting_scan: int = Field(default=50, ge=1, le=200)
    gmail_action_scan: int = Field(default=25, ge=1, le=100)
    gmail_thread_max_messages: int = Field(default=50, ge=1, le=200)
    gmail_fetch_concurrency: int = Field(default=5, ge=1, le=10)
    # Names for people, used by chat ("emails from my manager"): {"manager": "name@company.com"}.
    # Without an entry ALIS asks who you mean instead of guessing.
    email_aliases: dict[str, str] = {}

    @field_validator("google_redirect_uri")
    @classmethod
    def loopback_redirect(cls, v: str) -> str:
        u = urlsplit(v)
        if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost", "::1") or not u.path.startswith("/"):
            raise ValueError("google_redirect_uri must be an http loopback URL (127.0.0.1); ALIS is local-only.")
        return v

    @field_validator("google_allowed_labels")
    @classmethod
    def known_labels(cls, v: list[str]) -> list[str]:
        bad = [x for x in v if x not in ("work", "personal")]
        if bad:
            raise ValueError(f"Unknown account labels: {bad}")
        return v

    @field_validator("token_dir")
    @classmethod
    def token_dir_outside_repo(cls, v: Path) -> Path:
        v = v.expanduser().resolve()
        if v == PROJECT_ROOT or PROJECT_ROOT in v.parents:
            raise ValueError("token_dir must be outside the repository.")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
