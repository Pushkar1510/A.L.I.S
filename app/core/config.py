"""Application configuration, loaded from environment variables (prefix ALIS_) or a .env file."""

from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, field_validator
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


@lru_cache
def get_settings() -> Settings:
    return Settings()
