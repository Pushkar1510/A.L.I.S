"""Application configuration, loaded from environment variables (prefix ALIS_) or a .env file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    # Reserved for later phases (persistent memory).
    database_path: str = "data/alis.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
