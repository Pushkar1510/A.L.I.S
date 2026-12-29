"""LLM client abstraction and the Ollama implementation.

The rest of the app depends only on `LLMClient`, so the model/backend can be swapped
without touching routes or conversation logic.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base error for LLM backend failures."""


class LLMUnavailableError(LLMError):
    """Backend could not be reached."""


class LLMModelNotFoundError(LLMError):
    """Configured model is not available on the backend."""


class LLMTimeoutError(LLMError):
    """Backend did not respond in time."""


class LLMInvalidResponseError(LLMError):
    """Backend returned something we cannot use."""


class LLMClient(Protocol):
    model: str

    async def chat(self, messages: list[dict[str, str]]) -> str:
        """Send chat messages and return the raw assistant text."""
        ...

    async def aclose(self) -> None: ...


class OllamaClient:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self.model = settings.ollama_model
        self._settings = settings
        timeout = httpx.Timeout(settings.ollama_request_timeout, connect=settings.ollama_connect_timeout)
        self._client = http_client or httpx.AsyncClient(base_url=settings.ollama_host, timeout=timeout)

    async def chat(self, messages: list[dict[str, str]]) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self._settings.ollama_think,
            "keep_alive": self._settings.ollama_keep_alive,
            "options": {"temperature": self._settings.ollama_temperature},
        }
        try:
            resp = await self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("The model took too long to respond.") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError("Could not connect to Ollama.") from exc

        if resp.status_code == 404:
            raise LLMModelNotFoundError(f"Model '{self.model}' is not available in Ollama.")
        if resp.status_code >= 400:
            logger.warning("Ollama error %s: %s", resp.status_code, resp.text[:500])
            raise LLMUnavailableError(f"Ollama returned HTTP {resp.status_code}.")

        try:
            data = resp.json()
            content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMInvalidResponseError("Malformed response from Ollama.") from exc
        if not isinstance(content, str):
            raise LLMInvalidResponseError("Response content is not text.")
        return content

    async def aclose(self) -> None:
        await self._client.aclose()
