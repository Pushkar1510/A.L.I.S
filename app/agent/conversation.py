"""Conversation state. Every new conversation begins with the ALIS system prompt."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.core.prompts import ALIS_SYSTEM_PROMPT

Role = Literal["system", "user", "assistant"]


@dataclass
class Conversation:
    system_prompt: str = ALIS_SYSTEM_PROMPT
    messages: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.messages or self.messages[0].get("role") != "system":
            self.messages.insert(0, {"role": "system", "content": self.system_prompt})

    def add(self, role: Role, content: str) -> None:
        if role == "system":
            raise ValueError("System prompt is fixed at conversation start.")
        self.messages.append({"role": role, "content": content})

    def add_user(self, content: str) -> None:
        self.add("user", content)

    def add_assistant(self, content: str) -> None:
        self.add("assistant", content)

    def to_messages(self) -> list[dict[str, str]]:
        return [dict(m) for m in self.messages]
