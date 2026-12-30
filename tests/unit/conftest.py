import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

KOLKATA = ZoneInfo("Asia/Kolkata")
# Tuesday, 29 December 2026, 10:00 IST
NOW = datetime(2026, 12, 29, 10, 0, tzinfo=KOLKATA)


class ScriptedLLM:
    """Fake LLM: returns `extraction` for structured (JSON-schema) calls, `reply` otherwise."""

    model = "fake-model"

    def __init__(self, extraction: dict | str | None = None, reply: str = "Hello. How can I help?", exc=None):
        self.extraction = extraction
        self.reply = reply
        self.exc = exc
        self.calls: list[tuple[list[dict], dict | None]] = []

    async def chat(self, messages, *, json_schema=None):
        self.calls.append((messages, json_schema))
        if self.exc:
            raise self.exc
        if json_schema is not None:
            if self.extraction is None:
                return json.dumps({"intent": "general_conversation", "title": ""})
            return self.extraction if isinstance(self.extraction, str) else json.dumps(self.extraction)
        return self.reply

    @property
    def chat_calls(self):
        return [m for m, s in self.calls if s is None]

    async def aclose(self):
        pass


@pytest.fixture
def now():
    return NOW
