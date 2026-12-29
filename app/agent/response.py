"""Post-processing and validation of raw model output."""

import re

from app.agent.llm import LLMInvalidResponseError

# Some models emit reasoning inline even with thinking disabled; never show it to the user.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


def clean_reply(raw: str) -> str:
    text = _THINK_BLOCK.sub("", raw)
    text = _UNCLOSED_THINK.sub("", text)
    text = text.strip()
    if not text:
        raise LLMInvalidResponseError("Model returned an empty reply.")
    return text
