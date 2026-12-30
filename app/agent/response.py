"""Post-processing and validation of raw model output."""

import re

from app.agent.llm import LLMInvalidResponseError

# Some models emit reasoning inline even with thinking disabled; never show it to the user.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


_ACTION_CLAIM = re.compile(
    r"\bI(?:'ve|\s+have)?\s+(?:just\s+|now\s+|already\s+|successfully\s+)?"
    r"(?:scheduled|booked|sent|created|set\s+up|set|added|cancell?ed|deleted|moved|emailed|invited|saved)\b"
    r"|\b(?:has|have)\s+been\s+(?:scheduled|booked|sent|created|added|set|saved)\b",
    re.IGNORECASE,
)

SAFE_NO_ACTION_REPLY = (
    "To be clear, I can't take actions yet, so nothing has been scheduled, sent or created. "
    "I'm happy to help you plan or draft it."
)


def claims_unconfirmed_action(text: str) -> bool:
    """True if a model reply claims to have performed an action. No tools exist yet, so any such claim is false."""
    return bool(_ACTION_CLAIM.search(text))


def clean_reply(raw: str) -> str:
    text = _THINK_BLOCK.sub("", raw)
    text = _UNCLOSED_THINK.sub("", text)
    text = text.strip()
    if not text:
        raise LLMInvalidResponseError("Model returned an empty reply.")
    return text
