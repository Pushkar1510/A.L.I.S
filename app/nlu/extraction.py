"""Model-based intent classification and title extraction.

The model is asked ONLY for an intent and a short title. It is never asked for dates or
times, and anything else it returns (including invented dates) is discarded by validation.
"""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from app.agent.llm import LLMClient, LLMError
from app.nlu.intents import Intent

logger = logging.getLogger(__name__)

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": [i.value for i in Intent]},
        "title": {"type": "string"},
        "target": {"type": "string"},
    },
    "required": ["intent", "title", "target"],
}

EXTRACTION_PROMPT = """\
You classify a message sent to an office assistant. Reply with JSON only.

"intent" must be one of:
- general_conversation: chat, questions, anything that is not one of the below
- create_task: a to-do item to track
- create_reminder: the user wants to be reminded of something at a time
- create_calendar_event: a meeting, call or appointment to put on a calendar
- draft_email: write or reply to an email
- summarize_email: summarise an email or thread
- query_calendar: asking what is on their calendar or whether they are free
- list_tasks: show tasks / what needs doing; get_task: details of one task
- update_task: change an existing task (deadline, priority, name); complete_task: mark one done
- cancel_task: cancel one; delete_task: delete one
- list_reminders: show reminders; update_reminder: change one; cancel_reminder: cancel one
- undo: reverse the last change

A reminder is not a calendar event. A deadline the user mentions is context, not the action.

"title": a short label for the task, reminder or event, at most 8 words, starting with a verb,
e.g. "Submit expense report", "Call the bank", "Team sync with Ana". For a reminder about a
deadline, describe what to finish, e.g. "Finish reviewing project report".
Never include dates or times in the title. Use "" if there is no new item.

"target": for requests about an EXISTING task or reminder, the user's own words naming it
(e.g. "report" for "mark the report task as done"). Otherwise "".
"""


class ModelExtraction(BaseModel):
    """What we accept from the model. Unknown fields (e.g. invented dates) are ignored."""

    model_config = ConfigDict(extra="ignore")

    intent: Intent
    title: str | None = None
    target: str | None = None

    @field_validator("title", "target")
    @classmethod
    def clean_title(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = " ".join(v.split()).strip(" .\"'")[:120]
        return v or None


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


async def extract(llm: LLMClient, message: str) -> ModelExtraction | None:
    try:
        raw = await llm.chat(
            [{"role": "system", "content": EXTRACTION_PROMPT}, {"role": "user", "content": message}],
            json_schema=EXTRACTION_SCHEMA,
        )
    except LLMError as exc:
        logger.warning("Intent extraction failed: %s", exc)
        return None
    try:
        return ModelExtraction.model_validate_json(_FENCE.sub("", raw.strip()))
    except ValidationError as exc:
        logger.warning("Model returned invalid extraction: %s", exc.errors()[:3])
        return None
