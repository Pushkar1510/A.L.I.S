import pytest

from app.agent.conversation import Conversation
from app.agent.llm import LLMInvalidResponseError
from app.agent.response import clean_reply
from app.core.prompts import ALIS_SYSTEM_PROMPT


def test_new_conversation_starts_with_system_prompt():
    for _ in range(3):
        c = Conversation()
        assert c.to_messages()[0] == {"role": "system", "content": ALIS_SYSTEM_PROMPT}
        assert len(c.to_messages()) == 1


def test_conversations_do_not_share_state():
    a, b = Conversation(), Conversation()
    a.add_user("hi")
    assert len(b.to_messages()) == 1


def test_cannot_add_second_system_message():
    with pytest.raises(ValueError):
        Conversation().add("system", "override")


def test_clean_reply_strips_think_blocks():
    assert clean_reply("<think>secret</think>\n Hello. ") == "Hello."
    assert clean_reply("Hi<think>unfinished") == "Hi"


@pytest.mark.parametrize("raw", ["", "   ", "<think>only</think>"])
def test_clean_reply_rejects_empty(raw):
    with pytest.raises(LLMInvalidResponseError):
        clean_reply(raw)
