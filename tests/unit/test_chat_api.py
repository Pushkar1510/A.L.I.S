import pytest
from fastapi.testclient import TestClient

from app.agent.llm import LLMInvalidResponseError, LLMModelNotFoundError, LLMTimeoutError, LLMUnavailableError
from app.core.prompts import ALIS_SYSTEM_PROMPT
from app.main import create_app


class FakeLLM:
    model = "fake-model"

    def __init__(self, reply="Hello. How can I help?", exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    async def chat(self, messages):
        self.calls.append(messages)
        if self.exc:
            raise self.exc
        return self.reply

    async def aclose(self):
        pass


def client_for(llm):
    return TestClient(create_app(llm=llm))


def test_success():
    llm = FakeLLM()
    with client_for(llm) as c:
        r = c.post("/api/chat", json={"message": "Hello ALIS"})
    assert r.status_code == 200
    body = r.json()
    # Phase 1 contract preserved; Phase 2 adds conversation_id, intent and proposal.
    assert {k: body[k] for k in ("reply", "model", "status")} == {
        "reply": "Hello. How can I help?",
        "model": "fake-model",
        "status": "success",
    }
    assert body["intent"] == "general_conversation"
    assert body["proposal"] is None
    assert body["conversation_id"]


def test_invalid_conversation_id_rejected():
    with client_for(FakeLLM()) as c:
        r = c.post("/api/chat", json={"message": "hi", "conversation_id": "../etc"})
    assert r.status_code == 422


def test_system_prompt_included_in_every_new_conversation():
    llm = FakeLLM()
    with client_for(llm) as c:
        c.post("/api/chat", json={"message": "one"})
        c.post("/api/chat", json={"message": "two"})
    assert len(llm.calls) == 2
    for call, text in zip(llm.calls, ["one", "two"]):
        assert call[0] == {"role": "system", "content": ALIS_SYSTEM_PROMPT}
        assert call[1] == {"role": "user", "content": text}
        assert len(call) == 2


@pytest.mark.parametrize("msg", ["", "   ", "\n\t"])
def test_empty_message_rejected(msg):
    llm = FakeLLM()
    with client_for(llm) as c:
        r = c.post("/api/chat", json={"message": msg})
    assert r.status_code == 422
    assert llm.calls == []


def test_missing_message_rejected():
    with client_for(FakeLLM()) as c:
        assert c.post("/api/chat", json={}).status_code == 422


@pytest.mark.parametrize(
    "exc,code",
    [
        (LLMUnavailableError("down"), 503),
        (LLMModelNotFoundError("missing"), 503),
        (LLMTimeoutError("slow"), 504),
        (LLMInvalidResponseError("bad"), 502),
    ],
)
def test_backend_errors_mapped(exc, code):
    with client_for(FakeLLM(exc=exc)) as c:
        r = c.post("/api/chat", json={"message": "hi"})
    assert r.status_code == code
    assert r.json()["status"] == "error"


def test_empty_model_reply_is_invalid():
    with client_for(FakeLLM(reply="<think>x</think>  ")) as c:
        r = c.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 502


def test_root_redirects_to_docs():
    from fastapi.testclient import TestClient

    from app.main import create_app

    from .conftest import ScriptedLLM

    with TestClient(create_app(llm=ScriptedLLM())) as c:
        r = c.get("/", follow_redirects=False)
        assert r.status_code == 307 and r.headers["location"] == "/docs"
        assert c.get("/").status_code == 200  # /docs page
