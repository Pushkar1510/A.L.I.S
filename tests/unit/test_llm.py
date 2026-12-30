import httpx
import pytest

from app.agent.llm import (
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaClient,
)
from app.core.config import Settings


def make_client(handler) -> OllamaClient:
    settings = Settings()
    http = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return OllamaClient(settings, http_client=http)


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]


async def test_success_sends_expected_payload():
    seen = {}

    def handler(req: httpx.Request):
        import json

        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Hello."}})

    client = make_client(handler)
    assert await client.chat(MSGS) == "Hello."
    assert seen["model"] == client.model
    assert seen["think"] is False
    assert seen["stream"] is False
    assert seen["messages"] == MSGS


async def test_unavailable():
    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMUnavailableError):
        await make_client(handler).chat(MSGS)


async def test_timeout():
    def handler(req):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMTimeoutError):
        await make_client(handler).chat(MSGS)


async def test_model_not_found():
    with pytest.raises(LLMModelNotFoundError):
        await make_client(lambda r: httpx.Response(404, json={"error": "model not found"})).chat(MSGS)


async def test_server_error():
    with pytest.raises(LLMUnavailableError):
        await make_client(lambda r: httpx.Response(500, text="boom")).chat(MSGS)


@pytest.mark.parametrize(
    "resp",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"nope": 1}),
        httpx.Response(200, json={"message": {"content": 42}}),
    ],
)
async def test_invalid_response(resp):
    with pytest.raises(LLMInvalidResponseError):
        await make_client(lambda r: resp).chat(MSGS)


async def test_model_without_thinking_support_retries_without_flag():
    import json

    bodies = []

    def handler(req: httpx.Request):
        body = json.loads(req.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": '"some-model" does not support thinking'})
        return httpx.Response(200, json={"message": {"content": "Hi."}})

    client = make_client(handler)
    assert await client.chat(MSGS) == "Hi."
    assert await client.chat(MSGS) == "Hi."
    assert ["think" in b for b in bodies] == [True, False, False]  # learned after the first refusal


async def test_other_400_errors_not_retried():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(400, json={"error": "invalid format"})

    with pytest.raises(LLMUnavailableError):
        await make_client(handler).chat(MSGS)
    assert len(calls) == 1
