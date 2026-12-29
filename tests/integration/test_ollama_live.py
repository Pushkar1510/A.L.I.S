"""Requires a running Ollama with the configured model. Run: pytest -m integration"""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

pytestmark = pytest.mark.integration


def test_live_chat():
    with TestClient(create_app()) as c:
        r = c.post("/api/chat", json={"message": "Hello ALIS. Reply in one short sentence."})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "success"
    assert body["reply"].strip()
    assert "<think>" not in body["reply"]
