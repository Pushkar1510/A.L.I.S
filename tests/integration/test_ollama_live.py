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


def test_live_deadline_reminder_dates_are_deterministic():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.core.clock import fixed_clock

    clock = fixed_clock(datetime(2026, 12, 29, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata")))
    with TestClient(create_app(clock=clock)) as c:
        r = c.post("/api/chat", json={"message": "My project report is due Friday at 5 PM. Remind me one day before."})
    assert r.status_code == 200, r.text
    p = r.json()["proposal"]
    assert p["intent"] == "create_reminder"
    assert p["due_date"] == "2026-12-31"
    assert p["due_time"] is None
    assert p["status"] == "awaiting_clarification"
    assert p["missing_fields"] == ["due_time"]
