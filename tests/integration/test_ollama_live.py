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


def test_live_task_and_reminder_management():
    """Real qwen3.5:4b + real SQLite (temporary): create, list, complete, remind, undo."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app.core.clock import fixed_clock

    clock = fixed_clock(datetime(2026, 12, 29, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata")))
    with TestClient(create_app(clock=clock)) as c:
        say = lambda m: c.post("/api/chat", json={"message": m, "conversation_id": "live"}).json()  # noqa: E731
        created = say("Add a task to finish the project report by Friday.")
        assert created["intent"] == "create_task" and created["proposal"]["status"] == "executed"
        task = c.get("/api/tasks").json()[0]
        assert task["due_date"] == "2027-01-01" and "report" in task["title"].lower()

        assert "report" in say("Show my pending tasks.")["reply"].lower()
        assert say("Mark the report task as completed.")["proposal"]["status"] == "executed"
        assert c.get(f"/api/tasks/{task['id']}").json()["status"] == "completed"

        rem = say("Remind me tomorrow at 9 AM to call Rahul.")
        assert rem["proposal"]["status"] == "executed"
        assert c.get("/api/reminders").json()[0]["scheduled_local"].startswith("2026-12-30T09:00:00+05:30")

        assert say("undo")["intent"] == "undo"
        assert c.get("/api/reminders").json() == []
