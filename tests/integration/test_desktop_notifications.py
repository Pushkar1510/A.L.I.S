"""Real GNOME smoke test: shows actual desktop notifications. Run from the desktop session:

    uv run pytest -m desktop -s

Skipped automatically when there is no D-Bus session bus or notify-send is missing.
"""

import asyncio
import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.scheduler.notifier import NotifySendNotifier

pytestmark = pytest.mark.desktop

_ok, _reason = NotifySendNotifier().availability()
if not _ok:
    pytestmark = [pytest.mark.desktop, pytest.mark.skip(reason=_reason)]


async def test_real_notification_is_accepted_by_server():
    r = await NotifySendNotifier().notify(
        "ALIS smoke test", "If you can read this, desktop notifications work.\n<b>not bold</b> & safe", "normal"
    )
    print("notify-send result:", r)
    assert r.ok, r.error
    assert r.notification_id and int(r.notification_id) > 0


def test_end_to_end_reminder_delivered_by_scheduler(monkeypatch):
    """API -> SQLite -> scheduler -> notify-send -> GNOME, with the real clock."""
    monkeypatch.setenv("ALIS_SCHEDULER_ENABLED", "true")
    get_settings.cache_clear()
    from tests.unit.conftest import ScriptedLLM

    with TestClient(create_app(llm=ScriptedLLM())) as c:
        when = (datetime.now(UTC) + timedelta(seconds=3)).isoformat()
        rid = c.post("/api/reminders", json={"title": "ALIS end-to-end reminder", "scheduled_at": when}).json()["reminder"]["id"]
        deadline = time.monotonic() + 20
        status = None
        while time.monotonic() < deadline:
            status = c.get(f"/api/reminders/{rid}/status").json()
            if status["status"] in ("delivered", "failed"):
                break
            time.sleep(0.25)
        print("status:", status)
        print("health:", c.get("/api/scheduler/health").json()["notifier"])
    assert status["status"] == "delivered", status
    assert status["last_delivery"]["outcome"] == "delivered" and status["last_delivery"]["notification_id"]
