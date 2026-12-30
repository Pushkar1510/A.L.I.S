"""Phase 5 REST API: upcoming, missed, status, deliveries, snooze, dismiss, scheduler health."""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

from .conftest import NOW, ScriptedLLM
from .test_scheduler import Clock, FakeNotifier


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def notifier():
    return FakeNotifier()


@pytest.fixture
def client(clock, notifier):
    app = create_app(llm=ScriptedLLM(), clock=clock, notifier=notifier, scheduler_enabled=True)
    with TestClient(app) as c:
        c.cycle = lambda: c.portal.call(app.state.scheduler.run_once)
        yield c


def new(c, title="Check the deployment", at="2026-12-29T10:30:00", **kw):
    r = c.post("/api/reminders", json={"title": title, "scheduled_at": at, **kw})
    assert r.status_code == 201, r.text
    return r.json()["reminder"]


def test_create_is_not_reported_delivered(client):
    r = client.post("/api/reminders", json={"title": "X", "scheduled_at": "2026-12-29T10:30:00"}).json()
    assert r["delivered"] is False and r["reminder"]["status"] == "pending"
    assert r["reminder"]["next_attempt_at"].startswith("2026-12-29T05:00") and r["reminder"]["attempts"] == 0


def test_delivery_status_and_history(client, clock, notifier):
    rid = new(client)["id"]
    s = client.get(f"/api/reminders/{rid}/status").json()
    assert s["status"] == "pending" and s["last_delivery"] is None and s["scheduler_running"] is True
    clock.advance(minutes=30)
    client.cycle()
    s = client.get(f"/api/reminders/{rid}/status").json()
    assert s["status"] == "delivered" and s["delivered_at"] and s["last_delivery"]["outcome"] == "delivered"
    hist = client.get(f"/api/reminders/{rid}/deliveries").json()
    assert [(h["attempt"], h["outcome"]) for h in hist] == [(1, "delivered")] and hist[0]["notification_id"]
    assert len(notifier.sent) == 1


def test_failed_delivery_visible_in_api(client, clock, notifier):
    notifier.outcomes = [False]
    rid = new(client)["id"]
    clock.advance(minutes=30)
    client.cycle()
    s = client.get(f"/api/reminders/{rid}/status").json()
    assert s["status"] == "pending" and s["attempts"] == 1 and s["last_error"] == "server said no"
    assert s["last_delivery"]["outcome"] == "failed" and s["delivered_at"] is None
    assert client.get("/api/scheduler/health").json()["reminders_by_status"] == {"pending": 1}


def test_upcoming_and_missed(client, clock):
    a = new(client, "Soon")["id"]
    b = new(client, "Later", at="2026-12-29T18:00:00")["id"]
    assert [r["id"] for r in client.get("/api/reminders/upcoming").json()] == [a, b]
    clock.advance(hours=3)  # "Soon" is now 2.5 h late, beyond the 120-minute window
    client.cycle()
    assert [r["id"] for r in client.get("/api/reminders/missed").json()] == [a]
    assert [r["id"] for r in client.get("/api/reminders/upcoming").json()] == [b]
    assert client.get(f"/api/reminders/{a}/deliveries").json()[0]["outcome"] == "missed"


def test_snooze_endpoint(client, clock, notifier):
    rid = new(client)["id"]
    clock.advance(minutes=30)
    client.cycle()
    r = client.post(f"/api/reminders/{rid}/snooze", json={"minutes": 15})
    assert r.status_code == 200 and r.json()["operation_id"]
    rem = r.json()["reminder"]
    assert rem["status"] == "pending" and rem["scheduled_local"].startswith("2026-12-29T10:45")
    assert rem["original_scheduled_at"].startswith("2026-12-29T05:00")
    clock.advance(minutes=15)
    client.cycle()
    assert len(notifier.sent) == 2


@pytest.mark.parametrize("body", [{"minutes": 0}, {"minutes": -1}, {"minutes": 10081}, {}, {"minutes": 5, "x": 1}])
def test_snooze_validation(client, body):
    rid = new(client)["id"]
    assert client.post(f"/api/reminders/{rid}/snooze", json=body).status_code == 422


def test_snooze_and_dismiss_conflicts(client, clock):
    rid = new(client)["id"]
    assert client.post(f"/api/reminders/{rid}/dismiss").status_code == 422  # hasn't gone off yet
    client.post(f"/api/reminders/{rid}/cancel")
    assert client.post(f"/api/reminders/{rid}/snooze", json={"minutes": 5}).status_code == 409
    assert client.post("/api/reminders/9999/snooze", json={"minutes": 5}).status_code == 404
    assert client.post("/api/reminders/9999/dismiss").status_code == 404
    assert client.get("/api/reminders/9999/status").status_code == 404


def test_dismiss_and_undo(client, clock):
    rid = new(client)["id"]
    clock.advance(minutes=30)
    client.cycle()
    r = client.post(f"/api/reminders/{rid}/dismiss")
    assert r.status_code == 200 and r.json()["reminder"]["status"] == "dismissed"
    assert client.post(f"/api/reminders/{rid}/dismiss").status_code == 409
    assert client.post(f"/api/operations/{r.json()['operation_id']}/undo").status_code == 200
    assert client.get(f"/api/reminders/{rid}").json()["status"] == "delivered"


@pytest.mark.parametrize("status", ["delivered", "delivering", "dismissed", "missed", "failed", "triggered"])
def test_delivery_state_cannot_be_set_by_hand(client, status):
    rid = new(client)["id"]
    r = client.patch(f"/api/reminders/{rid}", json={"status": status})
    assert r.status_code == 422 and r.json()["status"] == "error"


def test_scheduler_health(client):
    h = client.get("/api/scheduler/health").json()
    assert h["enabled"] and h["running"] and h["notifier"] == {"name": "fake", "available": True, "reason": None}
    assert h["config"]["max_attempts"] == 5 and h["database_ok"]


def test_scheduler_health_when_disabled():
    with TestClient(create_app(llm=ScriptedLLM(), clock=Clock())) as c:  # tests default: disabled
        h = c.get("/api/scheduler/health").json()
        assert h["enabled"] is False and h["running"] is False
        assert c.app.state.scheduler is None


def test_shutdown_stops_scheduler(clock):
    app = create_app(llm=ScriptedLLM(), clock=clock, notifier=FakeNotifier(), scheduler_enabled=True)
    with TestClient(app):
        sched = app.state.scheduler
        assert sched.running
    assert not sched.running
