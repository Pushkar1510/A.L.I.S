"""REST API: tasks, reminders, conversations, upcoming, undo, error mapping."""

import pytest
from fastapi.testclient import TestClient

from app.core.clock import fixed_clock
from app.main import create_app

from .conftest import NOW, ScriptedLLM



def approve_and_run(client, approval):
    aid = approval["id"]
    r = client.post(f"/api/approvals/{aid}/approve", json={"payload_hash": approval["payload_hash"], "confirm": True})
    assert r.status_code == 200 and r.json()["status"] == "approved", r.text
    r = client.post(f"/api/approvals/{aid}/execute", json={"confirm": True})
    assert r.status_code == 200 and r.json()["status"] == "executed", r.text
    return r.json()

@pytest.fixture
def client():
    with TestClient(create_app(llm=ScriptedLLM(), clock=fixed_clock(NOW))) as c:
        yield c


def new_task(c, **kw):
    body = {"title": "Write report", **kw}
    r = c.post("/api/tasks", json=body)
    assert r.status_code == 201, r.text
    return r.json()


# ------------------------------------------------------------------ tasks


def test_task_crud_lifecycle(client):
    created = new_task(client, due_date="2027-01-01", due_time="17:00", priority="high")
    tid = created["task"]["id"]
    assert created["operation_id"] and created["task"]["due_at"].startswith("2027-01-01T11:30")

    assert client.get(f"/api/tasks/{tid}").json()["title"] == "Write report"
    r = client.patch(f"/api/tasks/{tid}", json={"title": "Write final report", "due_date": "2027-01-04"})
    assert r.status_code == 200 and r.json()["task"]["due_date"] == "2027-01-04"
    r = client.put(f"/api/tasks/{tid}/priority", json={"priority": "urgent"})
    assert r.json()["task"]["priority"] == "urgent"
    r = client.post(f"/api/tasks/{tid}/complete")
    assert r.json()["task"]["status"] == "completed" and r.json()["task"]["completed_at"]
    assert client.post(f"/api/tasks/{tid}/complete").status_code == 409
    # Phase 8: deleting needs an explicit approval; the DELETE only prepares it.
    prep = client.delete(f"/api/tasks/{tid}")
    assert prep.status_code == 202 and prep.json()["status"] == "pending"
    assert client.get(f"/api/tasks/{tid}").status_code == 200  # nothing deleted yet
    approve_and_run(client, prep.json())
    r = client.get(f"/api/tasks/{tid}")
    assert r.status_code == 404 and r.json()["status"] == "error"


def test_task_cancel(client):
    tid = new_task(client)["task"]["id"]
    assert client.post(f"/api/tasks/{tid}/cancel").json()["task"]["status"] == "cancelled"


def test_task_filters(client):
    new_task(client, title="A", priority="urgent", due_date="2026-12-31")
    new_task(client, title="B", due_date="2027-02-01")
    new_task(client, title="C")
    q = lambda params: [t["title"] for t in client.get("/api/tasks", params=params).json()]  # noqa: E731
    assert q({"priority": "urgent"}) == ["A"]
    assert q({"due_to": "2027-01-03", "include_undated": "false"}) == ["A"]
    assert q({"status": ["pending", "in_progress"]}) == ["A", "B", "C"]
    assert q({"q": "B"}) == ["B"]


@pytest.mark.parametrize(
    "body",
    [
        {"title": ""},
        {"title": "x", "priority": "extreme"},
        {"title": "x", "due_time": "09:00"},
        {"title": "x", "due_date": "2027-02-31"},
        {"title": "x", "timezone": "Not/AZone"},
        {"title": "x", "unexpected": "field"},
        {"title": "x", "status": "completed"},
    ],
)
def test_task_validation_422(client, body):
    r = client.post("/api/tasks", json=body)
    assert r.status_code == 422 and r.json()["status"] == "error"


def test_task_idempotent_create(client):
    a = client.post("/api/tasks", json={"title": "Once", "request_id": "abc-1"})
    b = client.post("/api/tasks", json={"title": "Once", "request_id": "abc-1"})
    assert (a.status_code, b.status_code) == (201, 200)
    assert a.json()["task"]["id"] == b.json()["task"]["id"]
    assert len(client.get("/api/tasks").json()) == 1


def test_patch_empty_body_422(client):
    tid = new_task(client)["task"]["id"]
    assert client.patch(f"/api/tasks/{tid}", json={}).status_code == 422


def test_unknown_task_404(client):
    assert client.get("/api/tasks/9999").status_code == 404
    assert client.patch("/api/tasks/9999", json={"title": "x"}).status_code == 404


# ------------------------------------------------------------------ reminders


def test_reminder_crud(client):
    tid = new_task(client)["task"]["id"]
    r = client.post("/api/reminders", json={"title": "Call Rahul", "scheduled_at": "2026-12-30T09:00:00", "task_id": tid})
    assert r.status_code == 201, r.text
    body = r.json()
    rid = body["reminder"]["id"]
    assert body["delivered"] is False
    assert body["reminder"]["scheduled_at"].startswith("2026-12-30T03:30:00")
    assert body["reminder"]["scheduled_local"].startswith("2026-12-30T09:00:00+05:30")

    r = client.patch(f"/api/reminders/{rid}", json={"scheduled_at": "2026-12-30T10:00:00+05:30"})
    assert r.json()["reminder"]["scheduled_local"].startswith("2026-12-30T10:00")
    assert [x["id"] for x in client.get("/api/reminders").json()] == [rid]
    assert client.post(f"/api/reminders/{rid}/cancel").json()["reminder"]["status"] == "cancelled"
    assert client.get("/api/reminders").json() == []
    assert len(client.get("/api/reminders", params={"upcoming": "false"}).json()) == 1
    prep = client.delete(f"/api/reminders/{rid}")
    assert prep.status_code == 202 and prep.json()["status"] == "pending"
    assert client.get(f"/api/reminders/{rid}").status_code == 200  # nothing deleted yet
    approve_and_run(client, prep.json())
    assert client.get(f"/api/reminders/{rid}").status_code == 404


def test_past_reminder_422(client):
    r = client.post("/api/reminders", json={"title": "late", "scheduled_at": "2026-12-29T09:00:00"})
    assert r.status_code == 422 and "past" in r.json()["detail"]


def test_reminder_bad_task_422(client):
    r = client.post("/api/reminders", json={"title": "x", "scheduled_at": "2027-01-01T09:00:00", "task_id": 42})
    assert r.status_code == 422


def test_reminder_cannot_be_set_triggered(client):
    rid = client.post("/api/reminders", json={"title": "x", "scheduled_at": "2027-01-01T09:00:00"}).json()["reminder"]["id"]
    assert client.patch(f"/api/reminders/{rid}", json={"status": "triggered"}).status_code == 422


# ------------------------------------------------------------------ upcoming / conversations / undo


def test_upcoming(client):
    new_task(client, title="Soon", due_date="2027-01-01")
    new_task(client, title="Far", due_date="2027-03-01")
    new_task(client, title="Undated")
    client.post("/api/reminders", json={"title": "Near", "scheduled_at": "2026-12-31T09:00:00"})
    client.post("/api/reminders", json={"title": "Far", "scheduled_at": "2027-06-01T09:00:00"})
    body = client.get("/api/upcoming", params={"days": 7}).json()
    assert [t["title"] for t in body["tasks"]] == ["Soon"]
    assert [r["title"] for r in body["reminders"]] == ["Near"]


def test_conversation_history_endpoints(client):
    r = client.post("/api/chat", json={"message": "Add a task to water the plants", "conversation_id": "conv-1"})
    assert r.status_code == 200 and r.json()["intent"] == "create_task" and r.json()["operation_id"]
    msgs = client.get("/api/conversations/conv-1/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["intent"] == "create_task"
    assert client.get("/api/conversations/conv-1").json()["title"] == "Add a task to water the plants"
    assert [c["id"] for c in client.get("/api/conversations").json()] == ["conv-1"]
    assert client.get("/api/conversations/unknown-id").status_code == 404
    assert client.get("/api/conversations/bad%20id/messages").status_code == 422


def test_undo_endpoints(client):
    tid = new_task(client)["task"]["id"]
    upd = client.patch(f"/api/tasks/{tid}", json={"title": "Changed"}).json()
    r = client.post(f"/api/operations/{upd['operation_id']}/undo")
    assert r.status_code == 200 and r.json()["undone_at"]
    assert client.get(f"/api/tasks/{tid}").json()["title"] == "Write report"
    assert client.post(f"/api/operations/{upd['operation_id']}/undo").status_code == 409
    assert client.post("/api/undo").status_code == 200  # undoes the create
    assert client.get(f"/api/tasks/{tid}").status_code == 404
    assert client.post("/api/undo").status_code == 404
    assert len(client.get("/api/operations").json()) == 2


def test_chat_duplicate_request_id(client):
    body = {"message": "Add a task to water the plants", "conversation_id": "c", "request_id": "req-7"}
    a, b = client.post("/api/chat", json=body), client.post("/api/chat", json=body)
    assert a.json()["reply"] == b.json()["reply"] and b.json()["duplicate"] is True
    assert len(client.get("/api/tasks").json()) == 1


def test_storage_failure_returns_503(client, monkeypatch):
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.orm import Session

    def boom(self):
        raise OperationalError("COMMIT", {}, Exception("disk full"))

    monkeypatch.setattr(Session, "commit", boom)
    r = client.post("/api/tasks", json={"title": "x"})
    assert r.status_code == 503 and r.json()["status"] == "error"
    r = client.post("/api/chat", json={"message": "Add a task to water the plants"})
    assert r.status_code == 503
    monkeypatch.undo()
    assert client.get("/api/tasks").json() == []


def test_chat_persists_across_app_restart(_isolated_database):
    with TestClient(create_app(llm=ScriptedLLM(), clock=fixed_clock(NOW))) as c:
        r = c.post("/api/chat", json={"message": "Remind me tomorrow to call Sam", "conversation_id": "keep"})
        assert r.json()["proposal"]["missing_fields"] == ["due_time"]
    with TestClient(create_app(llm=ScriptedLLM(), clock=fixed_clock(NOW))) as c:  # restarted app, same DB
        r = c.post("/api/chat", json={"message": "9 AM", "conversation_id": "keep"})
        assert r.json()["proposal"]["status"] == "executed"
        assert len(c.get("/api/conversations/keep/messages").json()) == 4
        assert c.get("/api/reminders").json()[0]["title"] == "Call Sam"


def test_openapi_lists_new_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/api/chat", "/api/tasks", "/api/tasks/{task_id}", "/api/tasks/{task_id}/complete", "/api/reminders",
              "/api/reminders/{reminder_id}", "/api/conversations/{conversation_id}/messages", "/api/upcoming",
              "/api/operations/{operation_id}/undo", "/api/undo"]:  # fmt: skip
        assert p in paths
