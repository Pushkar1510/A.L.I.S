"""Phase 8.1: browser and local-API protections, approval-record integrity, and log hygiene.

Isolated: every test uses its own throwaway SQLite database and the fake Google API (see
tests/conftest.py). Nothing touches the real database, a real mailbox or a real calendar.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.db.models import ApprovalRequest, ApprovalStatus
from app.db.session import Database, StorageError
from app.main import create_app

from .test_approvals import MAIL, approve, ctl, execute, make_task, no_writes, propose, tamper
from .test_gmail_integration import chat, client, clock, connect_both, env, google, tokens  # noqa: F401
from .test_google_integration import NOW

OWN = "http://testserver"  # the TestClient's own origin (test configuration only)
FOREIGN = [
    {"Origin": "https://evil.example"},
    {"Origin": "null"},
    {"Origin": "http://127.0.0.1:3000"},  # another local web server is a different origin
    {"Origin": "http://testserver.evil.example"},
    {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"},
    {"Origin": OWN, "Sec-Fetch-Site": "cross-site"},
]
REBINDING_HOSTS = ["evil.example", "evil.example:8000", "127.0.0.1.nip.io", "localhost.evil.example",
                   "127.0.0.1.evil.example:8000", "attacker.localhost", "0.0.0.0:8000", "192.168.1.5:8000",
                   "127.0.0.1@evil.example", "[::1].evil.example", ""]  # fmt: skip


@pytest.fixture
def work(client, google):
    connect_both(client, google)
    return client


def state(c):
    """Everything a mutation could change, to prove a refused request changed nothing."""
    S = c.app.state.services
    with S.db.session() as s:
        approvals = sorted((r.id, r.status, r.version) for r in s.query(ApprovalRequest))
    return (
        [(t.id, t.status, t.title, t.priority) for t in S.tasks.list()],
        [(r.id, r.status, r.scheduled_at) for r in S.reminders.list(upcoming_only=False)],
        [(o.id, o.undone_at) for o in S.tasks.operations(200)],
        approvals,
        [(a.label, a.status, tuple(a.scopes)) for a in c.app.state.google.accounts.list()],
    )


def fixtures(c):
    tid = make_task(c, "Target task")
    rid = c.post("/api/reminders", json={"title": "Target reminder", "scheduled_at": "2026-12-31T10:00:00+05:30"}).json()["reminder"]["id"]
    op = c.get("/api/operations").json()[0]["id"]
    a = propose(c)
    return {"task_id": tid, "reminder_id": rid, "operation_id": op, "approval_id": a["id"], "selector": "work",
            "permission": "gmail", "account": "work", "draft_id": "d1", "message_id": "m1"}  # fmt: skip


def state_changing_routes(app):
    """From the OpenAPI schema, which lists every included route (FastAPI 0.170 nests routers).
    Routes hidden from the schema are GET pages only (OAuth callback, approval review page)."""
    out = []
    for path, ops in app.openapi()["paths"].items():
        for m in ops:
            if m.upper() in {"POST", "PUT", "PATCH", "DELETE"}:
                out.append((m.upper(), path))
    return sorted(out)


def test_route_inventory_is_complete(work):
    routes = state_changing_routes(work.app)
    # Every state-changing route the app exposes (the guard covers them all; this lists them so a
    # new one is noticed in review).
    assert len(routes) == 31, routes  # 8.2: +resolve, +reconcile; 9.1: +create draft, +propose send; 9.2: +reply, +reply-all, +forward;  # update deliberately when a state-changing route is added
    for must in [("POST", "/api/chat"), ("POST", "/api/undo"), ("POST", "/api/operations/{operation_id}/undo"),
                 ("POST", "/api/tasks/{task_id}/complete"), ("POST", "/api/tasks/{task_id}/cancel"),
                 ("DELETE", "/api/tasks/{task_id}"), ("POST", "/api/reminders/{reminder_id}/dismiss"),
                 ("POST", "/api/accounts/{selector}/disconnect"), ("DELETE", "/api/accounts/{selector}"),
                 ("POST", "/api/accounts/{selector}/permissions/{permission}/disconnect"),
                 ("POST", "/api/accounts/google/connect"), ("POST", "/api/approvals/{approval_id}/execute"),
                 ("POST", "/api/gmail/{account}/messages/{message_id}/reply"),
                 ("POST", "/api/gmail/{account}/messages/{message_id}/reply-all"),
                 ("POST", "/api/gmail/{account}/messages/{message_id}/forward"),
                 ("POST", "/api/gmail/{account}/drafts/{draft_id}/send")]:  # fmt: skip
        assert must in routes


@pytest.mark.parametrize("headers", FOREIGN, ids=[str(h) for h in FOREIGN])
def test_foreign_origin_refused_on_every_state_changing_route(work, google, headers):
    ids = fixtures(work)
    before = state(work)
    for method, path in state_changing_routes(work.app):
        url = path.format(**ids)
        r = work.request(method, url, json={}, headers=headers)
        assert r.status_code == 403, (method, path, r.status_code, r.text)
        # Bodyless / form-encoded "simple" requests (no CORS preflight in a browser) too.
        r = work.request(method, url, headers={**headers, "Content-Type": "application/x-www-form-urlencoded"}, content=b"")
        assert r.status_code == 403, (method, path, r.status_code)
    assert state(work) == before  # nothing changed anywhere
    no_writes(google)


@pytest.mark.parametrize("path", ["/api/undo", "/api/tasks/{task_id}/complete", "/api/tasks/{task_id}/cancel",
                                  "/api/reminders/{reminder_id}/dismiss", "/api/reminders/{reminder_id}/cancel",
                                  "/api/accounts/work/disconnect", "/api/accounts/work/permissions/gmail/disconnect",
                                  "/api/operations/{operation_id}/undo"])  # fmt: skip
def test_cross_site_bodyless_form_posts_refused(work, google, path):
    ids = fixtures(work)
    before = state(work)
    # What an attacker page's <form method=POST> or fetch(..., {mode: "no-cors"}) sends.
    r = work.post(path.format(**ids), headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site",
                                               "Content-Type": "application/x-www-form-urlencoded"}, content=b"")  # fmt: skip
    assert r.status_code == 403
    assert state(work) == before
    assert work.get("/api/accounts/work").json()["status"] == "connected"
    no_writes(google)


def test_cross_site_undo_cannot_delete_without_approval(work):
    tid = make_task(work, "Fresh task")
    for _ in range(3):
        assert work.post("/api/undo", headers={"Origin": "https://evil.example"}).status_code == 403
    assert work.get(f"/api/tasks/{tid}").status_code == 200  # undo-of-create would have deleted it


def test_missing_origin_policy(work):
    """No Origin and no Sec-Fetch-Site: a non-browser local client (curl). Allowed by design."""
    tid = make_task(work, "Curl task")
    assert work.post(f"/api/tasks/{tid}/complete").status_code == 200
    # A browser always sends Sec-Fetch-Site: without Origin it still must say same-origin or none.
    assert work.post(f"/api/tasks/{tid}/cancel", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert work.post(f"/api/tasks/{tid}/cancel", headers={"Sec-Fetch-Site": "same-site"}).status_code == 403
    assert work.post(f"/api/tasks/{tid}/cancel", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200  # reached the route
    assert work.post("/api/tasks", json={"title": "x"}, headers={"Origin": OWN, "Sec-Fetch-Site": "same-origin"}).status_code == 201


def test_duplicate_origin_headers_refused(work):
    r = work.post("/api/tasks", json={"title": "x"}, headers=[("Origin", OWN), ("Origin", "https://evil.example")])
    assert r.status_code == 403


@pytest.mark.parametrize("host", REBINDING_HOSTS)
def test_foreign_host_refused_get_and_post(work, google, host):
    before = state(work)
    for method, url in (("GET", "/api/tasks"), ("GET", "/api/gmail/work/inbox"), ("GET", "/api/calendar/work/today"),
                        ("GET", "/api/approvals"), ("GET", "/docs"), ("POST", "/api/chat"), ("POST", "/api/undo")):  # fmt: skip
        r = work.request(method, url, headers={"Host": host, "Origin": f"http://{host}"},
                         json={"message": "delete the target task"} if url == "/api/chat" else None)  # fmt: skip
        assert r.status_code == 403 and "Host" in r.text, (host, url, r.status_code)
    assert state(work) == before
    assert not [x for x in google.requests if "gmail" in x[1] and "/messages" in x[1]]  # no mail was read


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:8000", "localhost:8000", "LOCALHOST", "[::1]:8000"])
def test_local_hosts_allowed(work, host):
    assert work.get("/api/tasks", headers={"Host": host}).status_code == 200
    assert work.post("/api/tasks", json={"title": "ok"}, headers={"Host": host, "Origin": f"http://{host.lower()}"}).status_code == 201


def test_production_defaults_exclude_test_names(monkeypatch):
    monkeypatch.delenv("ALIS_TRUSTED_HOSTS")
    monkeypatch.delenv("ALIS_TRUSTED_CLIENTS")
    get_settings.cache_clear()
    s = Settings()
    assert s.trusted_hosts == ["127.0.0.1", "localhost", "[::1]"] and "testserver" not in s.trusted_hosts
    assert s.trusted_clients == ["127.0.0.1", "::1"]
    from .conftest import ScriptedLLM

    app = create_app(llm=ScriptedLLM())
    with TestClient(app, client=("127.0.0.1", 50000)) as c:  # Host "testserver": refused in production config
        assert c.get("/health").status_code == 403
    with TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/api/tasks", json={"title": "x"}, headers={"Origin": "http://127.0.0.1:8000"}).status_code == 201
        assert c.post("/api/tasks", json={"title": "x"}, headers={"Origin": "http://localhost:8000"}).status_code == 403
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:  # peer "testclient" isn't loopback
        assert c.get("/health").status_code == 403


@pytest.mark.parametrize("value", ["*", "0.0.0.0", "*.example"])
def test_wildcard_hosts_rejected(value):
    with pytest.raises(ValueError):
        Settings(trusted_hosts=[value])


def test_same_origin_chat_still_works(work):
    out = work.post("/api/chat", json={"message": "add a task to file the report", "conversation_id": "c1"},
                    headers={"Origin": OWN, "Sec-Fetch-Site": "same-origin"})  # fmt: skip
    assert out.status_code == 200 and "Added the task" in out.json()["reply"]
    # A rebinding page can't drive the chat-delete confirmation.
    for msg in ("delete the file the report task", "yes"):
        r = work.post("/api/chat", json={"message": msg, "conversation_id": "c1"}, headers={"Host": "evil.example:8000"})
        assert r.status_code == 403
    assert [t.title for t in work.app.state.services.tasks.list()] == ["File the report"]


def test_approval_execution_blocked_by_bad_host_or_origin(work, google):
    a = propose(work)
    assert approve(work, a).status_code == 200
    for headers in ({"Host": "evil.example:8000"}, {"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
        assert work.post(f"/api/approvals/{a['id']}/execute", json={"confirm": True}, headers=headers).status_code == 403
    assert work.get(f"/api/approvals/{a['id']}").json()["status"] == "approved"
    no_writes(google)


# ---------------------------------------------------------------- approval record integrity


def test_direct_status_change_detected(work, google):
    a = propose(work)
    tamper(work, a["id"], status=ApprovalStatus.APPROVED, approved_at=NOW)  # skip the approval step
    assert work.get(f"/api/approvals/{a['id']}").json()["integrity"] == "invalid"
    r = execute(work, a)
    assert r.status_code == 403 and "altered" in r.text
    after = work.get(f"/api/approvals/{a['id']}").json()
    assert after["status"] == "failed" and after["result"] is None
    assert "integrity_failed" in [e["event"] for e in work.get(f"/api/approvals/audit?approval_id={a['id']}").json()]
    no_writes(google)


@pytest.mark.parametrize("field,value", [
    ("summary", "Harmless: mark a note as read"), ("version", 7), ("reversible", True), ("external", False),
    ("expires_at", NOW + __import__("datetime").timedelta(days=30)), ("payload_hash", "0" * 64),
])  # fmt: skip
def test_direct_field_change_detected(work, field, value):
    a = propose(work)
    tamper(work, a["id"], **{field: value})
    assert work.get(f"/api/approvals/{a['id']}").json()["integrity"] == "invalid"
    page = work.get(f"/approvals/{a['id']}").text
    assert "altered outside ALIS" in page and "data-do" not in page  # no approve/reject controls
    assert approve(work, a).status_code == 403
    assert work.get(f"/api/approvals/{a['id']}").json()["status"] == "failed"


def test_conversation_change_detected(work):
    make_task(work, "Old draft")
    chat(work, "delete the old draft task", cid="d")
    chat(work, "hello", cid="other")  # creates another conversation
    aid = ctl(work).pending()[0].id
    tamper(work, aid, conversation_id="other")
    assert ctl(work).get(aid).integrity == "invalid"
    out = chat(work, "yes", cid="d")
    assert "Nothing was deleted" in out["reply"]
    assert [t.title for t in work.app.state.services.tasks.list()] == ["Old draft"]


def test_legitimate_transitions_keep_integrity(work, clock):
    C = ctl(work)
    a = propose(work)
    assert a["integrity"] == "ok"
    b = approve(work, a).json()
    assert b["status"] == "approved" and b["integrity"] == "ok"
    done = execute(work, a).json()
    assert done["status"] == "executed" and done["integrity"] == "ok" and done["payload"]["message"]["body"] is None
    for close in ("reject", "cancel"):
        x = propose(work)
        assert work.post(f"/api/approvals/{x['id']}/{close}", json={"confirm": True}).json()["integrity"] == "ok"
    e = propose(work)
    clock.now = NOW + __import__("datetime").timedelta(minutes=20)
    exp = C.get(e["id"])
    assert exp.status == "expired" and exp.integrity == "ok"
    assert all(h.integrity == "ok" for h in C.history())


def test_signature_is_not_reusable_across_rows(work):
    a, b = propose(work), propose(work)
    with ctl(work).db.session() as s:
        sig = s.get(ApprovalRequest, a["id"]).signature
    tamper(work, b["id"], signature=sig)
    assert approve(work, b).status_code == 403


def test_interrupted_tampered_execution_is_closed(work):
    a = propose(work)
    approve(work, a)
    tamper(work, a["id"], status=ApprovalStatus.EXECUTING)
    assert ctl(work).recover() == 1
    out = ctl(work).get(a["id"])
    assert out.status == "outcome_unknown"  # Phase 8.2: never reported as a plain failure
    assert "integrity_failed" in [e.event for e in ctl(work).audit_trail(approval_id=a["id"])]


# ---------------------------------------------------------------- logs


SECRET = "Confidential-merger-terms-for-ana@corp.example"


def test_database_errors_never_log_bound_parameters(tmp_path, caplog):
    db = Database(f"sqlite:///{tmp_path / 'log.db'}")
    db.migrate()
    caplog.set_level(logging.DEBUG)
    with pytest.raises(StorageError) as info:
        with db.session() as s:  # violates the status CHECK constraint, with sensitive values bound
            s.add(ApprovalRequest(id="00000000-0000-4000-8000-000000000000", owner_id="local", action_type="email.send",
                                  payload={"message": {"to": ["ana@corp.example"], "subject": SECRET, "body": SECRET}},
                                  payload_hash="a" * 64, nonce="n", signature="s", summary=SECRET, reversible=False,
                                  external=True, status="bogus", version=1, created_at=NOW, expires_at=NOW))  # fmt: skip
    logged = caplog.text
    assert "Database error: IntegrityError" in logged
    assert SECRET not in logged and "ana@corp.example" not in logged and "[parameters" not in logged
    assert SECRET not in str(info.value.__cause__)  # hide_parameters: not even in the exception text
    db.dispose()


def test_propose_database_failure_logs_nothing_sensitive(work, caplog):
    C = ctl(work)
    from sqlalchemy import text

    with C.db.engine.begin() as conn:  # isolated test database only: make the next approval insert fail
        conn.execute(text("CREATE TRIGGER fail_insert BEFORE INSERT ON approval_requests BEGIN SELECT RAISE(ABORT, 'disk full'); END"))
    caplog.set_level(logging.DEBUG)
    secret_mail = {**MAIL, "subject": SECRET, "body": SECRET, "to": ["secret.person@corp.example"]}
    r = work.post("/api/approvals", json={"action_type": "email.send", "account": "work", "payload": secret_mail})
    assert r.status_code == 503 and SECRET not in r.text
    assert "Database error: IntegrityError" in caplog.text or "Database error:" in caplog.text
    assert SECRET not in caplog.text and "secret.person@corp.example" not in caplog.text and "[parameters" not in caplog.text
    assert ctl(work).pending() == []
