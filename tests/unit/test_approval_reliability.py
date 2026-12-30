"""Phase 8.2: execution outcomes, crash recovery, transactional audit, key handling, retention.

Every test runs against an isolated temporary database and key directory (see conftest)."""

from __future__ import annotations

import os
import stat
import threading
from datetime import timedelta

import pytest
from sqlalchemy import func, select, text

from app.db.models import ApprovalRequest, AuditEvent, Operation, Task
from app.security.keys import KEY_NAME, ApprovalKeyError, KeyProvider
from app.security.policy import ActionType
from app.services.approvals import ExecutionFailed

from .test_approvals import (  # noqa: F401
    EVENT,
    MAIL,
    approve,
    ctl,
    execute,
    make_task,
    propose,
    tamper,
    work,
)
from .test_gmail_integration import (  # noqa: F401
    chat,
    client,
    clock,
    connect_both,
    env,
    google,
    tokens,
)
from .test_google_integration import NOW


def trail(c, aid=None):
    return [e.event for e in ctl(c).audit_trail(limit=500, approval_id=aid)]


def count(c, model):
    with ctl(c).db.session() as s:
        return s.scalar(select(func.count()).select_from(model))


def audit_trigger(c, event, name="fail_audit"):
    with ctl(c).db.engine.begin() as conn:
        conn.execute(text(f"CREATE TRIGGER {name} BEFORE INSERT ON audit_events WHEN NEW.event = '{event}' "
                          "BEGIN SELECT RAISE(ABORT, 'forced audit failure'); END"))  # fmt: skip


# ---------------------------------------------------------------- M3: outcomes and crash recovery


def test_crash_after_executor_success_becomes_outcome_unknown(work, monkeypatch, google):
    C = ctl(work)
    calls = []
    C._executors[ActionType.EMAIL_SEND] = lambda row: calls.append(row.id) or {"simulated": True}
    a = propose(work)
    approve(work, a)

    def crash(*args, **kw):
        raise RuntimeError("process died before the outcome was written")

    monkeypatch.setattr(C, "_record_outcome", crash)
    with pytest.raises(RuntimeError):
        C.execute(a["id"])
    monkeypatch.undo()
    assert calls == [a["id"]]
    assert C.get(a["id"]).status == "executing"

    assert C.recover() == 1  # startup recovery: never a retry
    out = work.get(f"/api/approvals/{a['id']}").json()
    assert out["status"] == "outcome_unknown" and out["may_have_happened"] is True
    assert execute(work, a).status_code == 409 and calls == [a["id"]]  # not executed twice
    assert propose(work, expect=409)  # an identical request is held until this is resolved
    assert work.post(f"/api/approvals/{a['id']}/reconcile", json={"confirm": True}).json()["status"] == "outcome_unknown"
    assert google.writes() == []


@pytest.mark.parametrize(("outcome", "status"), [("happened", "executed"), ("did_not_happen", "failed")])
def test_user_resolves_unknown_outcome(work, outcome, status):
    C = ctl(work)
    C._executors[ActionType.EMAIL_SEND] = lambda row: (_ for _ in ()).throw(TimeoutError())
    a = propose(work)
    approve(work, a)
    assert execute(work, a).json()["status"] == "outcome_unknown"
    r = work.post(f"/api/approvals/{a['id']}/resolve", json={"outcome": outcome, "confirm": True})
    assert r.status_code == 200 and r.json()["status"] == status
    assert "outcome_resolved" in trail(work, a["id"])
    assert work.post(f"/api/approvals/{a['id']}/resolve", json={"outcome": outcome, "confirm": True}).status_code == 409
    propose(work)  # once resolved, the same message can be prepared again


def test_resolve_requires_confirmation_and_unknown_state(work):
    a = propose(work)
    assert work.post(f"/api/approvals/{a['id']}/resolve", json={"outcome": "happened"}).status_code == 422
    assert work.post(f"/api/approvals/{a['id']}/resolve", json={"outcome": "happened", "confirm": True}).status_code == 409


def test_reconcile_uses_idempotency_key(work):
    C = ctl(work)
    seen = {}

    class Exec:
        def execute(self, row, key):
            seen["exec"] = key
            raise ConnectionResetError()

        def reconcile(self, row, key):
            seen["rec"] = key
            return "happened"

    C._executors[ActionType.EMAIL_SEND] = Exec()
    a = propose(work)
    approve(work, a)
    assert execute(work, a).json()["status"] == "outcome_unknown"
    out = work.post(f"/api/approvals/{a['id']}/reconcile", json={"confirm": True}).json()
    assert out["status"] == "executed" and seen["exec"] == seen["rec"] == f"alis-{a['id']}"


def test_confirmed_failure_is_distinct_from_unknown(work):
    C = ctl(work)
    C._executors[ActionType.EMAIL_SEND] = lambda row: (_ for _ in ()).throw(ExecutionFailed("rejected"))
    a = propose(work)
    approve(work, a)
    out = execute(work, a).json()
    assert out["status"] == "failed" and out["may_have_happened"] is False
    assert "execution_failed" in trail(work, a["id"]) and "outcome_unknown" not in trail(work, a["id"])


def test_local_delete_crash_rolls_back_everything(work):
    tid = make_task(work, "Atomic")
    a = work.delete(f"/api/tasks/{tid}").json()
    approve(work, a)
    ops = count(work, Operation)
    audit_trigger(work, "execution_succeeded")
    assert execute(work, a).status_code == 503
    assert work.get(f"/api/tasks/{tid}").status_code == 200  # resource unchanged
    assert count(work, Operation) == ops  # no undo record
    assert ctl(work).get(a["id"]).status == "approved"  # status unchanged
    with ctl(work).db.engine.begin() as conn:
        conn.execute(text("DROP TRIGGER fail_audit"))
    assert execute(work, a).json()["status"] == "executed"
    assert work.get(f"/api/tasks/{tid}").status_code == 404
    assert work.post("/api/undo").status_code == 200 and work.get(f"/api/tasks/{tid}").status_code == 200


def test_recover_local_executing_with_resource_present_is_failed(work):
    tid = make_task(work, "Still here")
    a = work.delete(f"/api/tasks/{tid}").json()
    approve(work, a)
    tamper(work, a["id"], status="executing")
    ctl(work).recover()
    assert ctl(work).get(a["id"]).status == "failed" and work.get(f"/api/tasks/{tid}").status_code == 200


# ---------------------------------------------------------------- L5: snapshot verification


def test_linked_reminder_change_blocks_task_delete(work):
    tid = make_task(work, "Linked")
    rid = work.post("/api/reminders", json={"title": "Ping", "scheduled_at": "2026-12-31T10:00:00+05:30",
                                            "task_id": tid}).json()["reminder"]["id"]  # fmt: skip
    a = work.delete(f"/api/tasks/{tid}").json()
    approve(work, a)
    assert work.patch(f"/api/reminders/{rid}", json={"title": "Ping later"}).status_code == 200
    out = execute(work, a).json()
    assert out["status"] == "failed" and "linked" in out["failure_reason"]
    assert work.get(f"/api/tasks/{tid}").status_code == 200 and work.get(f"/api/reminders/{rid}").status_code == 200


def test_task_changed_concurrently_between_review_and_execution(work, monkeypatch):
    tid = make_task(work, "Race")
    a = work.delete(f"/api/tasks/{tid}").json()
    approve(work, a)
    C = ctl(work)
    real = C._preflight

    def change_first(s, row, via):
        # Another writer commits a change after execution began but before the snapshot check.
        with C.db.session() as other:
            other.get(Task, tid).title = "Race (edited)"
        return real(s, row, via)

    monkeypatch.setattr(C, "_preflight", change_first)
    out = execute(work, a).json()
    assert out["status"] == "failed", out
    assert work.get(f"/api/tasks/{tid}").json()["title"] == "Race (edited)"


def test_stale_approval_cannot_delete_modified_reminder(work):
    rid = work.post("/api/reminders", json={"title": "Old", "scheduled_at": "2026-12-31T10:00:00+05:30"}).json()["reminder"]["id"]
    a = work.delete(f"/api/reminders/{rid}").json()
    approve(work, a)
    work.patch(f"/api/reminders/{rid}", json={"title": "New"})
    assert execute(work, a).json()["status"] == "failed"
    assert work.get(f"/api/reminders/{rid}").json()["title"] == "New"


# ---------------------------------------------------------------- L6: transactional audit


def test_auto_audit_failure_rolls_back_the_change(work):
    audit_trigger(work, "auto_executed")
    before = count(work, Task)
    r = work.post("/api/tasks", json={"title": "Not saved"})
    assert r.status_code == 503
    assert count(work, Task) == before and count(work, Operation) == 0  # never "failed" yet created


def test_auto_executed_written_with_operation_and_undo_audited(work):
    tid = make_task(work, "Audited")
    with ctl(work).db.session() as s:
        ev = s.scalars(select(AuditEvent).where(AuditEvent.event == "auto_executed")).all()
        op = s.scalars(select(Operation)).all()
    assert len(ev) == 1 and ev[0].details["operation_id"] == op[0].id and ev[0].details["entity_id"] == tid
    assert work.post("/api/undo").status_code == 200
    assert trail(work).count("auto_executed") == 2  # undo is audited too


def test_failed_auto_action_never_audited_as_success(work):
    r = work.patch("/api/tasks/999999", json={"title": "x"})
    assert r.status_code == 404
    events = trail(work)
    assert "auto_executed" not in events and "auto_failed" in events


# ---------------------------------------------------------------- L1: approval key


def provider(tmp_path, signed=None, open_=None):
    def ids(open_only):
        return (open_ if open_only else signed) or {}

    return KeyProvider(tmp_path / "keys", ids)


def test_key_created_with_safe_modes(tmp_path):
    kp = provider(tmp_path)
    _, kid = kp.get()
    assert stat.S_IMODE(os.stat(kp.path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(kp.directory).st_mode) == 0o700
    assert len(kid) == 16 and kp.status() == {"ok": True, "key_id": kid}


def test_symlinked_key_refused(tmp_path):
    kp = provider(tmp_path)
    kp.directory.mkdir(mode=0o700)
    target = tmp_path / "elsewhere"
    target.write_bytes(os.urandom(32))
    os.chmod(target, 0o600)
    os.symlink(target, kp.path)
    with pytest.raises(ApprovalKeyError, match="symbolic link"):
        kp.get()


def test_loose_permissions_refused(tmp_path):
    kp = provider(tmp_path)
    kp.get()
    os.chmod(kp.path, 0o644)
    with pytest.raises(ApprovalKeyError) as info:
        provider(tmp_path).get()
    assert kp.path.read_bytes().hex() not in str(info.value)


def test_wrong_size_refused(tmp_path):
    kp = provider(tmp_path)
    kp.directory.mkdir(mode=0o700)
    fd = os.open(kp.path, os.O_WRONLY | os.O_CREAT, 0o600)
    os.write(fd, b"short")
    os.close(fd)
    with pytest.raises(ApprovalKeyError):
        kp.get()


@pytest.mark.skipif(os.geteuid() != 0, reason="changing a file's owner needs root")
def test_wrong_owner_refused(tmp_path):
    kp = provider(tmp_path)
    kp.get()
    os.chown(kp.path, 65534, 65534)
    with pytest.raises(ApprovalKeyError):
        provider(tmp_path).get()


def test_missing_key_with_signed_records_fails_closed(tmp_path):
    kp = provider(tmp_path, signed={"abcd": 3})
    with pytest.raises(ApprovalKeyError, match="missing"):
        kp.get()
    assert not kp.path.exists()  # never silently recreated


def test_replaced_key_with_open_records_fails_closed(tmp_path):
    kp = provider(tmp_path)
    _, kid = kp.get()
    kp2 = provider(tmp_path, open_={kid: 2})
    kp2.get()
    kp.path.unlink()
    fd = os.open(kp.path, os.O_WRONLY | os.O_CREAT, 0o600)
    os.write(fd, os.urandom(32))
    os.close(fd)
    with pytest.raises(ApprovalKeyError, match="changed"):
        kp2.get()  # the change is noticed on the next use, not only at startup


def test_concurrent_startup_creates_one_key(tmp_path):
    ids, errors = [], []
    barrier = threading.Barrier(8)

    def start():
        try:
            barrier.wait()
            ids.append(provider(tmp_path).get()[1])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=start) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(set(ids)) == 1
    assert sorted(p.name for p in (tmp_path / "keys").iterdir()) == [KEY_NAME]


def test_changed_key_disables_api_without_invalidating_pending(work):
    a = propose(work)
    C = ctl(work)
    path = C.keys.path
    original = path.read_bytes()
    path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    os.write(fd, os.urandom(32))
    os.close(fd)
    # Reads still work (the record is shown as unverifiable); every state change fails closed.
    assert work.get(f"/api/approvals/{a['id']}").json()["integrity"] == "unverifiable"
    r = approve(work, a)
    assert r.status_code == 503 and "changed" in r.text and original.hex() not in r.text
    assert work.get("/api/approvals/key/status").json()["ok"] is False
    # restoring the original key restores access; the request was never closed or re-signed
    path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    os.write(fd, original)
    os.close(fd)
    out = work.get(f"/api/approvals/{a['id']}").json()
    assert out["status"] == "pending" and out["integrity"] == "ok"
    assert approve(work, a).status_code == 200


def test_explicit_reset_closes_open_requests_and_keeps_old_key(work):
    a = propose(work)
    C = ctl(work)
    out = C.reset_key()
    assert out == {"cancelled": 1, "outcome_unknown": 0}
    assert C.get(a["id"]).status == "cancelled"
    assert any(p.name.startswith(f"{KEY_NAME}.retired-") for p in C.keys.directory.iterdir())
    assert "approval_key_reset" in trail(work)


def test_keytool_status_does_not_print_key(work, capsys, monkeypatch):
    from app.security import keytool

    C = ctl(work)
    monkeypatch.setattr(keytool, "Services", type("S", (), {"build": staticmethod(lambda *a, **k: type("X", (), {"approvals": C})())}))
    assert keytool.main(["status"]) == 0
    printed = capsys.readouterr().out
    assert C.keys.path.read_bytes().hex() not in printed and "ok" in printed
    assert keytool.main(["reset"]) == 2  # refuses without --yes


# ---------------------------------------------------------------- L4: redaction and sweep


def test_calendar_description_redacted_when_final(work):
    payload = {"event": {**EVENT["event"], "description": "Private agenda: layoffs"}}
    a = propose(work, action="calendar.create_event", payload=payload)
    approve(work, a)
    execute(work, a)
    with ctl(work).db.session() as s:
        row = s.get(ApprovalRequest, a["id"])
        assert "layoffs" not in str(row.payload) and row.payload["calendar"]["event"]["description_redacted"]


def test_sweep_expires_and_redacts_never_accessed_records(work, clock):
    a = propose(work)
    clock.now = NOW + timedelta(hours=2)
    out = ctl(work).sweep()
    assert out["expired"] >= 1
    with ctl(work).db.session() as s:
        row = s.get(ApprovalRequest, a["id"])
        assert row.status == "expired" and MAIL["body"] not in str(row.payload)
        assert row.payload["message"]["body_sha256"]  # audit evidence kept
    assert "approval_expired" in trail(work, a["id"])
    assert ctl(work).sweep() == {"expired": 0, "redacted": 0}  # idempotent


def test_background_sweeper_runs(tmp_path, monkeypatch, google, clock, tokens, env):
    import time

    from .test_gmail_integration import connect_both, make_client

    monkeypatch.setenv("ALIS_APPROVAL_SWEEP_SECONDS", "0.05")
    from app.core.config import get_settings

    get_settings.cache_clear()
    with make_client(google, clock, tokens) as c:
        connect_both(c, google)
        a = propose(c)
        clock.now = NOW + timedelta(hours=2)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with ctl(c).db.session() as s:
                if s.get(ApprovalRequest, a["id"]).status == "expired":
                    break
            time.sleep(0.05)
        with ctl(c).db.session() as s:
            assert s.get(ApprovalRequest, a["id"]).status == "expired"


# ---------------------------------------------------------------- L3: caching


def test_api_responses_are_not_cached(work):
    a = propose(work)
    for path in ("/api/approvals", f"/api/approvals/{a['id']}", "/api/tasks", f"/approvals/{a['id']}"):
        r = work.get(path)
        assert r.headers["cache-control"] == "no-store" and r.headers["pragma"] == "no-cache", path
    page = work.get(f"/approvals/{a['id']}")
    assert "content-security-policy" in page.headers and page.headers["x-content-type-options"] == "nosniff"


# ---------------------------------------------------------------- L7: migrations


def test_downgrade_refused_without_explicit_opt_in(tmp_path, monkeypatch):
    from alembic import command
    from app.db.session import Database

    monkeypatch.delenv("ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE", raising=False)
    db = Database(f"sqlite:///{tmp_path / 'down.db'}")
    db.migrate(backup=False)
    with pytest.raises(Exception, match="ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE"):
        from alembic.config import Config

        from app.db.session import PROJECT_ROOT

        cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
        cfg.set_main_option("sqlalchemy.url", db.url)
        with db.engine.begin() as conn:
            cfg.attributes["connection"] = conn
            command.downgrade(cfg, "0003")
    db.dispose()


def test_backup_taken_before_pending_migration(tmp_path):
    import sqlite3

    from alembic.config import Config

    from alembic import command
    from app.db.session import PROJECT_ROOT, Database

    path = tmp_path / "old.db"
    db = Database(f"sqlite:///{path}")
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db.url)
    with db.engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "0004")  # a database from before this release
    assert db.migrate() is not None
    backups = list((tmp_path / "backups").iterdir())
    assert len(backups) == 1 and stat.S_IMODE(os.stat(backups[0]).st_mode) == 0o600
    rev = sqlite3.connect(backups[0]).execute("SELECT version_num FROM alembic_version").fetchall()
    assert rev == [("0004",)]  # the copy is the pre-migration state
    db.dispose()
    db2 = Database(f"sqlite:///{path}")
    db2.migrate()  # already at head: no second backup
    assert len(list((tmp_path / "backups").iterdir())) == 1
    db2.dispose()
