"""Phase 8.3: duplicate in-flight execution (H-1), read-only keytool status (M-1), safe backups (M-2)
and the low-priority hardening. Isolated temporary databases, key directories and fake executors only."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from datetime import timedelta
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from alembic import command
from app.db.models import ApprovalRequest
from app.db.session import (
    PROJECT_ROOT,
    BackupError,
    Database,
    sqlite_ro_uri,
    validate_backup,
)
from app.security import keytool
from app.security.policy import ActionType
from app.services.container import Services

from .test_approvals import EVENT, MAIL, approve, ctl, execute, propose, tamper, work  # noqa: F401
from .test_gmail_integration import client, clock, connect_both, env, google, tokens  # noqa: F401
from .test_google_integration import NOW


def timeout(row):
    raise TimeoutError()


def trail(c, aid):
    return [e.event for e in ctl(c).audit_trail(limit=500, approval_id=aid)]


# ---------------------------------------------------------------- H-1: duplicate in-flight execution


def test_approved_twin_refused_while_first_outcome_unknown(work, google):
    C = ctl(work)
    calls = []
    C._executors[ActionType.EMAIL_SEND] = lambda row: calls.append(row.id) or timeout(row)
    a, b = propose(work), propose(work)  # identical, both prepared before anything ran
    approve(work, a), approve(work, b)
    assert execute(work, a).json()["status"] == "outcome_unknown"
    r = execute(work, b)
    assert r.status_code == 409 and "identical action" in r.json()["detail"]
    assert calls == [a["id"]]  # the executor ran exactly once
    assert C.get(b["id"]).status == "approved"  # B is untouched (still signed, still usable later)
    assert "execution_refused" in trail(work, b["id"])
    # Once A is settled ("did not happen"), B may run.
    work.post(f"/api/approvals/{a['id']}/resolve", json={"outcome": "did_not_happen", "confirm": True})
    C._executors[ActionType.EMAIL_SEND] = lambda row: calls.append(row.id) or {"simulated": True}
    assert execute(work, b).json()["status"] == "executed" and calls == [a["id"], b["id"]]
    assert google.writes() == []


def test_twin_refused_while_first_is_executing(work):
    C = ctl(work)
    started, release = threading.Event(), threading.Event()
    calls = []

    def slow(row):
        calls.append(row.id)
        started.set()
        release.wait(5)
        return {"simulated": True}

    C._executors[ActionType.EMAIL_SEND] = slow
    a, b = propose(work), propose(work)
    approve(work, a), approve(work, b)
    t = threading.Thread(target=lambda: C.execute(a["id"]))
    t.start()
    assert started.wait(5)
    assert execute(work, b).status_code == 409
    release.set()
    t.join()
    assert calls == [a["id"]]


def test_concurrent_identical_claims_database_enforced(work, monkeypatch):
    # Even if both callers pass the application check at the same moment, the partial unique
    # index lets exactly one of them reach `executing`.
    C = ctl(work)
    monkeypatch.setattr(C, "_inflight_twin", lambda s, row: None)
    calls, lock = [], threading.Lock()

    def ex(row):
        with lock:
            calls.append(row.id)
        time.sleep(0.05)
        return {"simulated": True}

    C._executors[ActionType.EMAIL_SEND] = ex
    rows = [propose(work) for _ in range(4)]
    for a in rows:
        approve(work, a)
    barrier = threading.Barrier(len(rows))
    results = []

    def run(a):
        barrier.wait()
        try:
            results.append(C.execute(a["id"]).status)
        except Exception as exc:  # noqa: BLE001
            results.append(type(exc).__name__)

    threads = [threading.Thread(target=run, args=(a,)) for a in rows]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1, (calls, results)
    assert results.count("executed") == 1


def test_index_rejects_second_inflight_row_directly(work):
    a, b = propose(work), propose(work)
    with ctl(work).db.engine.begin() as conn:
        conn.execute(text("UPDATE approval_requests SET status = 'outcome_unknown' WHERE id = :i"), {"i": a["id"]})
    with pytest.raises(IntegrityError):
        with ctl(work).db.engine.begin() as conn:
            conn.execute(text("UPDATE approval_requests SET status = 'executing' WHERE id = :i"), {"i": b["id"]})


def test_different_payloads_execute_independently(work):
    C = ctl(work)
    C._executors[ActionType.EMAIL_SEND] = timeout
    a = propose(work)
    b = propose(work, payload={**MAIL, "subject": "Another subject"})
    approve(work, a), approve(work, b)
    assert execute(work, a).json()["status"] == "outcome_unknown"
    C._executors[ActionType.EMAIL_SEND] = lambda row: {"simulated": True}
    assert execute(work, b).json()["status"] == "executed"


def test_protection_survives_restart(work, clock):
    C = ctl(work)
    a, b = propose(work), propose(work)
    approve(work, a), approve(work, b)
    tamper(work, a["id"], status="executing")  # crashed while running: never recorded

    def restarted():
        return Services.build(C.db, clock, "Asia/Kolkata", key_dir=C.keys.directory).approvals

    fresh = restarted()
    fresh.recover()
    assert fresh.get(a["id"]).status == "outcome_unknown"
    fresh._executors[ActionType.EMAIL_SEND] = lambda row: pytest.fail("must not run")
    again = restarted()
    again._executors[ActionType.EMAIL_SEND] = lambda row: pytest.fail("must not run")
    with pytest.raises(Exception, match="identical action"):
        again.execute(b["id"])
    assert propose(work, expect=409)  # nor through a new approval with a new id/idempotency key


# ---------------------------------------------------------------- M-1: keytool status is read-only


def alembic_cfg(url):
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def db_at(path: Path, rev: str) -> Database:
    db = Database(f"sqlite:///{path}")
    cfg = alembic_cfg(db.url)
    with db.engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, rev)
    return db


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_keytool_status_leaves_old_database_untouched(tmp_path, capsys, monkeypatch):
    path = tmp_path / "old.db"
    db_at(path, "0004").dispose()
    before = sha(path)
    keys = tmp_path / "keys"
    monkeypatch.setenv("ALIS_DATABASE_URL", f"sqlite:///{path}")
    monkeypatch.setenv("ALIS_TOKEN_DIR", str(keys))
    from app.core.config import get_settings

    get_settings.cache_clear()
    code = keytool.main(["status"])
    out = capsys.readouterr().out
    assert "database revision: 0004" in out and "key: unavailable" in out and code == 1
    assert sha(path) == before
    assert sqlite3.connect(sqlite_ro_uri(path), uri=True).execute("SELECT version_num FROM alembic_version").fetchall() == [("0004",)]
    assert not (tmp_path / "backups").exists() and not keys.exists()  # no backup, no key created


def test_keytool_status_reports_without_key_bytes(work, capsys):
    C = ctl(work)
    code, lines = keytool.status(C.db.url, C.keys.directory)
    assert code == 0 and any("key: ok" in x for x in lines)
    assert C.keys.path.read_bytes().hex() not in "\n".join(lines)


def test_keytool_status_missing_database(tmp_path):
    code, lines = keytool.status(f"sqlite:///{tmp_path / 'nope.db'}", tmp_path / "keys")
    assert code == 1 and "no database" in lines[0] and not (tmp_path / "nope.db").exists()


def test_keytool_reset_still_needs_yes(work, capsys):
    assert keytool.main(["reset"]) == 2


# ---------------------------------------------------------------- M-2: safe backups


def test_backup_of_wal_database_with_open_connections_and_odd_path(tmp_path):
    odd = tmp_path / "we?ird #dir"
    odd.mkdir()
    seed = sqlite3.connect(odd / "a.db")
    seed.execute("PRAGMA journal_mode=WAL")
    seed.execute("PRAGMA wal_autocheckpoint=0")  # committed rows stay in the -wal file
    seed.execute("CREATE TABLE probe (id TEXT)")
    seed.execute("INSERT INTO probe VALUES ('c1')")
    seed.commit()
    db = Database(f"sqlite:///{odd / 'a.db'}")  # only its backup() is used (the URL has '?' in it)
    writer = sqlite3.connect(odd / "a.db")
    writer.execute("BEGIN")
    writer.execute("INSERT INTO probe VALUES ('c2')")
    b = db.backup("manual-test")
    writer.rollback()
    writer.close()
    assert b is not None and oct(os.stat(b).st_mode & 0o777) == "0o600"
    copy = sqlite3.connect(sqlite_ro_uri(b), uri=True)
    assert copy.execute("SELECT id FROM probe").fetchall() == [("c1",)]  # committed only
    assert copy.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    copy.close()
    assert sorted(p.name for p in b.parent.iterdir()) == [b.name]  # no sidecars or partial files
    # Restoring onto an isolated copy gives the same data.
    restored = tmp_path / "restored.db"
    src, dst = sqlite3.connect(b), sqlite3.connect(restored)
    src.backup(dst)
    src.close(), dst.close()
    assert sqlite3.connect(restored).execute("SELECT id FROM probe").fetchall() == [("c1",)]
    db.dispose()


def test_validate_backup_detects_bad_files(tmp_path):
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not a database" * 100)
    assert validate_backup(junk)
    fk = tmp_path / "fk.db"
    c = sqlite3.connect(fk)
    c.executescript("CREATE TABLE p (id INTEGER PRIMARY KEY); CREATE TABLE ch (p INTEGER REFERENCES p(id));"
                    "INSERT INTO ch VALUES (42);")  # fmt: skip
    c.close()
    assert "foreign_key_check" in validate_backup(fk)
    good = tmp_path / "good.db"
    sqlite3.connect(good).execute("CREATE TABLE t (x)").connection.close()
    assert validate_backup(good) is None


def test_failed_validation_aborts_migration_and_keeps_backups(tmp_path, monkeypatch):
    from app.db import session as session_mod

    path = tmp_path / "m.db"
    db = db_at(path, "0004")
    folder = tmp_path / "backups"
    folder.mkdir()
    old = folder / "m-auto-before-x-20200101T000000000000Z.db"
    sqlite3.connect(old).execute("CREATE TABLE t (x)").connection.close()
    manual = folder / "m-manual.db"
    manual.write_bytes(old.read_bytes())
    before = sha(path)
    monkeypatch.setattr(session_mod, "validate_backup", lambda p: "integrity_check failed")
    with pytest.raises(BackupError):
        db.migrate()
    assert sha(path) == before  # not migrated
    assert sorted(p.name for p in folder.iterdir()) == sorted([old.name, manual.name])  # nothing lost, no partial
    db.dispose()


def test_rotation_by_age_keeps_manual_and_invalid_files(tmp_path):
    path = tmp_path / "r.db"
    db = db_at(path, "head")
    folder = tmp_path / "backups"
    folder.mkdir()
    manual = folder / "r-manual.db"
    sqlite3.connect(manual).execute("CREATE TABLE t (x)").connection.close()
    broken = folder / "r-auto-zzz-broken.db"
    broken.write_bytes(b"garbage")
    made = []
    # Labels chosen so name order is the reverse of age order.
    for i, label in enumerate(["z", "y", "x", "w", "v", "u", "t"]):
        made.append(db.backup(label, keep=3))
        os.utime(made[-1], ns=(10**18 + i * 10**9, 10**18 + i * 10**9))
    names = {p.name for p in folder.iterdir()}
    assert {m.name for m in made[-3:]} <= names  # the newest three by age
    assert not ({m.name for m in made[:-3]} & names)  # older ones rotated out
    assert manual.name in names and broken.name in names  # never deleted by rotation
    db.dispose()


def test_backup_before_pending_migration_is_valid(tmp_path):
    path = tmp_path / "p.db"
    db = db_at(path, "0005")
    saved = db.migrate()
    assert saved is not None and validate_backup(saved) is None
    rev = sqlite3.connect(sqlite_ro_uri(saved), uri=True).execute("SELECT version_num FROM alembic_version").fetchall()
    assert rev == [("0005",)]
    db.dispose()


def test_migration_0006_refuses_existing_duplicates(tmp_path):
    path = tmp_path / "d.db"
    db = db_at(path, "0005")
    with db.engine.begin() as conn:
        for i in (1, 2):
            conn.execute(text(
                "INSERT INTO approval_requests (id, owner_id, action_type, payload, payload_hash, nonce, signature, "
                "summary, reversible, external, status, version, created_at, expires_at, fingerprint) VALUES "
                f"('{i}', 'local', 'email.send', '{{}}', 'h', 'n', 's', 's', 0, 1, 'outcome_unknown', 1, "
                "'2026-01-01', '2026-01-02', 'samefp')"))  # fmt: skip
    with pytest.raises(Exception, match="in flight more than once"):
        db.migrate(backup=False)
    with db.engine.connect() as conn:
        assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == "0005"
        assert conn.execute(text("SELECT count(*) FROM approval_requests")).scalar() == 2  # nothing changed
    db.dispose()


def test_downgrade_0006_needs_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE", raising=False)
    db = db_at(tmp_path / "g.db", "head")
    cfg = alembic_cfg(db.url)
    with pytest.raises(Exception, match="ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE"):
        with db.engine.begin() as conn:
            cfg.attributes["connection"] = conn
            command.downgrade(cfg, "0005")
    db.dispose()


# ---------------------------------------------------------------- low-priority hardening


def write_key(path: Path, data: bytes):
    path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    os.write(fd, data)
    os.close(fd)


def test_external_key_replacement_detected_without_open_requests(work):
    C = ctl(work)
    a = propose(work)
    work.post(f"/api/approvals/{a['id']}/reject", json={"confirm": True})  # nothing open now
    write_key(C.keys.path, os.urandom(32))
    r = propose(work, expect=503)
    assert "replaced outside ALIS" in r["detail"]


def test_explicit_reset_is_not_flagged_as_replacement(work):
    C = ctl(work)
    a = propose(work)
    work.post(f"/api/approvals/{a['id']}/reject", json={"confirm": True})
    C.reset_key()
    fresh = Services.build(C.db, C.clock, "Asia/Kolkata", key_dir=C.keys.directory).approvals
    assert fresh.keys.get()  # the reset key is known (audited), so it is accepted after a restart
    propose(work)


def test_fresh_install_key_accepted(tmp_path, clock):
    db = db_at(tmp_path / "n.db", "head")
    ctl_ = Services.build(db, clock, "Asia/Kolkata", key_dir=tmp_path / "k").approvals
    assert ctl_.keys.status()["ok"]
    db.dispose()


def legacy_row(c, status, payload):
    import uuid

    aid = str(uuid.uuid4())
    with ctl(c).db.session() as s:
        s.add(ApprovalRequest(
            id=aid, owner_id="local", action_type="calendar.create_event", account_id=None, payload=payload,
            payload_hash="0" * 64, nonce="n", signature="old-format", summary="Legacy", reversible=False,
            external=True, status=status, version=1, created_at=NOW, expires_at=NOW + timedelta(days=1),
            key_id=None))  # fmt: skip
    return aid


def test_legacy_row_message_is_not_tampering(work):
    aid = legacy_row(work, "pending", {"calendar": {"event": {"title": "x"}}})
    assert work.get(f"/api/approvals/{aid}").json()["integrity"] == "legacy"
    r = approve(work, {"id": aid, "payload_hash": "0" * 64})
    assert r.status_code == 403 and "older version" in r.json()["detail"] and "altered" not in r.json()["detail"]
    out = ctl(work).get(aid)
    assert out.status == "failed" and "older format" in out.failure_reason


def test_legacy_final_row_description_redacted_by_sweep(work):
    aid = legacy_row(work, "executed", {"calendar": {"event": {**EVENT["event"], "description": "Secret agenda"}}})
    out = ctl(work).sweep()
    assert out["redacted"] >= 1
    with ctl(work).db.session() as s:
        row = s.get(ApprovalRequest, aid)
        assert "Secret agenda" not in str(row.payload) and row.payload["calendar"]["event"]["description_sha256"]
        assert row.signature == "old-format" and row.status == "executed"  # not re-signed (not vouched for)
    assert "legacy_payload_redacted" in trail(work, aid)
    assert ctl(work).get(aid).integrity == "legacy"


def test_key_directory_fsynced_on_create(tmp_path, monkeypatch):
    from app.security import keys as K

    seen = []
    real = K._fsync_dir
    monkeypatch.setattr(K, "_fsync_dir", lambda d: seen.append(Path(d)) or real(d))
    K.KeyProvider(tmp_path / "k", lambda o: {}).get()
    assert seen == [tmp_path / "k"]


def test_resolve_keeps_original_decision_time(work, clock):
    C = ctl(work)
    C._executors[ActionType.EMAIL_SEND] = timeout
    a = propose(work)
    approve(work, a)
    decided = C.get(a["id"]).decided_at
    execute(work, a)
    clock.now = NOW + timedelta(minutes=5)
    work.post(f"/api/approvals/{a['id']}/resolve", json={"outcome": "happened", "confirm": True})
    out = C.get(a["id"])
    assert out.decided_at == decided and out.result["resolved_at"].startswith("2026") and out.status == "executed"
