"""Approval-key maintenance. Never prints the key itself.

    uv run python -m app.security.keytool status
    uv run python -m app.security.keytool reset --yes

`status` is strictly read-only: it opens the database read-only (no migration, no backup, no
writes), never creates or changes the key file or its directory, and reports the database's
migration revision as it is.

`reset` is the only way the key is ever replaced: the old file is kept (renamed to
approval.key.retired-xxxx), pending/approved requests are cancelled and executing ones become
outcome_unknown. Stop the server first.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from app.core.clock import system_clock
from app.core.config import get_settings
from app.db.session import Database, sqlite_file_path, sqlite_ro_uri
from app.security.keys import ApprovalKeyError, KeyProvider
from app.services.container import Services


def _head() -> str | None:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    from app.db.session import PROJECT_ROOT

    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    return ScriptDirectory.from_config(cfg).get_current_head()


def status(database_url: str, key_dir: Path) -> tuple[int, list[str]]:
    """(exit code, lines). Reads only."""
    lines: list[str] = []
    path = sqlite_file_path(database_url)
    if path is None:
        return 1, ["unavailable: status supports only a SQLite file database."]
    if not path.exists():
        return 1, [f"unavailable: no database at {path}."]
    try:
        conn = sqlite3.connect(sqlite_ro_uri(path), uri=True)
    except sqlite3.Error as exc:
        return 1, [f"unavailable: the database can't be opened read-only ({type(exc).__name__})."]
    try:
        try:
            rev = conn.execute("SELECT version_num FROM alembic_version").fetchone()
        except sqlite3.Error:
            rev = None
        current = rev[0] if rev else None
        head = _head()
        lines.append(f"database revision: {current or 'none'} (latest {head})"
                     + ("" if current == head else "; it will be migrated, after a backup, when ALIS next starts"))
        cols = {r[1] for r in conn.execute("PRAGMA table_info(approval_requests)")}

        def signed_ids(open_only: bool) -> dict[str | None, int]:
            if "key_id" not in cols:
                return {}  # before 0005: no record names its key
            q = "SELECT key_id, COUNT(*) FROM approval_requests"
            if open_only:
                q += " WHERE status IN ('pending', 'approved', 'executing', 'outcome_unknown')"
            return {k: n for k, n in conn.execute(q + " GROUP BY key_id")}

        def known_ids() -> set[str]:
            import json

            ids = {k for k in signed_ids(False) if k}
            try:
                for (d,) in conn.execute("SELECT details FROM audit_events WHERE event = 'approval_key_reset'"):
                    kid = (json.loads(d) if isinstance(d, str) else d or {}).get("key_id")
                    if kid:
                        ids.add(kid)
            except sqlite3.Error:
                pass
            return ids

        st = KeyProvider(key_dir, signed_ids, known_ids).inspect()
    finally:
        conn.close()
    lines.append(f"key: ok (key id {st['key_id']})" if st["ok"] else f"key: unavailable: {st['reason']}")
    return (0 if st["ok"] else 1), lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="keytool", description="Approval key status and explicit reset.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Show whether the approval key is usable (read-only; never shows the key).")
    r = sub.add_parser("reset", help="Replace the key; open approvals are closed.")
    r.add_argument("--yes", action="store_true", help="Confirm the reset.")
    args = ap.parse_args(argv)

    settings = get_settings()
    if args.cmd == "status":
        code, lines = status(settings.database_url, settings.token_dir)
        print("\n".join(lines))
        return code
    if not args.yes:
        print("Refusing to reset without --yes. Open approvals will be closed; the old key file is kept.")
        return 2
    db = Database(settings.database_url)
    db.migrate()  # reset writes approval records, so the schema must be current (backed up first)
    ctl = Services.build(db, system_clock(settings.timezone), settings.timezone).approvals
    try:
        out = ctl.reset_key()
    except (ApprovalKeyError, OSError) as exc:
        print(f"reset failed: {exc if isinstance(exc, ApprovalKeyError) else type(exc).__name__}")
        return 1
    print(f"Key reset. Cancelled {out['cancelled']} open request(s); {out['outcome_unknown']} marked outcome_unknown.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
