"""Engine, sessions and database initialisation."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


def describe(exc: BaseException) -> str:
    """A safe classification of a database error: exception classes only, never values or SQL text."""
    orig = getattr(exc, "orig", None)
    return f"{type(exc).__name__}" + (f" ({type(orig).__module__}.{type(orig).__name__})" if orig is not None else "")


class StorageError(Exception):
    """The database could not complete an operation. Nothing was partially applied."""


class BackupError(StorageError):
    """A pre-migration backup could not be made or failed validation; nothing was migrated."""


def sqlite_file_path(url: str) -> Path | None:
    """The file behind a `sqlite:///` URL, or None (memory, URI-style or non-SQLite URLs)."""
    if not url.startswith("sqlite:///"):
        return None
    path = url.split("///", 1)[1]
    if not path or path == ":memory:" or path.startswith("file:"):
        return None
    return Path(path)


def sqlite_ro_uri(path: Path) -> str:
    """A read-only SQLite URI with the path percent-encoded (`?`, `#`, `%` and spaces are safe)."""
    from urllib.parse import quote

    return f"file:{quote(str(Path(path).resolve()))}?mode=ro"


def validate_backup(path: Path) -> str | None:
    """None if `path` is a sound SQLite database (integrity_check and foreign_key_check), else why not."""
    import sqlite3

    try:
        conn = sqlite3.connect(sqlite_ro_uri(path), uri=True)
        try:
            integrity = conn.execute("PRAGMA integrity_check").fetchall()
            if integrity != [("ok",)]:
                return "integrity_check failed"
            if conn.execute("PRAGMA foreign_key_check").fetchall():
                return "foreign_key_check found violations"
            conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return f"not a readable SQLite database ({type(exc).__name__})"
    return None


SIDECARS = ("-wal", "-shm", "-journal")
AUTO = "auto"  # automatic backups are named <stem>-auto-<label>-<stamp>.db; only those are rotated


def _unlink_with_sidecars(path: Path) -> None:
    for suffix in ("", *SIDECARS):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def make_engine(url: str, echo: bool = False) -> Engine:
    connect_args = {}
    if url.startswith("sqlite"):
        connect_args = {"check_same_thread": False, "timeout": 15}
        path = url.split("///", 1)[-1]
        if path and path != ":memory:" and not path.startswith("file:"):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    # hide_parameters: bound values (email text, recipients, payloads) never appear in error
    # messages or echo logs, only the SQL with placeholders.
    engine = create_engine(url, echo=echo, connect_args=connect_args, hide_parameters=True)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=15000")
            cur.close()

    return engine


class Database:
    def __init__(self, url: str, echo: bool = False) -> None:
        self.url = url
        self.engine = make_engine(url, echo)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """One transaction: commits on success, rolls back on any error.

        Database errors are re-raised as StorageError so callers never report a change
        that was not committed.
        """
        session = self._sessions()
        try:
            yield session
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error("Database error: %s", describe(exc))
            raise StorageError("The database could not complete that operation.") from exc
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    def migrate(self, backup: bool = True) -> Path | None:
        """Bring the schema to the latest Alembic revision (upgrade only, never downgrade).

        Before applying pending migrations to an existing SQLite file, a consistent copy is saved to
        `<db dir>/backups/` (mode 0600; the newest 5 are kept). Returns the backup path, if any."""
        from alembic.config import Config
        from alembic.runtime.migration import MigrationContext
        from alembic.script import ScriptDirectory

        from alembic import command

        cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
        cfg.set_main_option("sqlalchemy.url", self.url)
        saved = None
        if backup:
            with self.engine.connect() as conn:
                current = MigrationContext.configure(conn).get_current_revision()
            head = ScriptDirectory.from_config(cfg).get_current_head()
            if current is not None and current != head:
                saved = self.backup(f"before-{current}-to-{head}")
        with self.engine.begin() as conn:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, "head")
        return saved

    def backup(self, label: str, keep: int = 5) -> Path | None:
        """A validated, consistent copy of a file database. None for non-file databases.

        - Copied with the SQLite online backup API from a read-only connection, so committed data
          still in the WAL is included and open connections are fine.
        - Written to a private temporary name, switched to rollback-journal mode (a single
          self-contained file, no -wal/-shm), checked with integrity_check and foreign_key_check,
          and only then renamed into place. A failure removes the partial copy, keeps every
          existing backup and raises BackupError (so a migration is not attempted).
        - Rotation happens only after that, removes only automatic backups (`<stem>-auto-*.db`,
          oldest by modification time first) with their sidecars, and always keeps the newest
          `keep` valid ones. Manual backups and invalid files are never deleted."""
        import os
        import sqlite3
        from datetime import UTC, datetime

        path = sqlite_file_path(self.url)
        if path is None or not path.exists():
            return None
        folder = path.parent / "backups"
        folder.mkdir(mode=0o700, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        safe_label = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)[:60]
        target = folder / f"{path.stem}-{AUTO}-{safe_label}-{stamp}.db"
        tmp = folder / f".{target.name}.partial"
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
            src = sqlite3.connect(sqlite_ro_uri(path), uri=True)
            try:
                dst = sqlite3.connect(tmp)
                try:
                    src.backup(dst)
                    dst.execute("PRAGMA journal_mode=DELETE")  # self-contained copy without sidecars
                    dst.commit()
                finally:
                    dst.close()
            finally:
                src.close()
            problem = validate_backup(tmp)
            if problem:
                raise BackupError(f"The pre-migration backup failed validation ({problem}); nothing was migrated.")
            os.replace(tmp, target)
            dfd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except BackupError:
            _unlink_with_sidecars(tmp)
            raise
        except (OSError, sqlite3.Error) as exc:
            _unlink_with_sidecars(tmp)
            raise BackupError(f"The pre-migration backup could not be made ({type(exc).__name__}); nothing was migrated.") from None
        self._rotate(folder, path.stem, keep)
        logger.info("Database backed up before migration: %s", target.name)
        return target

    @staticmethod
    def _rotate(folder: Path, stem: str, keep: int) -> None:
        autos = sorted(folder.glob(f"{stem}-{AUTO}-*.db"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        valid = 0
        for p in autos:
            if validate_backup(p) is not None:
                continue  # never deleted (and never counted): left for you to inspect
            valid += 1
            if valid > keep:
                _unlink_with_sidecars(p)

    def dispose(self) -> None:
        self.engine.dispose()
