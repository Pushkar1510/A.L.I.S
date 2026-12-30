"""Database layer and services: schema, CRUD, validation, timezones, undo, failures, persistence."""

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import OperationalError

from app.db.base import UTCDateTime
from app.db.models import Operation, ProposalStatus, PendingProposal, Task
from app.db.session import Database, StorageError
from app.nlu.intents import Intent
from app.nlu.proposals import ActionProposal
from app.services.container import Services
from app.services.errors import ConflictError, InvalidOperationError, NotFoundError
from app.services.schemas import ReminderCreate, ReminderUpdate, TaskCreate, TaskFilter, TaskUpdate

from .conftest import KOLKATA, NOW


class Clock:
    def __init__(self, t=NOW):
        self.now = t

    def __call__(self):
        return self.now


@pytest.fixture
def db(_isolated_database):
    d = Database(_isolated_database)
    d.migrate()
    yield d
    d.dispose()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def svc(db, clock):
    return Services.build(db, clock, "Asia/Kolkata")


# ------------------------------------------------------------------ database creation


def test_migration_creates_all_tables_and_indexes(db):
    insp = inspect(db.engine)
    tables = set(insp.get_table_names())
    assert {"conversations", "messages", "tasks", "reminders", "pending_proposals", "operations", "alembic_version"} <= tables
    idx = {i["name"] for i in insp.get_indexes("tasks")}
    assert {"ix_tasks_owner_status", "ix_tasks_owner_due_date"} <= idx
    fks = insp.get_foreign_keys("reminders")
    assert fks[0]["referred_table"] == "tasks" and fks[0]["options"].get("ondelete") == "SET NULL"


def test_migrations_match_models(db):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from app.db.base import Base

    with db.engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


def test_migrate_is_idempotent(db):
    db.migrate()
    db.migrate()


def test_sqlite_pragmas(db):
    with db.engine.connect() as c:
        assert c.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert c.execute(text("PRAGMA journal_mode")).scalar() == "wal"


def test_utc_column_rejects_naive_datetimes():
    with pytest.raises(ValueError):
        UTCDateTime().process_bind_param(datetime(2026, 1, 1), None)
    stored = UTCDateTime().process_bind_param(datetime(2026, 1, 1, 10, tzinfo=KOLKATA), None)
    assert stored == datetime(2026, 1, 1, 4, 30)


def test_check_constraint_blocks_invalid_status(db):
    with pytest.raises(StorageError), db.session() as s:
        s.execute(text("INSERT INTO tasks (owner_id, title, status, priority, timezone, created_at, updated_at) "
                       "VALUES ('local', 'x', 'bogus', 'normal', 'UTC', '2026-01-01', '2026-01-01')"))  # fmt: skip


# ------------------------------------------------------------------ tasks


def test_create_and_get_task(svc):
    r = svc.tasks.create(TaskCreate(title="  Finish   report ", due_date=date(2027, 1, 1), due_time=time(17)))
    t = svc.tasks.get(r.task.id)
    assert t.title == "Finish report" and t.status == "pending" and t.priority == "normal"
    assert t.timezone == "Asia/Kolkata"
    assert t.due_at == datetime(2027, 1, 1, 11, 30, tzinfo=UTC)  # 17:00 IST
    assert t.created_at.tzinfo is not None and r.operation_id


def test_task_due_time_requires_date():
    with pytest.raises(ValueError):
        TaskCreate(title="x", due_time=time(9))


def test_task_validation_rejects_bad_input():
    for bad in ({"title": ""}, {"title": "x" * 201}, {"title": "x", "priority": "extreme"},
                {"title": "x", "timezone": "Mars/Base"}, {"title": "x", "sql": "DROP TABLE tasks"}):  # fmt: skip
        with pytest.raises(ValueError):
            TaskCreate(**bad)


def test_update_task_and_priority(svc):
    tid = svc.tasks.create(TaskCreate(title="Deploy")).task.id
    svc.tasks.update(tid, TaskUpdate(title="Deploy v2", due_date=date(2027, 1, 4)))
    svc.tasks.set_priority(tid, "urgent")
    t = svc.tasks.get(tid)
    assert (t.title, str(t.due_date), t.priority) == ("Deploy v2", "2027-01-04", "urgent")


def test_update_noop_records_no_operation(svc):
    tid = svc.tasks.create(TaskCreate(title="Deploy", priority="high")).task.id
    assert svc.tasks.set_priority(tid, "high").operation_id is None


def test_update_requires_changes():
    with pytest.raises(ValueError):
        TaskUpdate()
    with pytest.raises(ValueError):
        TaskUpdate(title=None)


def test_complete_cancel_delete(svc, clock):
    a = svc.tasks.create(TaskCreate(title="A")).task.id
    b = svc.tasks.create(TaskCreate(title="B")).task.id
    c = svc.tasks.create(TaskCreate(title="C")).task.id
    done = svc.tasks.complete(a).task
    assert done.status == "completed" and done.completed_at == NOW
    with pytest.raises(ConflictError):
        svc.tasks.complete(a)
    assert svc.tasks.cancel(b).task.status == "cancelled"
    with pytest.raises(ConflictError):
        svc.tasks.complete(b)
    svc.tasks.delete(c)
    with pytest.raises(NotFoundError):
        svc.tasks.get(c)


def test_filters(svc):
    svc.tasks.create(TaskCreate(title="Soon", due_date=date(2026, 12, 31), priority="urgent"))
    svc.tasks.create(TaskCreate(title="Later", due_date=date(2027, 2, 1)))
    svc.tasks.create(TaskCreate(title="Undated"))
    done = svc.tasks.create(TaskCreate(title="Done", due_date=date(2026, 12, 30))).task.id
    svc.tasks.complete(done)
    titles = lambda f: [t.title for t in svc.tasks.list(f)]  # noqa: E731
    assert titles(TaskFilter(status=["pending"])) == ["Soon", "Later", "Undated"]
    assert titles(TaskFilter(priority=["urgent"])) == ["Soon"]
    assert titles(TaskFilter(status=["pending"], due_to=date(2027, 1, 3), include_undated=False)) == ["Soon"]
    assert titles(TaskFilter(due_from=date(2027, 1, 1), include_undated=False)) == ["Later"]
    assert titles(TaskFilter(q="und")) == ["Undated"]


def test_search_is_parameterised(svc):
    svc.tasks.create(TaskCreate(title="Safe"))
    assert svc.tasks.list(TaskFilter(q="'; DROP TABLE tasks; --")) == []
    assert len(svc.tasks.list()) == 1


def test_duplicate_titles_allowed_and_both_found(svc):
    svc.tasks.create(TaskCreate(title="Write report"))
    svc.tasks.create(TaskCreate(title="Write report"))
    assert len(svc.tasks.find("report")) == 2


def test_request_id_prevents_duplicate_creation(svc):
    a = svc.tasks.create(TaskCreate(title="Once", request_id="req-1"))
    b = svc.tasks.create(TaskCreate(title="Once", request_id="req-1"))
    assert a.created and not b.created and a.task.id == b.task.id
    assert len(svc.tasks.list()) == 1


# ------------------------------------------------------------------ reminders


def test_reminder_local_time_and_timezone(svc):
    r = svc.reminders.create(ReminderCreate(title="Call Rahul", scheduled_at=datetime(2026, 12, 30, 9))).reminder
    assert r.scheduled_at == datetime(2026, 12, 30, 3, 30, tzinfo=UTC)
    assert r.scheduled_local == datetime(2026, 12, 30, 9, tzinfo=KOLKATA)
    assert r.status == "pending"


def test_reminder_aware_and_other_timezone(svc):
    r = svc.reminders.create(ReminderCreate(
        title="NY call", scheduled_at=datetime(2027, 7, 1, 9), timezone="America/New_York")).reminder  # fmt: skip
    assert r.scheduled_at == datetime(2027, 7, 1, 13, tzinfo=UTC)  # EDT = UTC-4
    aware = svc.reminders.create(ReminderCreate(
        title="UTC", scheduled_at=datetime(2026, 12, 30, 12, tzinfo=UTC))).reminder  # fmt: skip
    assert aware.scheduled_local.hour == 17 and aware.scheduled_local.minute == 30


@pytest.mark.parametrize("when", [datetime(2026, 12, 29, 9), datetime(2026, 12, 29, 10), datetime(2020, 1, 1)])
def test_past_reminder_rejected(svc, when):
    with pytest.raises(InvalidOperationError):
        svc.reminders.create(ReminderCreate(title="x", scheduled_at=when))
    assert svc.reminders.list() == []


def test_reminder_in_dst_gap_rejected(svc):
    with pytest.raises(InvalidOperationError, match="doesn't exist"):
        svc.reminders.create(ReminderCreate(title="x", scheduled_at=datetime(2027, 3, 14, 2, 30), timezone="America/New_York"))


def test_reminder_task_association(svc):
    tid = svc.tasks.create(TaskCreate(title="Report", due_date=date(2027, 1, 1))).task.id
    r = svc.reminders.create(ReminderCreate(title="Report", scheduled_at=datetime(2026, 12, 31, 9), task_id=tid)).reminder
    assert r.task_id == tid
    with pytest.raises(InvalidOperationError):
        svc.reminders.create(ReminderCreate(title="x", scheduled_at=datetime(2026, 12, 31, 9), task_id=999))
    svc.tasks.delete(tid)
    assert svc.reminders.get(r.id).task_id is None  # FK ON DELETE SET NULL


def test_reminder_update_cancel_and_list(svc, clock):
    r = svc.reminders.create(ReminderCreate(title="Call", scheduled_at=datetime(2026, 12, 30, 9))).reminder
    moved = svc.reminders.update(r.id, ReminderUpdate(scheduled_at=datetime(2026, 12, 30, 11))).reminder
    assert moved.scheduled_local.hour == 11
    with pytest.raises(InvalidOperationError):
        svc.reminders.update(r.id, ReminderUpdate(scheduled_at=datetime(2026, 12, 1, 9)))
    assert [x.id for x in svc.reminders.list(upcoming_only=True)] == [r.id]
    svc.reminders.cancel(r.id)
    assert svc.reminders.list(upcoming_only=True) == []
    with pytest.raises(ConflictError):
        svc.reminders.cancel(r.id)
    with pytest.raises(ConflictError):
        svc.reminders.update(r.id, ReminderUpdate(title="edit cancelled"))


def test_reminder_cannot_be_marked_triggered():
    # Phase 5: delivery exists now, but only the scheduler may record it (message updated from
    # "delivery is not implemented"; the rule is stricter: no delivery state can be set by hand).
    for status in ("triggered", "delivered", "delivering", "dismissed", "missed", "failed"):
        with pytest.raises(ValueError, match="managed by the scheduler"):
            ReminderUpdate(status=status)


def test_past_reminders_not_upcoming(svc, clock):
    svc.reminders.create(ReminderCreate(title="Soon", scheduled_at=datetime(2026, 12, 29, 11)))
    clock.now = NOW + timedelta(hours=2)
    assert svc.reminders.list(upcoming_only=True) == []
    assert len(svc.reminders.list()) == 1  # still stored, still "pending": never claimed as triggered


# ------------------------------------------------------------------ undo


def test_undo_create(svc):
    r = svc.tasks.create(TaskCreate(title="Oops"))
    op = svc.tasks.undo(r.operation_id)
    assert op.undone_at is not None
    with pytest.raises(NotFoundError):
        svc.tasks.get(r.task.id)


def test_undo_delete_restores_same_record_and_links(svc):
    t = svc.tasks.create(TaskCreate(title="Keep", priority="high", due_date=date(2027, 1, 2))).task
    rem = svc.reminders.create(ReminderCreate(title="Keep", scheduled_at=datetime(2026, 12, 31, 9), task_id=t.id)).reminder
    d = svc.tasks.delete(t.id)
    svc.tasks.undo(d.operation_id)
    back = svc.tasks.get(t.id)
    assert back.model_dump() == t.model_dump()
    assert svc.reminders.get(rem.id).task_id == t.id


def test_undo_completion(svc):
    tid = svc.tasks.create(TaskCreate(title="Done?")).task.id
    c = svc.tasks.complete(tid)
    svc.tasks.undo(c.operation_id)
    t = svc.tasks.get(tid)
    assert t.status == "pending" and t.completed_at is None


def test_undo_update(svc):
    tid = svc.tasks.create(TaskCreate(title="Old", due_date=date(2027, 1, 1))).task.id
    u = svc.tasks.update(tid, TaskUpdate(title="New", due_date=date(2027, 2, 1), priority="urgent"))
    svc.tasks.undo(u.operation_id)
    t = svc.tasks.get(tid)
    assert (t.title, str(t.due_date), t.priority) == ("Old", "2027-01-01", "normal")


def test_undo_twice_refused(svc):
    r = svc.tasks.create(TaskCreate(title="x"))
    svc.tasks.undo(r.operation_id)
    with pytest.raises(ConflictError, match="already been undone"):
        svc.tasks.undo(r.operation_id)


def test_undo_refused_when_superseded(svc):
    tid = svc.tasks.create(TaskCreate(title="x")).task.id
    first = svc.tasks.update(tid, TaskUpdate(title="y"))
    svc.tasks.update(tid, TaskUpdate(title="z"))
    with pytest.raises(ConflictError, match="later change"):
        svc.tasks.undo(first.operation_id)
    assert svc.tasks.get(tid).title == "z"


def test_undo_last_and_nothing_to_undo(svc):
    with pytest.raises(NotFoundError):
        svc.tasks.undo_last(None)
    svc.tasks.create(TaskCreate(title="a"))
    b = svc.tasks.create(TaskCreate(title="b"))
    op = svc.tasks.undo_last(None)
    assert op.entity_id == b.task.id


def test_undo_reminder_cancel(svc):
    r = svc.reminders.create(ReminderCreate(title="r", scheduled_at=datetime(2026, 12, 30, 9))).reminder
    c = svc.reminders.cancel(r.id)
    svc.tasks.undo(c.operation_id)
    assert svc.reminders.get(r.id).status == "pending"


def test_failed_undo_marks_nothing(svc, db, monkeypatch):
    r = svc.tasks.create(TaskCreate(title="x"))
    _fail_commits(monkeypatch)
    with pytest.raises(StorageError):
        svc.tasks.undo(r.operation_id)
    monkeypatch.undo()
    with db.session() as s:
        assert s.get(Operation, r.operation_id).undone_at is None
    assert svc.tasks.get(r.task.id).title == "x"


# ------------------------------------------------------------------ database failures


def _fail_commits(monkeypatch):
    from sqlalchemy.orm import Session

    def boom(self):
        raise OperationalError("COMMIT", {}, Exception("disk I/O error"))

    monkeypatch.setattr(Session, "commit", boom)


def test_failed_write_is_rolled_back(svc, db, monkeypatch):
    _fail_commits(monkeypatch)
    with pytest.raises(StorageError):
        svc.tasks.create(TaskCreate(title="lost"))
    monkeypatch.undo()
    assert svc.tasks.list() == []
    with db.session() as s:
        assert s.scalars(select(Operation)).all() == []  # no orphan history either


def test_unreachable_database_raises_storage_error(tmp_path):
    bad = Database(f"sqlite:///{tmp_path}/missing/dir/../../x.db")
    bad.engine.dispose()
    from sqlalchemy import create_engine

    bad.engine = create_engine("sqlite:////proc/forbidden.db")
    bad._sessions.configure(bind=bad.engine)
    svc = Services.build(bad, Clock(), "Asia/Kolkata")
    with pytest.raises(StorageError):
        svc.tasks.list()


# ------------------------------------------------------------------ persistence across restart


def test_data_survives_restart(_isolated_database, clock):
    db1 = Database(_isolated_database)
    db1.migrate()
    s1 = Services.build(db1, clock, "Asia/Kolkata")
    tid = s1.tasks.create(TaskCreate(title="Survivor")).task.id
    s1.conversations.add_message("c1", "user", "hello")
    s1.pending.set("c1", ActionProposal(intent=Intent.CREATE_REMINDER, title="x", timezone="Asia/Kolkata"), NOW)
    db1.dispose()

    db2 = Database(_isolated_database)
    db2.migrate()
    s2 = Services.build(db2, clock, "Asia/Kolkata")
    assert s2.tasks.get(tid).title == "Survivor"
    assert [m.content for m in s2.conversations.history("c1")] == ["hello"]
    assert s2.pending.get("c1", NOW).title == "x"
    db2.dispose()


# ------------------------------------------------------------------ pending proposals


def _proposal(title="t"):
    return ActionProposal(intent=Intent.CREATE_REMINDER, title=title, timezone="Asia/Kolkata", missing_fields=["due_time"])


def test_pending_expiry_matches_15_minutes(svc, db):
    svc.pending.set("c", _proposal(), NOW)
    assert svc.pending.get("c", NOW + timedelta(minutes=15)) is not None
    assert svc.pending.get("c", NOW + timedelta(minutes=15, seconds=1)) is None
    assert svc.pending.get("c", NOW) is None  # marked expired, never revived
    with db.session() as s:
        assert s.scalars(select(PendingProposal.status)).all() == [ProposalStatus.EXPIRED]


def test_pending_one_per_conversation_and_isolated(svc):
    svc.pending.set("a", _proposal("first"), NOW)
    svc.pending.set("a", _proposal("second"), NOW)
    svc.pending.set("b", _proposal("other"), NOW)
    assert svc.pending.get("a", NOW).title == "second"
    assert svc.pending.get("b", NOW).title == "other"
    assert len(svc.pending) == 2
    svc.pending.clear("a")
    assert svc.pending.get("a", NOW) is None and svc.pending.get("b", NOW) is not None


def test_pending_payload_is_revalidated(svc, db):
    svc.pending.set("c", _proposal(), NOW)
    with db.session() as s:
        row = s.scalars(select(PendingProposal)).one()
        row.payload = {"intent": "drop_database", "timezone": "UTC"}  # tampered / unknown
    assert svc.pending.get("c", NOW) is None


def test_other_owner_cannot_read_conversation_or_proposal(db, clock):
    mine = Services.build(db, clock, "Asia/Kolkata", owner_id="local")
    theirs = Services.build(db, clock, "Asia/Kolkata", owner_id="someone-else")
    mine.conversations.add_message("private", "user", "secret plans")
    mine.pending.set("private", _proposal("secret"), NOW)
    tid = mine.tasks.create(TaskCreate(title="secret task")).task.id
    assert theirs.conversations.history("private") == []
    assert theirs.pending.get("private", NOW) is None
    with pytest.raises(NotFoundError):
        theirs.conversations.get("private")
    with pytest.raises(NotFoundError):
        theirs.tasks.get(tid)
    with pytest.raises(NotFoundError):
        theirs.conversations.add_message("private", "user", "hijack")
    assert theirs.tasks.list() == []
