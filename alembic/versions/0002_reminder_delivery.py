"""Reminder delivery: scheduler state, delivery history, snooze/dismiss operations.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import app.db.base

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_STATUS = "status IN ('pending', 'triggered', 'dismissed', 'cancelled')"
NEW_STATUS = "status IN ('pending', 'delivering', 'delivered', 'dismissed', 'cancelled', 'missed', 'failed')"
OLD_ACTION = "action IN ('create', 'update', 'complete', 'cancel', 'delete')"
NEW_ACTION = "action IN ('create', 'update', 'complete', 'cancel', 'delete', 'snooze', 'dismiss')"


def upgrade() -> None:
    # SQLite cannot alter CHECK constraints in place: batch mode rebuilds the table.
    with op.batch_alter_table("reminders", recreate="always") as b:
        b.drop_constraint("status_valid", type_="check")
        b.add_column(sa.Column("original_scheduled_at", app.db.base.UTCDateTime(), nullable=True))
        b.add_column(sa.Column("next_attempt_at", app.db.base.UTCDateTime(), nullable=True))
        b.add_column(sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"))
        b.add_column(sa.Column("last_error", sa.Text(), nullable=True))
        b.add_column(sa.Column("claimed_at", app.db.base.UTCDateTime(), nullable=True))
        b.add_column(sa.Column("delivered_at", app.db.base.UTCDateTime(), nullable=True))
        b.add_column(sa.Column("dismissed_at", app.db.base.UTCDateTime(), nullable=True))
    # Existing data: nothing was ever delivered before this phase, so 'triggered' cannot be
    # trusted as "delivered"; there is no code that set it, but map it conservatively.
    op.execute("UPDATE reminders SET status = 'pending' WHERE status = 'triggered'")
    op.execute("UPDATE reminders SET original_scheduled_at = scheduled_at")
    op.execute("UPDATE reminders SET next_attempt_at = scheduled_at WHERE status = 'pending'")
    with op.batch_alter_table("reminders", recreate="always") as b:
        b.create_check_constraint("status_valid", NEW_STATUS)
        b.create_index("ix_reminders_status_next_attempt", ["status", "next_attempt_at"])

    with op.batch_alter_table("operations", recreate="always") as b:
        b.drop_constraint("action_valid", type_="check")
        b.create_check_constraint("action_valid", NEW_ACTION)

    op.create_table(
        "reminder_deliveries",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("reminder_id", sa.Integer(), nullable=False),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("notification_id", sa.String(length=64), nullable=True),
        sa.Column("due_at", app.db.base.UTCDateTime(), nullable=False),
        sa.Column("started_at", app.db.base.UTCDateTime(), nullable=False),
        sa.Column("finished_at", app.db.base.UTCDateTime(), nullable=True),
        sa.CheckConstraint(
            "outcome IN ('delivered', 'failed', 'interrupted', 'missed')",
            name=op.f("ck_reminder_deliveries_outcome_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["reminder_id"], ["reminders.id"],
            name=op.f("fk_reminder_deliveries_reminder_id_reminders"), ondelete="CASCADE",
        ),  # fmt: skip
        sa.PrimaryKeyConstraint("id", name=op.f("pk_reminder_deliveries")),
    )
    op.create_index("ix_reminder_deliveries_reminder", "reminder_deliveries", ["reminder_id", "id"])


def downgrade() -> None:
    op.drop_index("ix_reminder_deliveries_reminder", table_name="reminder_deliveries")
    op.drop_table("reminder_deliveries")
    with op.batch_alter_table("operations", recreate="always") as b:
        b.drop_constraint("action_valid", type_="check")
    op.execute("DELETE FROM operations WHERE action IN ('snooze', 'dismiss')")
    with op.batch_alter_table("operations", recreate="always") as b:
        b.create_check_constraint("action_valid", OLD_ACTION)
    with op.batch_alter_table("reminders", recreate="always") as b:
        b.drop_index("ix_reminders_status_next_attempt")
        b.drop_constraint("status_valid", type_="check")
    op.execute("UPDATE reminders SET status = 'triggered' WHERE status IN ('delivered', 'delivering')")
    op.execute("UPDATE reminders SET status = 'cancelled' WHERE status IN ('missed', 'failed')")
    with op.batch_alter_table("reminders", recreate="always") as b:
        for col in ("dismissed_at", "delivered_at", "claimed_at", "last_error", "attempts", "next_attempt_at",
                    "original_scheduled_at"):  # fmt: skip
            b.drop_column(col)
        b.create_check_constraint("status_valid", OLD_STATUS)
