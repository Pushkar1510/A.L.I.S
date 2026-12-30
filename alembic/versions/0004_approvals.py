"""Approval requests and the append-only audit trail.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-30
"""

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import app.db.base

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

STATUSES = "status IN ('pending', 'approved', 'rejected', 'expired', 'executing', 'executed', 'failed', 'cancelled')"


def upgrade() -> None:
    op.create_table(
        "approval_requests",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=True),
        sa.Column("action_type", sa.String(length=48), nullable=False),
        sa.Column("account_id", sa.String(length=36), nullable=True),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column("nonce", sa.String(length=64), nullable=False),
        sa.Column("signature", sa.String(length=64), nullable=False),
        sa.Column("summary", sa.String(length=500), nullable=False),
        sa.Column("reversible", sa.Boolean(), nullable=False),
        sa.Column("external", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("created_at", app.db.base.UTCDateTime(), nullable=False),
        sa.Column("expires_at", app.db.base.UTCDateTime(), nullable=False),
        sa.Column("decided_at", app.db.base.UTCDateTime(), nullable=True),
        sa.Column("approved_at", app.db.base.UTCDateTime(), nullable=True),
        sa.Column("executed_at", app.db.base.UTCDateTime(), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("failure_reason", sa.String(length=500), nullable=True),
        sa.CheckConstraint(STATUSES, name=op.f("ck_approval_requests_status_valid")),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="SET NULL",
                                name=op.f("fk_approval_requests_conversation_id_conversations")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_approval_requests")),
    )
    op.create_index("ix_approval_requests_owner_status", "approval_requests", ["owner_id", "status"])
    op.create_index(op.f("ix_approval_requests_conversation_id"), "approval_requests", ["conversation_id"])
    op.create_table(
        "audit_events",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("event", sa.String(length=32), nullable=False),
        sa.Column("action_type", sa.String(length=64), nullable=False),
        sa.Column("approval_id", sa.String(length=36), nullable=True),
        sa.Column("account_id", sa.String(length=36), nullable=True),
        sa.Column("conversation_id", sa.String(length=64), nullable=True),
        sa.Column("policy", sa.String(length=16), nullable=True),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", app.db.base.UTCDateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_audit_events")),
    )
    op.create_index("ix_audit_events_owner_created", "audit_events", ["owner_id", "created_at"])
    op.create_index(op.f("ix_audit_events_approval_id"), "audit_events", ["approval_id"])
    # Append-only at the database level too: no UPDATE or DELETE, whoever asks.
    op.execute("CREATE TRIGGER audit_events_no_update BEFORE UPDATE ON audit_events "
               "BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END")  # fmt: skip
    op.execute("CREATE TRIGGER audit_events_no_delete BEFORE DELETE ON audit_events "
               "BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END")  # fmt: skip


def downgrade() -> None:
    # Destroys every approval request and the whole audit trail: only with an explicit opt-in.
    if os.environ.get("ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE") != "1":
        raise RuntimeError(
            "Refusing to downgrade: this deletes all approval requests and the audit trail. Back up "
            "the database first, then set ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE=1 to proceed."
        )
    op.execute("DROP TRIGGER IF EXISTS audit_events_no_delete")
    op.execute("DROP TRIGGER IF EXISTS audit_events_no_update")
    op.drop_index(op.f("ix_audit_events_approval_id"), table_name="audit_events")
    op.drop_index("ix_audit_events_owner_created", table_name="audit_events")
    op.drop_table("audit_events")
    op.drop_index(op.f("ix_approval_requests_conversation_id"), table_name="approval_requests")
    op.drop_index("ix_approval_requests_owner_status", table_name="approval_requests")
    op.drop_table("approval_requests")
