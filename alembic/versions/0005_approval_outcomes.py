"""Approval outcomes: `outcome_unknown` status, idempotency key, payload fingerprint, signing key id.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-30

Existing approval rows keep their data; the new columns start empty (such rows were signed by an
earlier format and fail closed if anyone tries to use them).
"""

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD = "status IN ('pending', 'approved', 'rejected', 'expired', 'executing', 'executed', 'failed', 'cancelled')"
NEW = ("status IN ('pending', 'approved', 'rejected', 'expired', 'executing', 'executed', 'failed', 'cancelled', "
       "'outcome_unknown')")  # fmt: skip


def require_destructive_ok(what: str) -> None:
    """Downgrades that lose records need an explicit opt-in (ALIS never downgrades on its own)."""
    if os.environ.get("ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE") != "1":
        raise RuntimeError(
            f"Refusing to downgrade: this {what}. Back up the database first, then set "
            "ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE=1 to proceed."
        )


def upgrade() -> None:
    with op.batch_alter_table("approval_requests", recreate="always") as b:
        b.drop_constraint("status_valid", type_="check")
        b.add_column(sa.Column("idempotency_key", sa.String(length=64), nullable=True))
        b.add_column(sa.Column("fingerprint", sa.String(length=64), nullable=True))
        b.add_column(sa.Column("key_id", sa.String(length=16), nullable=True))
    with op.batch_alter_table("approval_requests", recreate="always") as b:
        b.create_check_constraint("status_valid", NEW)
        b.create_index(op.f("ix_approval_requests_fingerprint"), ["fingerprint"])


def downgrade() -> None:
    require_destructive_ok("rewrites approval records (requests whose outcome is unknown become 'failed')")
    op.execute("UPDATE approval_requests SET status = 'failed', failure_reason = 'Outcome unknown (downgraded)' "
               "WHERE status = 'outcome_unknown'")  # fmt: skip
    with op.batch_alter_table("approval_requests", recreate="always") as b:
        b.drop_index(op.f("ix_approval_requests_fingerprint"))
        b.drop_constraint("status_valid", type_="check")
        b.drop_column("key_id")
        b.drop_column("fingerprint")
        b.drop_column("idempotency_key")
    with op.batch_alter_table("approval_requests", recreate="always") as b:
        b.create_check_constraint("status_valid", OLD)
