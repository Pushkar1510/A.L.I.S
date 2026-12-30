"""External (Google) accounts: no secrets, only a credential reference.

Revision ID: 0003
Revises: 0002
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import app.db.base

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "external_accounts",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("provider", sa.String(length=16), nullable=False),
        sa.Column("label", sa.String(length=16), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("credential_ref", sa.String(length=128), nullable=True),
        sa.Column("scopes", sa.JSON(), nullable=False),
        sa.Column("timezone", sa.String(length=64), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", app.db.base.UTCDateTime(), nullable=False),
        sa.Column("last_connected_at", app.db.base.UTCDateTime(), nullable=True),
        sa.Column("updated_at", app.db.base.UTCDateTime(), nullable=False),
        sa.CheckConstraint("provider IN ('google')", name=op.f("ck_external_accounts_provider_valid")),
        sa.CheckConstraint("label IN ('work', 'personal')", name=op.f("ck_external_accounts_label_valid")),
        sa.CheckConstraint(
            "status IN ('connected', 'expired', 'revoked', 'disconnected', 'error')",
            name=op.f("ck_external_accounts_status_valid"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_external_accounts")),
        sa.UniqueConstraint("owner_id", "provider", "label", name="uq_external_accounts_owner_provider_label"),
    )
    op.create_index("ix_external_accounts_owner_status", "external_accounts", ["owner_id", "status"])


def downgrade() -> None:
    op.drop_index("ix_external_accounts_owner_status", table_name="external_accounts")
    op.drop_table("external_accounts")
