"""Database-enforced guard against duplicate in-flight external actions (H-1).

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-30

A partial UNIQUE index allows at most one `executing` / `outcome_unknown` request per identical
(owner, fingerprint). No rows are changed. If an existing database already holds such duplicates
(possible only before this fix), the upgrade stops with a clear message instead of guessing which
one happened; the pre-migration backup is kept.
"""

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

WHERE = "fingerprint IS NOT NULL AND status IN ('executing', 'outcome_unknown')"
NAME = "uq_approval_requests_inflight_fingerprint"


def upgrade() -> None:
    dup = op.get_bind().execute(sa.text(
        f"SELECT COUNT(*) FROM (SELECT 1 FROM approval_requests WHERE {WHERE} "
        "GROUP BY owner_id, fingerprint HAVING COUNT(*) > 1)")).scalar()  # fmt: skip
    if dup:
        raise RuntimeError(
            f"{dup} identical action(s) are in flight more than once (executing or outcome unknown). "
            "Resolve them with the previous version of ALIS (POST /api/approvals/{id}/resolve), then upgrade."
        )
    op.create_index(NAME, "approval_requests", ["owner_id", "fingerprint"], unique=True, sqlite_where=sa.text(WHERE))


def downgrade() -> None:
    # Removes a safety guard but no data; still opt-in, like every downgrade of the approval tables.
    if os.environ.get("ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE") != "1":
        raise RuntimeError("Refusing to downgrade: this removes the duplicate-execution guard. "
                           "Set ALIS_ALLOW_DESTRUCTIVE_DOWNGRADE=1 to proceed.")  # fmt: skip
    op.drop_index(NAME, table_name="approval_requests")
