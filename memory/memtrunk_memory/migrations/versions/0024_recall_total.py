"""The recall totals: one counts-only row for each user.

Creates ``memory_recall_total``. One row holds the number of recalls of a user, the number of
probable retrieval misses and the time when counting started. Each memory service process adds
its counts with one upsert at a fixed interval, so a restart no longer resets the totals. The row
holds only counts and a timestamp, never a query, a project or a memory id. The table has no
foreign key. Purely additive, so the previous application revision never touches it. Explicit DDL,
never derived from the ORM models. PostgreSQL only, like the baseline.

Revision ID: 0024_recall_total
Revises: 0023_hidden_row_marker_index
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0024_recall_total"
down_revision = "0023_hidden_row_marker_index"
branch_labels = None
depends_on = None

TABLE = "memory_recall_total"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.create_table(
        TABLE,
        sa.Column("userId", sa.String(), nullable=False),
        sa.Column("totalRecalls", sa.BigInteger(), server_default="0", nullable=False),
        sa.Column("totalProbableMisses", sa.BigInteger(), server_default="0", nullable=False),
        sa.Column("since", sa.String(), nullable=False),
        sa.Column("updatedAt", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("userId"),
    )


def downgrade() -> None:
    op.drop_table(TABLE)
