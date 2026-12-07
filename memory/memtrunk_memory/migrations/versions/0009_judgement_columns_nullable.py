"""Six ``memory_usefulness_judgement`` columns become nullable, as the models always declared them.

The 0001 baseline copied ``memoryId``, ``digestId``, ``memoryChars``, ``requestChars``,
``replyChars`` and ``followupChars`` as NOT NULL from the single-memory table the gateway history
created first, while the models (and the SQLite test schema built from them) declare all six
nullable. The multi-item judge writes one row per event and puts the judged items in
``memory_usefulness_label``, so the row names no one memory and never sets ``memoryId``,
``digestId`` or ``memoryChars``: on PostgreSQL every live judgement INSERT failed with a NOT NULL
violation. The three character counts are nullable in the earlier table this contract came from.
Existing rows keep their values and nothing is backfilled. Explicit DDL, never derived from the
ORM models. PostgreSQL only, like the baseline; dropping NOT NULL is a catalog change and scans
nothing. ``taxonomyVersion`` stays NOT NULL: every writer sets it, and the models now say so.

The downgrade puts NOT NULL back and refuses while any row holds NULL in one of the six columns,
rather than inventing an id or a count for evidence that has none.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0009_judgement_columns_nullable"
down_revision = "0008_admin_memory_layers"
branch_labels = None
depends_on = None

TABLE = "memory_usefulness_judgement"
COLUMNS = ("memoryId", "digestId", "memoryChars", "requestChars", "replyChars", "followupChars")


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    for column in COLUMNS:
        op.alter_column(TABLE, column, existing_type=sa.Integer(), nullable=True)


def downgrade() -> None:
    nulls = (
        op.get_bind()
        .execute(
            sa.text(
                f"SELECT COUNT(*) FROM {TABLE} WHERE "
                + " OR ".join(f'"{column}" IS NULL' for column in COLUMNS)
            )
        )
        .scalar_one()
    )
    if nulls:
        raise RuntimeError(
            f"{nulls} {TABLE} row(s) hold NULL in {', '.join(COLUMNS)}; NOT NULL would reject "
            "them and filling a value would falsify what the judge recorded. Delete or "
            "re-judge those rows deliberately, then downgrade again."
        )
    for column in COLUMNS:
        op.alter_column(TABLE, column, existing_type=sa.Integer(), nullable=False)
