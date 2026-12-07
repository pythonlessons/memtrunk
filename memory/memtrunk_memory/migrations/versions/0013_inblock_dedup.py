"""The in-block near-duplicate record on the injection event.

``memory_injection_event`` gains the nullable JSON column ``inblockDedup``. It holds the ids,
cosines and counts of the rows that the in-block drop removed from one delivery, or a closed skip
reason, and never recalled content. Every existing row reads NULL and nothing is backfilled.
Purely additive, so the previous application revision never touches the column. Explicit DDL,
never derived from the ORM models. PostgreSQL only, like the baseline.

The ALTER needs a short ACCESS EXCLUSIVE lock. A queued ALTER blocks every later reader of the
table until the older transactions end. So the revision stays transactional and sets
``lock_timeout`` for its own statement with ``SET LOCAL``. A wait of 3 s fails the run, the
transaction rolls back and the revision stays unstamped. The next run starts clean. ``RESET``
ends the timeout before the later revisions of the same run.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0013_inblock_dedup"
down_revision = "0012_dedup_sweep_read_indexes"
branch_labels = None
depends_on = None

TABLE = "memory_injection_event"
COLUMN = "inblockDedup"
LOCK_TIMEOUT = "3s"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    op.add_column(TABLE, sa.Column(COLUMN, sa.JSON(), nullable=True))
    op.execute("RESET lock_timeout")


def downgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    op.drop_column(TABLE, COLUMN)
    op.execute("RESET lock_timeout")
