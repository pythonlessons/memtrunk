"""The later chances of a dead consolidation job.

``consolidation_job`` gains three columns. ``reviveCount`` counts the times a dead job became
claimable again. It is NOT NULL with the constant server default 0. ``deadAt`` is the time of the
last death and ``reviveNotBefore`` is the time of the next chance. Both are nullable. A job that
was dead before this revision has both NULL, so it is due at once, and the worker takes a limited
number of such jobs in each tick. Purely additive, so the previous application revision never
touches the columns. Explicit DDL, never derived from the ORM models. PostgreSQL only, like the
baseline.

The revision rewrites no table and builds no index. The index on ``status`` and
``nextAttemptAt`` serves the read of the dead jobs.

The ALTER needs a short ACCESS EXCLUSIVE lock on ``consolidation_job``. A queued ALTER blocks
every later reader of the table until the older transactions end. So the revision stays
transactional and sets ``lock_timeout`` for its own statements with ``SET LOCAL``. A wait of 3 s
fails the run, the transaction rolls back and the revision stays unstamped. The next run starts
clean. ``RESET`` ends the timeout before the later revisions of the same run.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0026_consolidation_job_revive"
down_revision = "0025_facts_hnsw_index"
branch_labels = None
depends_on = None

TABLE = "consolidation_job"
LOCK_TIMEOUT = "3s"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    op.add_column(
        TABLE,
        sa.Column("reviveCount", sa.Integer(), server_default="0", nullable=False),
        if_not_exists=True,
    )
    op.add_column(TABLE, sa.Column("deadAt", sa.String(), nullable=True), if_not_exists=True)
    op.add_column(
        TABLE, sa.Column("reviveNotBefore", sa.String(), nullable=True), if_not_exists=True
    )
    op.execute("RESET lock_timeout")


def downgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for column in ("reviveNotBefore", "deadAt", "reviveCount"):
        op.drop_column(TABLE, column)
    op.execute("RESET lock_timeout")
