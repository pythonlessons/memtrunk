"""The place of a turn with no project, apart from its project.

``session_memory``, ``session_memory_archive`` and ``memory_capture_turn`` each gain the nullable
column ``placedProject``, with no default. The retention sweep writes it before it deletes the
earlier turn of such a turn (``repositories/erased_turns.py``). The column is NULL for each row
that exists, so the previous application revision never needs it. Explicit DDL, never derived
from the ORM models. PostgreSQL only, like the baseline.

The revision rewrites no table and builds no index.

Each ALTER needs a short ACCESS EXCLUSIVE lock on its table. A queued ALTER blocks every later
reader of the table until the older transactions end. So the revision stays transactional and sets
``lock_timeout`` for its own statements with ``SET LOCAL``. A wait of 3 s fails the run, the
transaction rolls back and the revision stays unstamped. The next run starts clean. ``RESET`` ends
the timeout before the later revisions of the same run.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0027_placed_project"
down_revision = "0026_consolidation_job_revive"
branch_labels = None
depends_on = None

TABLES = ("memory_capture_turn", "session_memory", "session_memory_archive")
LOCK_TIMEOUT = "3s"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for table in TABLES:
        column = sa.Column("placedProject", sa.String(), nullable=True)
        op.add_column(table, column, if_not_exists=True)
    op.execute("RESET lock_timeout")


def downgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for table in TABLES:
        op.drop_column(table, "placedProject")
    op.execute("RESET lock_timeout")
