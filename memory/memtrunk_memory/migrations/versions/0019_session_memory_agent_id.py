"""The agent id on a session memory row.

``session_memory`` gains the nullable ``agentId`` column, a ``String`` with no default and no
index. Enrichment copies the agent id of the capture turn onto the row, so recall can tell a root
row from a subagent row. The column reads NULL on every existing row and on every row of a turn
without an agent id. Nothing is backfilled, so a NULL on an old row does not prove a root turn.
Purely additive, so the previous application revision never touches the column. Explicit DDL,
never derived from the ORM models. PostgreSQL only, like the baseline.

The ALTER needs a short ACCESS EXCLUSIVE lock. A queued ALTER blocks every later reader of the
table until the older transactions end. So the revision stays transactional and sets
``lock_timeout`` for its own statements with ``SET LOCAL``. A wait of 3 s fails the run, the
transaction rolls back and the revision stays unstamped. The next run starts clean. ``RESET``
ends the timeout before the later revisions of the same run.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0019_session_memory_agent_id"
down_revision = "0018_usefulness_extended_fields"
branch_labels = None
depends_on = None

TABLE = "session_memory"
COLUMN = "agentId"
LOCK_TIMEOUT = "3s"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    op.add_column(TABLE, sa.Column(COLUMN, sa.String(), nullable=True), if_not_exists=True)
    op.execute("RESET lock_timeout")


def downgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    op.drop_column(TABLE, COLUMN)
    op.execute("RESET lock_timeout")
