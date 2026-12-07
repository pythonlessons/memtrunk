"""The subagent recall arm on the injection event.

``memory_injection_event`` gains two nullable columns. ``subagentRecallMode`` is a ``String(16)``
that holds the arm of one request with an agent id: ``seed``, ``own``, ``ab:seed`` or ``ab:own``.
``recallOrigin`` is a ``String(8)`` that holds ``seed`` for a copied ledger and ``own`` for a
recall that the child ran itself. Both read NULL on every request without an agent id and on every
existing row. Nothing is backfilled. Purely additive, so the previous application revision never
touches the columns. Explicit DDL, never derived from the ORM models. PostgreSQL only, like the
baseline.

The ALTER needs a short ACCESS EXCLUSIVE lock. A queued ALTER blocks every later reader of the
table until the older transactions end. So the revision stays transactional and sets
``lock_timeout`` for its own statements with ``SET LOCAL``. A wait of 3 s fails the run, the
transaction rolls back and the revision stays unstamped. The next run starts clean. ``RESET``
ends the timeout before the later revisions of the same run.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0016_injection_subagent_recall"
down_revision = "0015_session_memory_archive"
branch_labels = None
depends_on = None

TABLE = "memory_injection_event"
COLUMNS = (("subagentRecallMode", 16), ("recallOrigin", 8))
LOCK_TIMEOUT = "3s"


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for name, length in COLUMNS:
        op.add_column(TABLE, sa.Column(name, sa.String(length), nullable=True))
    op.execute("RESET lock_timeout")


def downgrade() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for name, _length in reversed(COLUMNS):
        op.drop_column(TABLE, name)
    op.execute("RESET lock_timeout")
