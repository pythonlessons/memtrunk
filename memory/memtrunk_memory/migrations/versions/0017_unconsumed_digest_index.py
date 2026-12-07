"""Add a partial btree index for the unconsumed-digest read.

``get_unconsumed_digests`` selects the oldest episodic digests that the semantic and procedural
stage has not consumed yet, with no user filter::

    WHERE tier = 'episodic' AND role = 'summary' AND "consolidatedAt" IS NULL
    ORDER BY ts, id LIMIT 32

No index covers this read. The planner walks ``ix_session_memory_userId_tier`` and filters, so a
statement reads every episodic row of the table to return few rows or none. The consolidation tick
runs it about every 500 s under the 5 s statement budget of the memory pool. On a timeout the tick
logs ``digest fetch failed`` and the legacy digest stage stops. On the dev clone (46,235 episodic
rows, none unconsumed) the read took 78.6 ms. The timing on a production-size table is not measured
in this repository.

``ix_session_memory_unconsumed_digest`` holds only the rows that the read can return, in the order
of the read, so a statement reads at most ``LIMIT`` index entries. The index shrinks as the stage
stamps ``consolidatedAt``.

The read renders the tier and the role as literals, so the planner proves the predicate under a
generic plan too. The constants ``INDEX_NAME``, ``COLUMNS`` and ``PREDICATE`` are the single source
for the guard test that pins the predicate to the statement of the read.

The statements are CONCURRENTLY, so writers to ``session_memory`` are not blocked. These statements
cannot run inside a transaction block. ``env.py`` takes the advisory lock in an open connection
transaction, and ``autocommit_block`` needs alembic to own that transaction. So the revision
commits the open transaction first, as revisions ``0011_halfvec_parent_hnsw`` and
``0012_dedup_sweep_read_indexes`` do. The advisory lock is session-level and survives the commit. A
concurrent build waits for older transactions, and these lock waits do not block DML. A lock
timeout of 30 s gives room for short transactions. A longer wait fails the run, and the revision
stays unstamped. A failed build leaves an INVALID index of the same name. The next run drops that
leftover before it builds again. The ``--sql`` offline mode cannot probe the database, so it
renders no leftover drop.

The revision adds an index only, so a previous application revision keeps working during a
blue/green overlap. The revision adds no HNSW index.

PostgreSQL only, like the baseline. Explicit DDL, never derived from the ORM models.

Revision ID: 0017_unconsumed_digest_index
Revises: 0016_injection_subagent_recall
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa

from alembic import op

revision = "0017_unconsumed_digest_index"
down_revision = "0016_injection_subagent_recall"
branch_labels = None
depends_on = None

EXPAND_CONTRACT_ACK = (
    "upgrade() drops only an INVALID leftover of this revision's own index, left by a failed "
    "CREATE INDEX CONCURRENTLY. The planner never uses an invalid index, so no application "
    "revision depends on it. A valid index and all rows stay in place. A previous application "
    "revision reads the same rows through the existing indexes. The downgrade drops only the "
    "index of this revision."
)

LOCK_TIMEOUT = "30s"
INDEX_NAME = "ix_session_memory_unconsumed_digest"
COLUMNS = "ts, id"
PREDICATE = "tier = 'episodic' AND role = 'summary' AND \"consolidatedAt\" IS NULL"

_INDEX_STATE_SQL = sa.text("SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)")


def _require_postgresql() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )


def _is_invalid(name: str) -> bool:
    return op.get_bind().execute(_INDEX_STATE_SQL, {"name": name}).scalar() is False


@contextmanager
def _outside_transaction() -> Iterator[None]:
    # Offline there is no connection, so the script ends and restarts the transaction itself.
    if op.get_context().as_sql:
        op.execute("COMMIT")
        yield
        op.execute("BEGIN")
        return
    op.get_bind().commit()
    with op.get_context().autocommit_block():
        yield


@contextmanager
def _autocommit_with_lock_timeout() -> Iterator[None]:
    with _outside_transaction():
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            yield
        finally:
            op.execute("RESET lock_timeout")


def upgrade() -> None:
    _require_postgresql()
    leftover = not op.get_context().as_sql and _is_invalid(INDEX_NAME)
    with _autocommit_with_lock_timeout():
        if leftover:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX_NAME}")
        op.execute(
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {INDEX_NAME} "
            f"ON session_memory ({COLUMNS}) WHERE {PREDICATE}"
        )


def downgrade() -> None:
    _require_postgresql()
    with _autocommit_with_lock_timeout():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX_NAME}")
