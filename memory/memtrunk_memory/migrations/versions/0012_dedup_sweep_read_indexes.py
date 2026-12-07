"""Add four partial btree indexes for the dedup sweep report reads.

The retro dedup sweep reads two shapes over the owner's latest derived rows:

* the seed read and the unswept count, over rows with ``"dedupCheckedAt" IS NULL`` and a stored
  embedding of the current model,
* the structural-debris census, over every latest derived row.

On a large table, only a small share of the rows are latest derived rows, and they can sit on
a large share of the heap pages. Through ``ix_session_memory_userId_tier`` plus a filter, the
census and the count each read most of those pages. With a cold cache this read can exceed the
5 s statement budget of the memory pool. The timing on a production-size table is not measured
in this repository.

Each partial index holds only the rows that its read can return, in the order of the read:

* ``ix_session_memory_dedup_unswept`` and ``ix_session_memory_dedup_unswept_project`` serve the
  seed read and the count. The count walks keyset pages, so a statement reads a bounded number of
  index entries.
* ``ix_session_memory_latest_derived`` and ``ix_session_memory_latest_derived_project`` serve the
  census pages.

The ``project`` variants carry the project as a key column, so a scoped call scans only its own
range. A project compares with ``=``, because ``IS NOT DISTINCT FROM`` cannot use a key column.

The predicate must read ``"isLatest" IS TRUE``. The ORM renders ``isLatest.is_(True)`` as
``IS true``, and an index written with ``= true`` is never used. The reads render the tier names
as literals, so the planner can prove the predicate under a generic plan too. The constants
``INDEXES``, ``LATEST_PREDICATE`` and ``UNSWEPT_PREDICATE`` are the single source for the guard
test that pins each predicate to the query that it serves.

Every index statement is CONCURRENTLY, so writers to ``session_memory`` are not blocked. These
statements cannot run inside a transaction block. ``env.py`` takes the advisory lock in an open
connection transaction, and ``autocommit_block`` needs alembic to own that transaction. So the
revision commits the open transaction first, as revision ``0011_halfvec_parent_hnsw`` does. The
advisory lock is session-level and survives the commit. A concurrent build waits for older
transactions, and these lock waits do not block DML. A lock timeout of 30 s gives room for short
transactions. A longer wait fails the run, and the revision stays unstamped. A failed build leaves
an INVALID index of the same name. The next run drops that leftover before it builds again. The
``--sql`` offline mode cannot probe the database, so it renders no leftover drop.

This revision adds no HNSW index. The partial HNSW index over the derived tiers stays on hold.

PostgreSQL only, like the baseline. Explicit DDL, never derived from the ORM models.

Revision ID: 0012_dedup_sweep_read_indexes
Revises: 0011_halfvec_parent_hnsw
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa

from alembic import op

revision = "0012_dedup_sweep_read_indexes"
down_revision = "0011_halfvec_parent_hnsw"
branch_labels = None
depends_on = None

EXPAND_CONTRACT_ACK = (
    "upgrade() drops only an INVALID leftover of this revision's own indexes, left by a failed "
    "CREATE INDEX CONCURRENTLY. The planner never uses an invalid index, so no application "
    "revision depends on it. A valid index and all rows stay in place. A previous application "
    "revision reads the same rows through the existing indexes. The downgrade drops only the four "
    "indexes of this revision."
)

LOCK_TIMEOUT = "30s"
_TIERS = "tier IN ('semantic','procedural')"
LATEST_PREDICATE = f'"isLatest" IS TRUE AND {_TIERS}'
UNSWEPT_PREDICATE = (
    '"isLatest" IS TRUE AND "dedupCheckedAt" IS NULL AND embedding IS NOT NULL AND ' + _TIERS
)
# (index name, key columns, predicate)
INDEXES: tuple[tuple[str, str, str], ...] = (
    ("ix_session_memory_dedup_unswept", '"userId", "embeddingModel", id', UNSWEPT_PREDICATE),
    (
        "ix_session_memory_dedup_unswept_project",
        '"userId", "embeddingModel", project, id',
        UNSWEPT_PREDICATE,
    ),
    ("ix_session_memory_latest_derived", '"userId", id', LATEST_PREDICATE),
    ("ix_session_memory_latest_derived_project", '"userId", project, id', LATEST_PREDICATE),
)
INDEX_NAMES = tuple(name for name, _, _ in INDEXES)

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
    rendering_sql = op.get_context().as_sql
    leftovers = {name for name in INDEX_NAMES if not rendering_sql and _is_invalid(name)}
    with _autocommit_with_lock_timeout():
        for name, columns, predicate in INDEXES:
            if name in leftovers:
                op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
            op.execute(
                f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} "
                f"ON session_memory ({columns}) WHERE {predicate}"
            )


def downgrade() -> None:
    _require_postgresql()
    with _autocommit_with_lock_timeout():
        for name in INDEX_NAMES:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
