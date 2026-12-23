"""Add a partial HNSW index over the latest semantic and procedural rows.

The two fact searches, ``nearest_semantic_facts`` and ``top_known_facts``, read only latest
semantic and procedural rows. ``ix_session_memory_embedding_hnsw_half`` covers every row, so a
fact search walks many rows that it then drops. ``ix_session_memory_facts_hnsw_half`` holds the
same expression, ``embedding::halfvec(384)`` with ``halfvec_cosine_ops``, for the fact rows only.

The index is partial. It covers ``"isLatest" IS TRUE AND tier IN ('semantic', 'procedural')``. A
partial index serves a read only when the SQL text of the read implies the predicate. The planner
does not take ``"isLatest" = true`` for ``"isLatest" IS TRUE``, so the builders in
``memtrunk_memory/repositories/dense_query.py`` write the predicate of the index. A test pins the
two together. The width 384 is the schema invariant ``VECTOR_DIM``. A revision is a frozen
snapshot, so it writes the literal. The index sets no ``m`` or ``ef_construction``, so the build
uses the server settings.

The index needs pgvector 0.7.0 or later. The upgrade reads the version of the ``vector``
extension from ``pg_extension`` and stops with a clear error below that version.

A parallel HNSW build keeps its graph in dynamic shared memory under ``/dev/shm``, about the size
of ``maintenance_work_mem``. A database container with a 64 MB ``/dev/shm`` and a larger
``maintenance_work_mem`` fails a parallel build on a large table. So the build runs with
``max_parallel_maintenance_workers`` set to 0. The setting resets after the build, also when the
build fails.

The statement is CONCURRENTLY, so writers to ``session_memory`` are not blocked. It cannot run
inside a transaction block. ``env.py`` takes the advisory lock in an open connection transaction,
and ``autocommit_block`` needs alembic to own that transaction. So the revision commits the open
transaction first, as revision ``0011_halfvec_parent_hnsw`` does. The advisory lock is
session-level and survives the commit. A concurrent build waits for older transactions, and these
lock waits do not block DML. A lock timeout of 30 s gives room for short transactions. A longer
wait fails the run, and the revision stays unstamped. A failed build leaves an INVALID index of
the same name. The next run drops that leftover before it builds again. The ``--sql`` offline
mode cannot probe the database, so it renders no leftover drop and no version check.

The revision adds an index only, so a previous application revision keeps working during a
blue/green overlap. PostgreSQL only, like the baseline. Explicit DDL, never derived from the ORM
models.

Revision ID: 0025_facts_hnsw_index
Revises: 0024_recall_total
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa

from alembic import op

revision = "0025_facts_hnsw_index"
down_revision = "0024_recall_total"
branch_labels = None
depends_on = None

EXPAND_CONTRACT_ACK = (
    "upgrade() drops only an INVALID leftover of this revision's own index, left by a failed "
    "CREATE INDEX CONCURRENTLY. The planner never uses an invalid index, so no application "
    "revision depends on it. Valid indexes and all rows stay in place. A previous application "
    "revision reads the same rows through the existing indexes. The downgrade drops only the "
    "index of this revision."
)

LOCK_TIMEOUT = "30s"
INDEX_NAME = "ix_session_memory_facts_hnsw_half"
PREDICATE = "\"isLatest\" IS TRUE AND tier IN ('semantic', 'procedural')"
MIN_PGVECTOR = (0, 7, 0)
CREATE_INDEX = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {INDEX_NAME} ON session_memory "
    f"USING hnsw ((embedding::halfvec(384)) halfvec_cosine_ops) WHERE {PREDICATE}"
)

_INDEX_STATE_SQL = sa.text("SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)")
_VECTOR_VERSION_SQL = sa.text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")


def _require_postgresql() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )


def _require_halfvec() -> None:
    if (found := op.get_bind().execute(_VECTOR_VERSION_SQL).scalar()) is None:
        raise RuntimeError("the vector extension is not installed; halfvec needs pgvector 0.7.0")
    if tuple(int(part) for part in re.findall(r"\d+", found)[:3]) < MIN_PGVECTOR:
        raise RuntimeError(
            f"pgvector {found} has no halfvec type; this revision needs pgvector 0.7.0 or later"
        )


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
        op.execute("SET max_parallel_maintenance_workers = 0")
        try:
            yield
        finally:
            op.execute("RESET max_parallel_maintenance_workers")
            op.execute("RESET lock_timeout")


def upgrade() -> None:
    _require_postgresql()
    rendering_sql = op.get_context().as_sql
    if not rendering_sql:
        _require_halfvec()
    leftover = (
        not rendering_sql
        and op.get_bind().execute(_INDEX_STATE_SQL, {"name": INDEX_NAME}).scalar() is False
    )
    with _autocommit_with_lock_timeout():
        if leftover:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX_NAME}")
        op.execute(CREATE_INDEX)


def downgrade() -> None:
    _require_postgresql()
    with _autocommit_with_lock_timeout():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX_NAME}")
