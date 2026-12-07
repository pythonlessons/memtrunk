"""Swap the parent HNSW index on ``session_memory.embedding`` for a half-precision one.

The recall parent leg and the two consolidation reads order ``session_memory`` rows by cosine
distance. This revision builds ``ix_session_memory_embedding_hnsw_half``, an HNSW index over the
expression ``embedding::halfvec(384)`` with ``halfvec_cosine_ops``. The three builders in
``memtrunk_memory/repositories/session_memory.py`` order their scan by that expression. They
compute the returned similarity from the full-precision column, so a row keeps its similarity
value.

On a scratch bed of 50,000 random 384-dimension rows, the half index was 56 MB. The
full-precision index was 98 MB, so the half index was 57% of its size. A smaller index keeps
more of it in memory, so the scan reads fewer cold pages. The index sets no ``m`` or
``ef_construction``, like the full-precision index, so the build uses the server settings. The
width 384 is the schema invariant ``VECTOR_DIM``. A revision is a frozen snapshot, so it writes
the literal.

A draining deploy would still send the old SQL, so a deploy with active users would keep the old
index until a later revision drops it. Memtrunk has no active users, so this revision drops the
old index ``ix_session_memory_embedding_hnsw`` in the same run, after the new index is built. No
plain HNSW index on ``session_memory.embedding`` remains. The downgrade rebuilds the plain index
first and drops the half index after it.

The half index needs pgvector 0.7.0 or later. The upgrade reads the version of the ``vector``
extension from ``pg_extension`` and stops with a clear error below that version.

A parallel HNSW build keeps its graph in dynamic shared memory under ``/dev/shm``, about the size
of ``maintenance_work_mem``. A database container with a 64 MB ``/dev/shm`` and a larger
``maintenance_work_mem`` fails a parallel build on a large table with "could not resize shared
memory segment". So each build runs with ``max_parallel_maintenance_workers`` set to 0, and the
graph stays in the private memory of the backend. The setting resets after the build, also when
the build fails.

Every index statement is CONCURRENTLY, so writers to ``session_memory`` are not blocked. These
statements cannot run inside a transaction block. ``env.py`` takes the advisory lock in an open
connection transaction, and ``autocommit_block`` needs alembic to own that transaction. So the
revision commits the open transaction first, as revision ``0006_label_tool_results_only`` does.
The advisory lock is session-level and survives the commit. A concurrent build waits for older
transactions, and these lock waits do not block DML. A lock timeout of 30 s gives room for short
transactions. A longer wait fails the run, and the revision stays unstamped. A failed build leaves
an INVALID index of the same name. The next run drops that leftover before it builds again. The
``--sql`` offline mode cannot probe the database, so it renders no leftover drop and no version
check.

PostgreSQL only, like the baseline. Explicit DDL, never derived from the ORM models.

Revision ID: 0011_halfvec_parent_hnsw
Revises: 0010_judge_project_state
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa

from alembic import op

revision = "0011_halfvec_parent_hnsw"
down_revision = "0010_judge_project_state"
branch_labels = None
depends_on = None

EXPAND_CONTRACT_ACK = (
    "upgrade() builds the half-precision index, then drops the full-precision index "
    "ix_session_memory_embedding_hnsw. A previous application revision still runs, so its dense "
    "queries lose the index and scan without it until its replacement is live. Memtrunk has no "
    "active users, and the project owner chose this over a separate contract revision. No row "
    "changes. The downgrade rebuilds the full-precision index before it drops the half index."
)

LOCK_TIMEOUT = "30s"
INDEX_NAME = "ix_session_memory_embedding_hnsw_half"
PLAIN_INDEX_NAME = "ix_session_memory_embedding_hnsw"
MIN_PGVECTOR = (0, 7, 0)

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


@contextmanager
def _without_parallel_workers() -> Iterator[None]:
    op.execute("SET max_parallel_maintenance_workers = 0")
    try:
        yield
    finally:
        op.execute("RESET max_parallel_maintenance_workers")


def upgrade() -> None:
    _require_postgresql()
    rendering_sql = op.get_context().as_sql
    if not rendering_sql:
        _require_halfvec()
    leftover = not rendering_sql and _is_invalid(INDEX_NAME)
    with _autocommit_with_lock_timeout(), _without_parallel_workers():
        if leftover:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX_NAME}")
        op.execute(
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {INDEX_NAME} "
            "ON session_memory USING hnsw ((embedding::halfvec(384)) halfvec_cosine_ops)"
        )
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {PLAIN_INDEX_NAME}")


def downgrade() -> None:
    _require_postgresql()
    leftover = not op.get_context().as_sql and _is_invalid(PLAIN_INDEX_NAME)
    with _autocommit_with_lock_timeout(), _without_parallel_workers():
        if leftover:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {PLAIN_INDEX_NAME}")
        op.execute(
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {PLAIN_INDEX_NAME} "
            "ON session_memory USING hnsw (embedding vector_cosine_ops)"
        )
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {INDEX_NAME}")
