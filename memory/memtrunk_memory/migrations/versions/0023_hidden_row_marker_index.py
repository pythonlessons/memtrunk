"""Add the partial index that finds the hidden rows of the subagent turn-facts stage.

The overview counts read the rows of one user, and they leave out the hidden rows of the subagent
turn-facts stage. A count that tested the hidden marker on every row of the user could not use the
covering index of the count,.
So each count keeps its own predicate and subtracts a second count of the hidden rows. This index
serves that second read:

- ``ix_session_memory_userId_subagent_hidden`` on ``session_memory ("userId")`` where
  ``"isLatest" IS FALSE AND "originClass" = 'agent' AND "sessionKind" = 'subagent' AND
  "supersededBy" IS NULL``. A table without hidden rows holds an empty index.

A partial index serves a read only when the SQL text of the read implies the predicate. The
constant ``INDEXES`` is the single source for the guard test that pins the predicate to the marker
of ``subagent_hidden_clause``.

The index name has capital letters, so each statement quotes the name. An unquoted name would fold
to lowercase and no later read of the catalog would find it. The statements are CONCURRENTLY, so
writers to the table are not blocked. These statements cannot run inside a transaction block.
``env.py`` takes the advisory lock in an open connection transaction, and ``autocommit_block``
needs alembic to own that transaction. So the revision commits the open transaction first, as
revisions ``0017_unconsumed_digest_index`` and ``0020_overview_count_indexes`` do. The advisory
lock is session-level and survives the commit. A concurrent build waits for older transactions,
and these lock waits do not block DML. A lock timeout of 30 s gives room for short transactions. A
longer wait fails the run, and the revision stays unstamped. A failed build leaves an INVALID index
of the same name. The next run drops that leftover before it builds again. The ``--sql`` offline
mode cannot probe the database, so it renders no leftover drop.

The build runs with ``max_parallel_maintenance_workers`` set to 0. A parallel btree build keeps
shared state in ``/dev/shm``, and a database container with a 64 MB ``/dev/shm`` can fail a
parallel build on a large table. The setting resets after the build, also when the build fails.
The index is not an HNSW index.

The revision adds an index only, so a previous application revision keeps working during a
blue/green overlap. PostgreSQL only, like the baseline. Explicit DDL, never derived from the ORM
models.

Revision ID: 0023_hidden_row_marker_index
Revises: 0022_subagent_turn_fact_run
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa

from alembic import op

revision = "0023_hidden_row_marker_index"
down_revision = "0022_subagent_turn_fact_run"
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

# (name, table, columns, predicate)
INDEXES: tuple[tuple[str, str, str, str | None], ...] = (
    (
        "ix_session_memory_userId_subagent_hidden",
        "session_memory",
        '"userId"',
        "\"isLatest\" IS FALSE AND \"originClass\" = 'agent' AND \"sessionKind\" = 'subagent' "
        'AND "supersededBy" IS NULL',
    ),
)

_INDEX_STATE_SQL = sa.text("SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)")


def _require_postgresql() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )


def _quoted(name: str) -> str:
    return f'"{name}"'


def _is_invalid(name: str) -> bool:
    return op.get_bind().execute(_INDEX_STATE_SQL, {"name": _quoted(name)}).scalar() is False


def _create_sql(name: str, table: str, columns: str, predicate: str | None) -> str:
    where = f" WHERE {predicate}" if predicate else ""
    return f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_quoted(name)} ON {table} ({columns}){where}"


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
    leftovers = (
        [] if op.get_context().as_sql else [name for name, *_ in INDEXES if _is_invalid(name)]
    )
    with _autocommit_with_lock_timeout():
        for name in leftovers:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_quoted(name)}")
        for index in INDEXES:
            op.execute(_create_sql(*index))


def downgrade() -> None:
    _require_postgresql()
    with _autocommit_with_lock_timeout():
        for name, *_ in INDEXES:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_quoted(name)}")
