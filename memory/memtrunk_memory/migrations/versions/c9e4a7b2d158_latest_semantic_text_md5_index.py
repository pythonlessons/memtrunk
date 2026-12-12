"""Add the partial index that serves the exact-text dedup read of the latest semantic rows.

``get_semantic_facts`` with ``texts=`` looks for the latest semantic rows of one user by their
normalised text. ``ix_session_memory_latest_semantic_text_md5`` holds
``md5(lower(btrim(content, <whitespace>)))`` for these rows. The application filters with the same
expression, so the read touches the matching rows only. The md5 keeps every entry at 32 bytes. A
text index fails on a row above the btree limit of 2704 bytes. The whitespace string holds every
character for which Python ``str.isspace()`` is true. The index needs the same string as the
query. The constant ``WHITESPACE`` writes the characters out, because a revision is a frozen
snapshot. ``session_memory._python_whitespace`` builds the same string at runtime, and a test
pins the two together.

The index is partial. It covers the rows with ``tier = 'semantic'`` and ``"isLatest" IS TRUE``. A
partial index serves a read only when the SQL text of the read implies the predicate. A test pins
the expression and the predicate of the index to the statement of the read.

The statement is CONCURRENTLY, so writers to ``session_memory`` are not blocked. It cannot run
inside a transaction block. ``env.py`` takes the advisory lock in an open connection transaction,
and ``autocommit_block`` needs alembic to own that transaction. So the revision commits the open
transaction first, as revisions ``0011_halfvec_parent_hnsw``, ``0017_unconsumed_digest_index``,
``0020_overview_count_indexes`` and ``0021_drop_mention_entityid_index`` do. The advisory lock is
session-level and survives the commit. A concurrent build waits for older transactions, and these
lock waits do not block DML. A lock timeout of 30 s gives room for short transactions. A longer
wait fails the run, and the revision stays unstamped. A failed build leaves an INVALID index of
the same name. The next run drops that leftover before it builds again. The ``--sql`` offline
mode cannot probe the database, so it renders no leftover drop.

The build runs with ``max_parallel_maintenance_workers`` set to 0. A parallel btree build keeps
shared state in ``/dev/shm``, and a database container with a 64 MB ``/dev/shm`` can fail a
parallel build on a large table. The settings reset after the build, also when it fails. The
index is not an HNSW index.

The revision adds an index only, so a previous application revision keeps working during a
blue/green overlap. PostgreSQL only, like the baseline. Explicit DDL, never derived from the ORM
models.

Revision ID: c9e4a7b2d158
Revises: 0021_drop_mention_entityid_index
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa

from alembic import op

revision = "c9e4a7b2d158"
down_revision = "0021_drop_mention_entityid_index"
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

# Every character for which Python str.isspace() is true. A revision is a frozen snapshot, so it
# writes the characters out. memtrunk_memory.repositories.session_memory._python_whitespace builds
# the same string at runtime, and a test pins the two together.
WHITESPACE = "".join(
    map(
        chr,
        (
            *range(0x09, 0x0E),
            *range(0x1C, 0x20),
            0x20,
            0x85,
            0xA0,
            0x1680,
            *range(0x2000, 0x200B),
            0x2028,
            0x2029,
            0x202F,
            0x205F,
            0x3000,
        ),
    )
)
DIGEST_EXPRESSION = "md5(lower(btrim({column}, {whitespace})))"
TEXT_INDEX = "ix_session_memory_latest_semantic_text_md5"

_WHITESPACE_LITERAL = "E'" + "".join(f"\\u{ord(char):04x}" for char in WHITESPACE) + "'"
_DIGEST_SQL = DIGEST_EXPRESSION.format(column="content", whitespace=_WHITESPACE_LITERAL)
CREATE_TEXT_INDEX = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {TEXT_INDEX} ON session_memory "
    f'("userId", {_DIGEST_SQL}) WHERE tier = \'semantic\' AND "isLatest" IS TRUE'
)

_INDEX_STATE_SQL = sa.text("SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)")


def _require_postgresql() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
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
    leftover = (
        not op.get_context().as_sql
        and op.get_bind().execute(_INDEX_STATE_SQL, {"name": TEXT_INDEX}).scalar() is False
    )
    with _autocommit_with_lock_timeout():
        if leftover:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {TEXT_INDEX}")
        op.execute(CREATE_TEXT_INDEX)


def downgrade() -> None:
    _require_postgresql()
    with _autocommit_with_lock_timeout():
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {TEXT_INDEX}")
