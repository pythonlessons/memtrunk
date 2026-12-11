"""Drop the plain index ``ix_memory_entity_mention_entityId``, which the unique pair index covers.

``memory_entity_mention`` has two indexes that lead with ``"entityId"``. One is the plain btree
``ix_memory_entity_mention_entityId`` on ``("entityId")``. The other is the unique btree
``uq_memory_entity_mention_pair`` on ``("entityId", "memoryId")``. A btree serves each equality
or range read on its leading columns, so the unique index serves every read that the plain index
serves. The plain index only costs disk space and write work.

The upgrade first checks that ``uq_memory_entity_mention_pair`` is valid and ready. If it is not,
the upgrade raises and drops nothing. Without a usable pair index, the drop would leave the
``"entityId"`` reads with no index. Then the upgrade runs ``DROP INDEX CONCURRENTLY IF EXISTS``,
so writers are not blocked and a rerun changes nothing. The statement cannot run inside a
transaction block. ``env.py`` takes the advisory lock in an open connection transaction, and
``autocommit_block`` needs alembic to own that transaction. So the revision commits the open
transaction first, as revisions ``0011_halfvec_parent_hnsw``, ``0017_unconsumed_digest_index`` and
``0020_overview_count_indexes`` do. The advisory lock is session-level and survives the commit.
The name has a capital letter, so each statement quotes it.

A concurrent drop waits for older transactions that use the index. A lock timeout of 30 s gives
room for short transactions. A longer wait fails the run, and the revision stays unstamped. A
failed drop can leave the index INVALID. The next run drops it.

The downgrade builds the index again with ``CREATE INDEX CONCURRENTLY IF NOT EXISTS``. A failed
build leaves an INVALID index of the same name. The downgrade drops such a leftover before it
builds. The build runs with ``max_parallel_maintenance_workers`` set to 0. A parallel btree build
keeps shared state in ``/dev/shm``, and a database container with a 64 MB ``/dev/shm`` can fail a
parallel build on a large table. The settings reset after the statements, also when one fails.
The ``--sql`` offline mode cannot probe the database, so it renders no check and no leftover
drop.

The revision drops only an index and adds no column, so a previous application revision keeps
working during a blue/green overlap. PostgreSQL only, like the baseline. Explicit DDL, never
derived from the ORM models.

Revision ID: 0021_drop_mention_entityid_index
Revises: 0020_overview_count_indexes
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa

from alembic import op

revision = "0021_drop_mention_entityid_index"
down_revision = "0020_overview_count_indexes"
branch_labels = None
depends_on = None

EXPAND_CONTRACT_ACK = (
    "upgrade() drops ix_memory_entity_mention_entityId only after it checks that the unique index "
    "uq_memory_entity_mention_pair on (entityId, memoryId) is valid and ready. That index leads "
    "with entityId, so it serves every read that the dropped index serves. No application "
    "revision names the index. No row changes. The downgrade builds the index again."
)

LOCK_TIMEOUT = "30s"
PLAIN_INDEX = "ix_memory_entity_mention_entityId"
PAIR_INDEX = "uq_memory_entity_mention_pair"

_INDEX_STATE_SQL = sa.text(
    "SELECT indisvalid, indisready FROM pg_index WHERE indexrelid = to_regclass(:name)"
)


def _require_postgresql() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )


def _quoted(name: str) -> str:
    return f'"{name}"'


def _index_state(name: str) -> tuple[bool, bool] | None:
    row = op.get_bind().execute(_INDEX_STATE_SQL, {"name": _quoted(name)}).one_or_none()
    return None if row is None else (row.indisvalid, row.indisready)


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
def _autocommit_with_lock_timeout(*, serial_build: bool) -> Iterator[None]:
    with _outside_transaction():
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        if serial_build:
            op.execute("SET max_parallel_maintenance_workers = 0")
        try:
            yield
        finally:
            if serial_build:
                op.execute("RESET max_parallel_maintenance_workers")
            op.execute("RESET lock_timeout")


def upgrade() -> None:
    _require_postgresql()
    if not op.get_context().as_sql and _index_state(PAIR_INDEX) != (True, True):
        raise RuntimeError(
            f"{PAIR_INDEX} is missing or not valid and ready, so {PLAIN_INDEX} stays in place"
        )
    with _autocommit_with_lock_timeout(serial_build=False):
        op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_quoted(PLAIN_INDEX)}")


def downgrade() -> None:
    _require_postgresql()
    state = None if op.get_context().as_sql else _index_state(PLAIN_INDEX)
    leftover = state is not None and not state[0]
    with _autocommit_with_lock_timeout(serial_build=True):
        if leftover:
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_quoted(PLAIN_INDEX)}")
        op.execute(
            f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {_quoted(PLAIN_INDEX)} "
            'ON memory_entity_mention ("entityId")'
        )
