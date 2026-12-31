"""Memory's own schema management: its Alembic history, its database and its SQLite test schema.

Memory's tables live in memory's own database, built by memory's own Alembic history
(``memtrunk_memory/migrations/``), never the gateway's. On PostgreSQL ``run_memory_migrations_upgrade_head``
creates that database when it is missing, then upgrades it under its own advisory lock. On SQLite
(tests, local use) memory has no history to run: the schema is ``MemoryBase.metadata.create_all``,
which also fires the FTS5 hook the models declare.
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateColumn

from .. import settings as _settings
from ..models import MemoryBase
from ..vector_codec import decode_json_vector, pack_vector
from .logs import logger
from .sqlite_ids import rebuild_session_memory

if TYPE_CHECKING:
    from alembic.config import Config

if sys.platform != "win32":
    import fcntl  # Windows has no flock: there the SQLite schema is created without a lock

# Serializes concurrent boots' migrations of memory's database, like the gateway's own lock does
# for its database. A distinct key: the two histories never share a lock even on a shared server.
# Frozen: the value is ``int.from_bytes(sha256(b"memtrunk:memory-migrations").digest()[:8],
# "big") & 0x7FFF_FFFF_FFFF_FFFF`` (a positive signed bigint) and must be the same number in
# every process, so it is never recomputed here.
MEMORY_MIGRATION_ADVISORY_LOCK_KEY = 0x38AD597F86C232D0

MEMORY_VERSION_TABLE = "memory_alembic_version"

_MAINTENANCE_DATABASE = "postgres"
_DATABASE_NAME = re.compile(r"^[A-Za-z0-9_]+$")
_INSUFFICIENT_PRIVILEGE = "42501"
_DUPLICATE_DATABASE = "42P04"


class MemoryDatabaseError(RuntimeError):
    """Memory's database could not be created or reached; the message names what to fix."""


def is_postgres_url(url: str) -> bool:
    return make_url(url).get_backend_name().startswith("postgresql")


async def acquire_memory_migration_lock(connection: AsyncConnection) -> None:
    """Block until memory's migration advisory lock is held on this connection."""
    await connection.execute(
        text("SELECT pg_advisory_lock(:k)"), {"k": MEMORY_MIGRATION_ADVISORY_LOCK_KEY}
    )


async def release_memory_migration_lock(connection: AsyncConnection) -> None:
    """Release memory's migration advisory lock held on this connection."""
    await connection.execute(
        text("SELECT pg_advisory_unlock(:k)"), {"k": MEMORY_MIGRATION_ADVISORY_LOCK_KEY}
    )


def make_memory_alembic_config(*, stdout: TextIO | None = None) -> Config:
    """An Alembic Config for memory's history that needs no ini file on disk.

    Resolved from this file's location: shared/platform/migrations.py -> parents[2] is memtrunk_memory/.
    """
    from alembic.config import Config  # noqa: PLC0415 - The warm local service needs no Alembic.

    memory_dir = Path(__file__).resolve().parents[2]
    cfg = Config(stdout=stdout) if stdout is not None else Config()
    cfg.set_main_option("script_location", str(memory_dir / "migrations"))
    return cfg


def _sqlite_sync_url(url: str) -> URL:
    return make_url(url).set(drivername="sqlite")


def _add_missing_sqlite_columns(engine: Engine) -> None:
    """Add every ORM column an existing SQLite table lacks (``create_all`` never alters a table).

    SQLite has no Alembic history here, so a column added to a model after a file was first created
    would otherwise stay missing and fail every query selecting it."""
    with engine.begin() as conn:
        existing, quote = inspect(conn), conn.dialect.identifier_preparer.quote
        for table in MemoryBase.metadata.sorted_tables:
            present = {column["name"] for column in existing.get_columns(table.name)}
            for column in (c for c in table.columns if c.name not in present):
                ddl = CreateColumn(column).compile(dialect=conn.dialect)
                conn.execute(text(f"ALTER TABLE {quote(table.name)} ADD COLUMN {ddl}"))


# Below the 5 s hook budget, so a hook whose wait ends still has time for its own work. A first
# creation takes well under a second. When the wait ends, the creation runs unlocked as it did
# before the lock existed, and the caller's retry covers a lost race.
_SQLITE_CREATE_LOCK_WAIT_SEC: Final = 3.0
_SQLITE_CREATE_LOCK_POLL_SEC: Final = 0.02


def _open_create_lock_file(file: Path | None) -> int | None:
    if file is None or sys.platform == "win32":
        return None
    try:
        return os.open(
            file.with_name(f"{file.name}.create.lock"),
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
        )
    except OSError:
        return None


@contextmanager
def _sqlite_create_lock(
    file: Path | None, *, wait_sec: float = _SQLITE_CREATE_LOCK_WAIT_SEC
) -> Iterator[None]:
    """Hold an exclusive ``flock`` on a lock file next to the SQLite file while the body runs.

    ``create_all`` checks which tables exist and then creates the rest, and that is not atomic: a
    second process can try to create a table that the first just made. The lock file is never
    removed, because removing it while a process waits would let two processes lock two files. The
    kernel drops a lock when its holder dies. The wait polls a non-blocking ``flock`` so that a
    stuck holder cannot hang the caller: after *wait_sec* the body runs without the lock. There is
    no lock for a store with no file, on Windows, when the lock file cannot be opened, or when the
    filesystem refuses ``flock``."""
    if (descriptor := _open_create_lock_file(file)) is None:
        yield
        return
    try:
        deadline = time.monotonic() + wait_sec
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(_SQLITE_CREATE_LOCK_POLL_SEC)
            except OSError:
                break
        yield
    finally:
        os.close(descriptor)


def _create_sqlite_schema(url: str, *, rebuild_any_size: bool = False) -> None:
    sync_url = _sqlite_sync_url(url)
    file = Path(sync_url.database) if sync_url.database not in (None, "", ":memory:") else None
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _sqlite_create_lock(file):
        engine = create_engine(sync_url)
        try:
            MemoryBase.metadata.create_all(engine)
            _add_missing_sqlite_columns(engine)
        finally:
            engine.dispose()
        if file is not None:
            file.chmod(0o600)
            rebuild_session_memory(str(file), any_size=rebuild_any_size)


_VECTOR_TABLES: Final = ("session_memory", "session_memory_chunk")
_CONVERSION_BATCH: Final = 2_000
_CONVERSION_BUSY_TIMEOUT_SEC: Final = 30


def _convert_table_vectors(conn: sqlite3.Connection, table: str) -> int:
    """Rewrite the JSON-text vectors of *table* as float32 bytes, one short transaction per batch.

    Each batch commits on its own, so an interrupted run leaves a file that still scores right and
    a second run continues where the first stopped. The UPDATE matches the text that the batch
    read, so it leaves a row alone when a writer replaced its vector after the read, in either
    form. That row stays for the next run. A value that is not a JSON list stays as it is.
    """
    converted, last_id = 0, 0
    while rows := conn.execute(
        f"SELECT id, embedding FROM {table} WHERE typeof(embedding) = 'text' AND id > ? "
        "ORDER BY id LIMIT ?",
        (last_id, _CONVERSION_BATCH),
    ).fetchall():
        last_id = rows[-1][0]
        packed = []
        for row_id, stored in rows:
            try:
                packed.append((pack_vector(decode_json_vector(stored)), row_id, stored))
            except (ValueError, OverflowError):
                continue
        if packed:
            with conn:
                cursor = conn.executemany(
                    f"UPDATE {table} SET embedding = ? WHERE id = ? AND embedding = ?", packed
                )
            converted += cursor.rowcount
    return converted


def convert_sqlite_vectors() -> dict[str, int]:
    """Convert the JSON-text vectors of memory's SQLite file to float32 bytes.

    Returns the number of rows converted per table. A reader accepts both forms, so the conversion
    only makes later scans faster. The file keeps its size until ``VACUUM`` runs. The conversion is
    one-way: the previous release cannot read a converted file. It decodes about 70 microseconds of
    JSON per row, so it belongs to ``db upgrade`` and never to a hook process. A PostgreSQL
    database and an in-memory database have nothing to convert. Each update also refreshes the
    full-text entry of its row, as every update of a memory row does.
    """
    url = _settings.get_memory_settings().effective_memory_direct_database_url
    if is_postgres_url(url):
        return {}
    sync_url = _sqlite_sync_url(url)
    if sync_url.database in (None, "", ":memory:") or not Path(sync_url.database).is_file():
        return {}
    with closing(sqlite3.connect(sync_url.database, timeout=_CONVERSION_BUSY_TIMEOUT_SEC)) as conn:
        return {table: _convert_table_vectors(conn, table) for table in _VECTOR_TABLES}


def _database_name(url: str) -> str:
    refused = _settings.refuse_reserved_database(url)
    name = make_url(refused).database or ""
    if not _DATABASE_NAME.fullmatch(name):
        raise MemoryDatabaseError(
            f"memory database name {name!r} must match {_DATABASE_NAME.pattern} to be created"
        )
    return name


async def _ensure_database(url: str) -> None:
    target = make_url(url)
    name = _database_name(url)
    maintenance = create_async_engine(
        target.set(database=_MAINTENANCE_DATABASE), isolation_level="AUTOCOMMIT", poolclass=NullPool
    )
    try:
        async with maintenance.connect() as connection:
            exists = await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
            )
            if not exists:
                await connection.execute(text(f'CREATE DATABASE "{name}"'))
                logger.info(f"Created memory database {name!r}")
    except DBAPIError as exc:
        sqlstate = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
        if sqlstate == _DUPLICATE_DATABASE:
            return
        if sqlstate == _INSUFFICIENT_PRIVILEGE or "permission denied" in str(exc.orig).lower():
            raise MemoryDatabaseError(
                f"cannot create database {name!r}: the role needs the CREATEDB privilege, or the "
                f"database must be created ahead of time"
            ) from exc
        raise
    finally:
        await maintenance.dispose()
    await _ensure_vector_extension(url)


async def _ensure_vector_extension(url: str) -> None:
    engine = create_async_engine(url, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    finally:
        await engine.dispose()


def ensure_memory_database(url: str | None = None) -> None:
    """Create memory's PostgreSQL database and its ``vector`` extension when they are missing.

    Connects to the server's maintenance database with the memory direct URL's credentials. A
    no-op on any other dialect. Synchronous: call it from a thread when an event loop is running.
    """
    memory_url = url or _settings.get_memory_settings().effective_memory_direct_database_url
    if is_postgres_url(memory_url):
        asyncio.run(_ensure_database(memory_url))


def run_memory_migrations_upgrade_head(*, rebuild_any_size: bool = False) -> None:
    """Bring memory's database to its schema head (sync; called via asyncio.to_thread from a
    lifespan): PostgreSQL creates the database if needed and upgrades under memory's own lock,
    SQLite creates the tables. With *rebuild_any_size*, a SQLite file of any size gets the table
    rebuild of ``sqlite_ids``, and an error of it reaches the caller."""
    url = _settings.get_memory_settings().effective_memory_direct_database_url
    if not is_postgres_url(url):
        _create_sqlite_schema(url, rebuild_any_size=rebuild_any_size)
        return
    from alembic import command  # noqa: PLC0415 - Only PostgreSQL runs the history.

    ensure_memory_database(url)
    command.upgrade(make_memory_alembic_config(), "head")


def memory_current_revision() -> str:
    """Memory's current schema revision, as ``db current`` prints it."""
    url = _settings.get_memory_settings().effective_memory_direct_database_url
    if not is_postgres_url(url):
        return "create_all (SQLite)"
    from alembic import command  # noqa: PLC0415 - Only PostgreSQL reads the history.

    buffer = io.StringIO()
    try:
        command.current(make_memory_alembic_config(stdout=buffer))
    except (DBAPIError, OSError) as exc:
        return f"(unreachable: {type(exc).__name__})"
    return buffer.getvalue().strip() or "(no revision: database not migrated)"
