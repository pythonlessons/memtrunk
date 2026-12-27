"""Memory's own async engines and sessionmakers.

Memory owns its database connections: a pooled engine bounded by a per-transaction Postgres
``statement_timeout`` (so a slow recall or worker query can never pin a connection), an untimed
sessionmaker over the same engine (the owner export outlives that bound), and a small DIRECT
engine for session-pinned work (advisory locks, the LISTEN/NOTIFY listener) that PgBouncer
transaction pooling would silently break.

``MEMORY_DATABASE_URL`` names the database; unset on PostgreSQL it is the application database's
name plus ``_memory`` on the same server. On SQLite (test-only) memory shares the application's
file, the direct engine IS the memory engine, and a test fixture installs its own engine through
``use_memory_engine``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from sqlalchemy import event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session
from sqlalchemy.pool import AsyncAdaptedQueuePool, PoolProxiedConnection

from .. import recall_timing
from .. import settings as _settings
from .logs import logger

_singleton_lock = RLock()

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None
_untimed_sessionmaker: async_sessionmaker[AsyncSession] | None = None
_direct_engine: AsyncEngine | None = None
_direct_sessionmaker: async_sessionmaker[AsyncSession] | None = None
# True while the engine was handed to us (``use_memory_engine``): its owner disposes it.
_borrowed = False

# Busy-wait ceiling (ms) before SQLite raises OperationalError on a locked DB.
SQLITE_BUSY_TIMEOUT_MS = 5000


@dataclass(frozen=True, slots=True)
class MemoryPoolConfig:
    pool_size: int
    max_overflow: int
    pool_timeout: int
    pool_recycle: int
    statement_timeout_ms: int


def memory_pool_config() -> MemoryPoolConfig:
    settings = _settings.get_memory_settings()
    return MemoryPoolConfig(
        pool_size=settings.memory_db_pool_size,
        max_overflow=settings.memory_db_max_overflow,
        pool_timeout=settings.memory_db_pool_timeout,
        pool_recycle=settings.memory_db_pool_recycle,
        statement_timeout_ms=settings.memory_db_statement_timeout_ms,
    )


class TimedQueuePool(AsyncAdaptedQueuePool):
    """The asyncio queue pool that records the wait for a connection in the recall timing.

    The wait includes the pre-ping and, for a new connection, the connect.
    """

    # SQLAlchemy names the pool logger after the class. A name under ``memtrunk_memory`` would
    # send the pool's messages and raw tracebacks to memory's own log handlers.
    _sqla_logger_namespace = "sqlalchemy.pool.impl.AsyncAdaptedQueuePool"

    def connect(self) -> PoolProxiedConnection:
        with recall_timing.stage(recall_timing.POOL_WAIT):
            connection = super().connect()
        # Counted on return, so a write that is still waiting does not count.
        recall_timing.count_pool_checkout()
        return connection


def _apply_sqlite_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
    """WAL journal mode plus a busy_timeout on every new SQLite DBAPI connection."""
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    cursor.close()


def _is_postgres(url: str) -> bool:
    """True when *url* targets PostgreSQL (any driver). SQLite (test-only) is False."""
    return make_url(url).get_backend_name().startswith("postgresql")


def _unique_prepared_statement_name() -> str:
    """Per-prepare unique statement name so asyncpg names never collide on a server backend
    shared through PgBouncer (transaction pooling un-pins the backend between transactions)."""
    return f"__asyncpg_{uuid4().hex}__"


def _pgbouncer_connect_args() -> dict[str, Any]:
    """asyncpg connect_args that make a POOLED engine correct behind PgBouncer in
    transaction-pooling mode.

    SQLAlchemy's asyncpg dialect prepares every statement via ``Connection.prepare()``. Caching
    those prepared-statement objects binds a statement name to one server backend; transaction
    pooling routes the next transaction to a different backend where that name does not exist
    -> ``InvalidCachedStatementError``. Disabling the cache (=0) prepares fresh per execute, and
    a unique statement name avoids asyncpg's sequential-name collision on a shared backend
    (``DuplicatePreparedStatementError``). Both are asyncpg DBAPI arguments, so they belong in
    ``connect_args``, not as dialect/engine kwargs.
    """
    return {
        "prepared_statement_cache_size": 0,
        "prepared_statement_name_func": _unique_prepared_statement_name,
    }


def _memory_engine_kwargs(url: str) -> dict[str, Any]:
    """``create_async_engine`` kwargs for the memory pool.

    ``hide_parameters=True`` keeps a SQLAlchemy ``StatementError`` from echoing bound parameters.
    Non-Postgres (SQLite) gets no pool settings, so SQLAlchemy picks the pool. An in-memory
    database gets StaticPool, which holds one shared connection and rejects pool-sizing kwargs. A
    database file gets a queue pool with its own connections. The per-query
    ``statement_timeout`` is NOT set here via asyncpg ``server_settings``: under PgBouncer
    transaction pooling a per-connection GUC does not reliably apply, so it is issued per
    transaction via ``SET LOCAL`` (see ``_memory_set_local_statement_timeout``).
    """
    if not _is_postgres(url):
        return {"echo": False, "hide_parameters": True}
    pool = memory_pool_config()
    return {
        "echo": False,
        "hide_parameters": True,
        "poolclass": TimedQueuePool,
        "pool_size": pool.pool_size,
        "max_overflow": pool.max_overflow,
        "pool_timeout": pool.pool_timeout,
        "pool_pre_ping": True,
        "pool_recycle": pool.pool_recycle,
        "connect_args": _pgbouncer_connect_args(),
    }


def _direct_engine_kwargs(url: str) -> dict[str, Any]:
    """``create_async_engine`` kwargs for the DIRECT (non-PgBouncer) pool.

    A SMALL pool: it serves only session-pinned work (advisory locks, the LISTEN/NOTIFY listener),
    which needs a stable backend. It connects directly, so prepared-statement caching stays ON.
    """
    if not _is_postgres(url):
        return {"echo": False, "hide_parameters": True}
    settings = _settings.get_memory_settings()
    return {
        "echo": False,
        "hide_parameters": True,
        "pool_size": settings.direct_db_pool_size,
        "max_overflow": settings.direct_db_max_overflow,
        "pool_timeout": settings.direct_db_pool_timeout,
        "pool_pre_ping": True,
        "pool_recycle": settings.db_pool_recycle,
    }


class _MemoryPoolSession(Session):
    """Sync Session subclass that scopes the ``after_begin`` ``SET LOCAL statement_timeout``
    listener below to memory-pool sessions only; the untimed sessionmaker and the SQLite test
    engine use the default ``Session`` and never fire it."""


@event.listens_for(_MemoryPoolSession, "after_begin")
def _memory_set_local_statement_timeout(_session: Any, transaction: Any, connection: Any) -> None:
    """Bound every memory-pool transaction with a Postgres ``statement_timeout``.

    Re-applied inside each transaction via ``SET LOCAL``: under PgBouncer transaction pooling the
    server backend is un-pinned between transactions, so a timeout set once on the physical
    connection does not reliably survive. The value is an int from validated settings, so the
    f-string is injection-safe (and Postgres SET rejects bind parameters anyway).
    """
    # A SAVEPOINT begin dispatches after_begin too, but it is not a new transaction: re-issuing
    # the bound would clobber any HIGHER value the enclosing transaction had since set (the
    # consolidation worker override), and Postgres keeps a SET LOCAL made inside a savepoint
    # after RELEASE, so the clobber would outlive it.
    if transaction.nested:
        return
    ms = _settings.get_memory_settings().memory_db_statement_timeout_ms
    connection.exec_driver_sql(f"SET LOCAL statement_timeout = {ms}")


def memory_database_url() -> str:
    """The database URL the memory pool targets."""
    return _settings.get_memory_settings().effective_memory_database_url


def memory_direct_database_url() -> str:
    """The database URL of memory's DIRECT (non-PgBouncer) connections."""
    return _settings.get_memory_settings().effective_memory_direct_database_url


def _sqlite_file_parent(url: str) -> Path | None:
    db_url = make_url(url)
    if db_url.get_backend_name() != "sqlite" or db_url.database in (None, "", ":memory:"):
        return None
    return Path(db_url.database).parent


def get_memory_engine() -> AsyncEngine:
    """Return the memory async engine, creating it on first call."""
    global _engine
    with _singleton_lock:
        engine = _engine
        if engine is None:
            url = memory_database_url()
            if (parent := _sqlite_file_parent(url)) is not None:
                parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            engine = create_async_engine(url, **_memory_engine_kwargs(url))
            if engine.dialect.name == "sqlite":
                event.listen(engine.sync_engine, "connect", _apply_sqlite_pragmas)
            _engine = engine
            logger.info(
                f"Memory DB engine created: {make_url(url).render_as_string(hide_password=True)}"
            )
        return engine


def get_memory_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Return the memory sessionmaker. On Postgres its sessions are ``_MemoryPoolSession`` so the
    per-transaction ``SET LOCAL statement_timeout`` fires for memory-pool work only."""
    global _sessionmaker
    with _singleton_lock:
        maker = _sessionmaker
        if maker is None:
            engine = get_memory_engine()
            session_class = _MemoryPoolSession if engine.dialect.name == "postgresql" else Session
            maker = async_sessionmaker(
                engine, expire_on_commit=False, sync_session_class=session_class
            )
            _sessionmaker = maker
        return maker


def get_untimed_memory_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """A sessionmaker on the memory engine with NO statement-timeout bound, for the one reader
    (the owner export) whose single transaction legitimately outlives it."""
    global _untimed_sessionmaker
    with _singleton_lock:
        maker = _untimed_sessionmaker
        if maker is None:
            maker = async_sessionmaker(get_memory_engine(), expire_on_commit=False)
            _untimed_sessionmaker = maker
        return maker


def get_direct_engine() -> AsyncEngine:
    """Return the DIRECT (non-PgBouncer) async engine for session-pinned work.

    Advisory locks and the LISTEN/NOTIFY listener hold state on ONE server backend across
    statements; PgBouncer transaction pooling un-pins the backend between transactions and
    silently breaks them. On non-Postgres (SQLite, test-only) it IS the memory engine.
    """
    global _direct_engine
    with _singleton_lock:
        url = _settings.get_memory_settings().effective_memory_direct_database_url
        if not _is_postgres(url):
            return get_memory_engine()
        engine = _direct_engine
        if engine is None:
            engine = create_async_engine(url, **_direct_engine_kwargs(url))
            _direct_engine = engine
            logger.info(
                f"Memory direct DB engine created: "
                f"{make_url(url).render_as_string(hide_password=True)}"
            )
        return engine


def get_direct_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Return the direct sessionmaker; the memory one on SQLite (test-only)."""
    global _direct_sessionmaker
    with _singleton_lock:
        if not _is_postgres(_settings.get_memory_settings().effective_memory_direct_database_url):
            return get_memory_sessionmaker()
        maker = _direct_sessionmaker
        if maker is None:
            maker = async_sessionmaker(get_direct_engine(), expire_on_commit=False)
            _direct_sessionmaker = maker
        return maker


async def init_memory_engine() -> None:
    """Create the engines and sessionmakers (called from a lifespan after migrations ran)."""
    get_memory_engine()
    get_memory_sessionmaker()
    get_direct_engine()
    get_direct_sessionmaker()


async def dispose_memory_engine() -> None:
    """Dispose every memory engine and reset the singletons. Called from lifespan teardown."""
    global _engine, _sessionmaker, _untimed_sessionmaker, _direct_engine, _direct_sessionmaker
    global _borrowed
    with _singleton_lock:
        engines = list(
            {
                id(engine): engine
                for engine in (_direct_engine, None if _borrowed else _engine)
                if engine is not None
            }.values()
        )
        _engine = _direct_engine = None
        _sessionmaker = _untimed_sessionmaker = _direct_sessionmaker = None
        _borrowed = False
    failures: list[Exception] = []
    cancelled: asyncio.CancelledError | None = None
    for engine in engines:
        try:
            await engine.dispose()
        except asyncio.CancelledError as exc:
            # The engines are already detached from the singletons, so skipping the rest would
            # leak their pools; finish every disposal, then surface the cancellation.
            cancelled = cancelled or exc
        except Exception as exc:
            failures.append(exc)
    if cancelled is not None:
        raise cancelled
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise ExceptionGroup("Memory engine disposal failed", failures)


def use_memory_engine(engine: AsyncEngine, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    """Point memory at an engine that already exists: a test fixture's, or, for one SQLite file
    shared with the application, the application's own. Memory does not dispose a borrowed
    engine; its owner does. Reset with ``reset_memory_engine_for_testing``.

    The engine must give each session its own connection, because on one shared connection a
    rollback of one session also undoes the work of another."""
    global _engine, _sessionmaker, _untimed_sessionmaker, _borrowed
    with _singleton_lock:
        _engine = engine
        _sessionmaker = sessionmaker
        _untimed_sessionmaker = None
        _borrowed = True


def reset_memory_engine_for_testing() -> None:
    """Reset every singleton so the next call rebuilds from settings."""
    global _engine, _sessionmaker, _untimed_sessionmaker, _direct_engine, _direct_sessionmaker
    global _borrowed
    with _singleton_lock:
        _engine = _direct_engine = None
        _sessionmaker = _untimed_sessionmaker = _direct_sessionmaker = None
        _borrowed = False
