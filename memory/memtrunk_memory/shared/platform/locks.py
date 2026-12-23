"""Cross-process singletons via Postgres session-level advisory locks: duplicate-tolerant sweeps
and the fail-closed worker-set lock."""

from __future__ import annotations

import asyncio
import hashlib
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from .engine import get_direct_engine
from .logs import logger


@asynccontextmanager
async def try_advisory_lock(key: int) -> AsyncIterator[bool]:
    """Non-blocking, fixed-key advisory lock guarding cross-color duplicate sweeps across
    blue-green deploy colors. Yields whether the lock was acquired. No-op (always yields True)
    on non-Postgres engines (the SQLite test engine has no advisory locks) — defense-in-depth
    only; the periodic sweepers that use it are duplicate-tolerant.

    Runs on the DIRECT engine: a session-level advisory lock held across statements needs a
    stable backend that PgBouncer transaction pooling does not give. Behind such a pooler, set
    ``MEMORY_DATABASE_DIRECT_URL``. Without it, the lock can stay held on the pooler after the
    release, and later passes then skip.
    """
    engine = get_direct_engine()
    if engine.dialect.name != "postgresql":
        yield True
        return
    async with engine.connect() as conn:
        acquired = False
        try:
            result = await conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": key})
            acquired = bool(result.scalar())
            # The lock belongs to the session, so it survives the commit. An open transaction can
            # keep PostgreSQL from removing dead rows for as long as the caller works.
            await conn.commit()
            yield acquired
        finally:
            if acquired:
                await _unlock(conn, key)


async def _unlock(conn: AsyncConnection, key: int) -> None:
    """Release the lock. When that fails, close the connection, which releases it too.

    A connection that goes back to the pool with the lock would keep it for its whole life.
    """
    if conn.invalidated:  # a cancel closed the connection, and the lock went with it
        return
    try:
        result = await conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
        released = bool(result.scalar())
    except BaseException as exc:
        await conn.invalidate()
        if not isinstance(exc, Exception):
            raise
        logger.warn(f"Advisory unlock failed, its connection is closed: {type(exc).__name__}")
        return
    if not released:
        logger.warn(
            "An advisory release found no lock on its connection. The lock can still be held, so "
            "later passes can skip. Behind a transaction pooler, set MEMORY_DATABASE_DIRECT_URL to "
            "a direct connection."
        )


# Frozen: blake2b-hashed into the advisory key, so renaming the label makes a process on the old
# name and one on the new take different locks and run two worker sets against one database. It is
# the label the gateway's in-process memory set took before the service existed, so that set and
# the standalone service exclude each other on memory's database. Rename only in a full stop/start
# deploy where no old-label process can be alive.
MEMORY_WORKER_LOCK_LABEL = "memtrunk:memory-worker-singleton"

_ACQUIRE_DEADLINE_SEC = 30.0
_RETRY_MIN_DELAY_SEC = 0.5
_RETRY_MAX_DELAY_SEC = 5.0

_worker_lock_conn: AsyncConnection | None = None


def advisory_key(label: str) -> int:
    """Stable signed 64-bit advisory-lock key for *label*."""
    return int.from_bytes(
        hashlib.blake2b(label.encode(), digest_size=8).digest(), "big", signed=True
    )


async def _try_claim(key: int) -> AsyncConnection | None:
    conn = await get_direct_engine().connect()
    acquired = False
    try:
        raw = await conn.get_raw_connection()
        asyncpg_conn: Any = raw.driver_connection
        acquired = await asyncpg_conn.fetchval("SELECT pg_try_advisory_lock($1)", key)
    finally:
        if not acquired:
            await conn.close()
    return conn if acquired else None


async def acquire_memory_worker_lock() -> None:
    """Claim the worker-set singleton lock for this process's whole lifetime, or raise.

    Fail-CLOSED: a second worker set against one database would double-run enrichment and
    consolidation, so contention past the retry budget raises ``RuntimeError`` and the caller lets
    it abort startup. The budget absorbs a rolling restart, where the outgoing process still holds
    the session-scoped lock until its connection closes. Held on a raw asyncpg connection of the
    DIRECT engine (PgBouncer transaction pooling would drop a session lock between statements).
    No-op on non-PostgreSQL engines and when this process already holds it.
    """
    global _worker_lock_conn
    if _worker_lock_conn is not None or get_direct_engine().dialect.name != "postgresql":
        return
    key = advisory_key(MEMORY_WORKER_LOCK_LABEL)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _ACQUIRE_DEADLINE_SEC
    delay = _RETRY_MIN_DELAY_SEC
    while (conn := await _try_claim(key)) is None:
        if (remaining := deadline - loop.time()) <= 0:
            logger.error(
                "Memory-worker-singleton advisory lock still held by another process after "
                f"{_ACQUIRE_DEADLINE_SEC:.0f}s: refusing to start a second worker set"
            )
            raise RuntimeError("memory workers are already running against this database")
        logger.warn(
            f"Memory-worker-singleton advisory lock held by another process; retrying for up to "
            f"{remaining:.0f}s more"
        )
        await asyncio.sleep(min(delay * (1.0 + random.random()), remaining))
        delay = min(delay * 2, _RETRY_MAX_DELAY_SEC)
    _worker_lock_conn = conn
    logger.info("Memory-worker-singleton advisory lock acquired")


async def release_memory_worker_lock() -> None:
    """Release the worker-set lock. Safe to call when never acquired."""
    global _worker_lock_conn
    conn, _worker_lock_conn = _worker_lock_conn, None
    if conn is None:
        return
    try:
        raw = await conn.get_raw_connection()
        asyncpg_conn: Any = raw.driver_connection
        await asyncpg_conn.execute(
            "SELECT pg_advisory_unlock($1)", advisory_key(MEMORY_WORKER_LOCK_LABEL)
        )
    except Exception as exc:  # noqa: BLE001 - the connection closing below releases it anyway
        logger.warn(f"Memory-worker-singleton advisory unlock failed: {exc}", exc_info=True)
    finally:
        await conn.close()
