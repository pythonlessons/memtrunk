"""The memory worker set runs at most once per database: one fail-closed advisory lock.

The lock's label is frozen because it is hashed into the key: the gateway's in-process memory set
took this same lock on memory's database, so while both exist they exclude each other only if they
derive the same number. The first block pins that number and the no-op paths without a server; the
second proves the lock against a live PostgreSQL (``MEMTRUNK_TEST_PG_DIRECT_URL``).
"""

from __future__ import annotations

import os

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from memtrunk_memory.shared.platform import locks
from tests.settings_support import reset_settings_caches

PINNED_KEY = 6098305841837307389


def test_the_label_and_key_are_the_ones_the_gateway_derives() -> None:
    assert locks.MEMORY_WORKER_LOCK_LABEL == "memtrunk:memory-worker-singleton"
    assert locks.advisory_key(locks.MEMORY_WORKER_LOCK_LABEL) == PINNED_KEY
    assert -(2**63) <= PINNED_KEY < 2**63


def test_the_key_is_a_pure_function_of_the_label() -> None:
    assert locks.advisory_key("a") == locks.advisory_key("a") != locks.advisory_key("b")


async def test_the_lock_is_a_noop_without_postgres_and_release_is_always_safe(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("MEMORY_DATABASE_URL", "MEMORY_DATABASE_DIRECT_URL"):
        monkeypatch.setenv(name, "sqlite+aiosqlite:///:memory:")
    reset_settings_caches()
    await locks.acquire_memory_worker_lock()
    assert locks._worker_lock_conn is None
    await locks.release_memory_worker_lock()
    await locks.release_memory_worker_lock()


_PG_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")
pg = pytest.mark.skipif(not _PG_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)")


@pytest_asyncio.fixture
async def pg_memory(monkeypatch: pytest.MonkeyPatch):
    from memtrunk_memory.shared.platform import engine as db_engine
    from memtrunk_memory.shared.settings import get_memory_settings

    monkeypatch.setenv("MEMORY_DATABASE_URL", _PG_URL or "")
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", _PG_URL or "")
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    yield
    await locks.release_memory_worker_lock()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    get_memory_settings.cache_clear()


async def _try_lock_from_outside() -> bool:
    """Whether a brand-new connection (another process, as far as PostgreSQL can tell) can take
    the lock; it lets go again straight away."""
    engine = create_async_engine(_PG_URL or "", poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            got = bool(
                (
                    await connection.execute(
                        text("SELECT pg_try_advisory_lock(:k)"), {"k": PINNED_KEY}
                    )
                ).scalar()
            )
            if got:
                await connection.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": PINNED_KEY})
            return got
    finally:
        await engine.dispose()


@pg
async def test_the_held_lock_excludes_every_other_connection_until_released(pg_memory) -> None:
    assert await _try_lock_from_outside() is True
    await locks.acquire_memory_worker_lock()
    assert await _try_lock_from_outside() is False
    await locks.acquire_memory_worker_lock()
    assert await _try_lock_from_outside() is False
    await locks.release_memory_worker_lock()
    assert await _try_lock_from_outside() is True


@pg
async def test_a_second_worker_set_refuses_instead_of_double_running(
    pg_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(locks, "_ACQUIRE_DEADLINE_SEC", 1.0)
    monkeypatch.setattr(locks, "_RETRY_MIN_DELAY_SEC", 0.1)
    engine = create_async_engine(_PG_URL or "", poolclass=NullPool)
    async with engine.connect() as holder:
        await holder.execute(text("SELECT pg_advisory_lock(:k)"), {"k": PINNED_KEY})
        with pytest.raises(RuntimeError, match="already running"):
            await locks.acquire_memory_worker_lock()
        assert locks._worker_lock_conn is None
        await holder.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": PINNED_KEY})
    await engine.dispose()
    await locks.acquire_memory_worker_lock()
    assert await _try_lock_from_outside() is False


@pg
async def test_a_rolling_restart_acquires_once_the_outgoing_holder_lets_go(
    pg_memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    monkeypatch.setattr(locks, "_ACQUIRE_DEADLINE_SEC", 10.0)
    monkeypatch.setattr(locks, "_RETRY_MIN_DELAY_SEC", 0.1)
    engine = create_async_engine(_PG_URL or "", poolclass=NullPool)
    async with engine.connect() as holder:
        await holder.execute(text("SELECT pg_advisory_lock(:k)"), {"k": PINNED_KEY})
        pending = asyncio.create_task(locks.acquire_memory_worker_lock())
        await asyncio.sleep(0.5)
        assert not pending.done()
        await holder.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": PINNED_KEY})
        await asyncio.wait_for(pending, timeout=8)
    await engine.dispose()
    assert locks._worker_lock_conn is not None
