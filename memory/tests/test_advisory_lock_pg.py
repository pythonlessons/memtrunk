"""Live PostgreSQL proof of ``locks.try_advisory_lock``.

Runs only when MEMTRUNK_TEST_PG_DIRECT_URL is set. SQLite has no advisory locks.

* While the lock is held, its connection is idle, has no open transaction and holds no snapshot.
* Another connection cannot take the lock until the block ends, also after an error or a cancel.
* A failed release closes the connection, so the lock does not stay on a pooled connection.

The last test runs how an erase writes its marks (erase_mark_scenarios.py). An erase locks the mark
rows after its advisory lock of the user, so they are the second lock of the same transaction.
"""

from __future__ import annotations

import asyncio
import os

import pytest
import pytest_asyncio
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.platform import locks
from memtrunk_memory.shared.settings import get_memory_settings
from tests.erase_mark_scenarios import WRITE_CASES, statements  # noqa: F401
from tests.test_project_share_pg import processes, schema_template  # noqa: F401
from tests.test_recall_loop_scope import providers  # noqa: F401

_PG_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL") or ""
pytestmark = pytest.mark.skipif(
    not _PG_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

_HOLDER = text(
    "SELECT a.state, a.xact_start, a.backend_xmin FROM pg_locks l "
    "JOIN pg_stat_activity a ON a.pid = l.pid "
    "WHERE l.locktype = 'advisory' AND l.granted AND l.objsubid = 1 "
    "AND (l.classid::bigint << 32 | l.objid::bigint) = :k "
    "AND l.database = (SELECT oid FROM pg_database WHERE datname = current_database())"
)


@pytest.fixture
def key() -> int:
    return int.from_bytes(os.urandom(7), "big")


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(locks.logger, "warn", seen.append)
    return seen


@pytest_asyncio.fixture(autouse=True)
async def _direct_engine(monkeypatch: pytest.MonkeyPatch):
    for name in ("MEMORY_DATABASE_URL", "MEMORY_DATABASE_DIRECT_URL"):
        monkeypatch.setenv(name, _PG_URL)
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    yield
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    get_memory_settings.cache_clear()


@pytest_asyncio.fixture
async def outside():
    """A connection of another process, as far as PostgreSQL can tell."""
    engine = create_async_engine(_PG_URL, poolclass=NullPool, isolation_level="AUTOCOMMIT")
    async with engine.connect() as connection:
        yield connection
    await engine.dispose()


async def _can_take(outside, key: int) -> bool:
    taken = (await outside.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": key})).scalar()
    if taken:
        await outside.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
    return bool(taken)


async def test_the_holder_has_no_open_transaction(outside, key: int) -> None:
    async with locks.try_advisory_lock(key) as acquired:
        assert acquired is True
        assert (await outside.execute(_HOLDER, {"k": key})).all() == [("idle", None, None)]
        assert await _can_take(outside, key) is False
    assert await _can_take(outside, key) is True


async def test_a_second_caller_gets_no_lock_and_releases_none(
    outside, key: int, warnings: list[str]
) -> None:
    async with locks.try_advisory_lock(key):
        async with locks.try_advisory_lock(key) as second:
            assert second is False
        assert await _can_take(outside, key) is False
    assert warnings == []


async def test_a_failed_commit_leaves_no_lock(outside, key: int) -> None:
    def refuse(_conn) -> None:
        raise LookupError

    engine = db_engine.get_direct_engine().sync_engine
    event.listen(engine, "commit", refuse)
    try:
        with pytest.raises(LookupError):
            async with locks.try_advisory_lock(key):
                pass
    finally:
        event.remove(engine, "commit", refuse)
    assert await _can_take(outside, key) is True


async def test_a_connection_that_a_cancel_closed_needs_no_release(
    key: int, warnings: list[str]
) -> None:
    async with db_engine.get_direct_engine().connect() as connection:
        await connection.invalidate()
        await locks._unlock(connection, key)
    assert warnings == []


@pytest.mark.parametrize("ending", ["error", "cancel"])
async def test_a_block_that_does_not_finish_releases_the_lock(outside, key: int, ending) -> None:
    held = asyncio.Event()

    async def work() -> None:
        async with locks.try_advisory_lock(key):
            held.set()
            if ending == "error":
                raise LookupError
            await asyncio.Event().wait()

    task = asyncio.create_task(work())
    await held.wait()
    if ending == "cancel":
        task.cancel()
    with pytest.raises(LookupError if ending == "error" else asyncio.CancelledError):
        await task
    assert await _can_take(outside, key) is True


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_a_failed_release_leaves_no_lock_on_a_pooled_connection(
    outside, key: int, warnings: list[str], failure: type[BaseException]
) -> None:
    def refuse(_conn, _cursor, statement, *_args) -> None:
        if "pg_advisory_unlock" in statement:
            raise failure

    engine = db_engine.get_direct_engine().sync_engine
    event.listen(engine, "before_cursor_execute", refuse)
    try:
        if failure is RuntimeError:
            async with locks.try_advisory_lock(key):
                pass
            assert warnings == ["Advisory unlock failed, its connection is closed: RuntimeError"]
        else:
            with pytest.raises(asyncio.CancelledError):
                async with locks.try_advisory_lock(key):
                    pass
    finally:
        event.remove(engine, "before_cursor_execute", refuse)

    async with asyncio.timeout(5):
        while not await _can_take(outside, key):
            await asyncio.sleep(0.05)


async def test_a_connection_that_breaks_during_the_work_raises_nothing(
    outside, key: int, warnings: list[str]
) -> None:
    async with locks.try_advisory_lock(key):
        ended = await outside.execute(
            text(
                "SELECT pg_terminate_backend(pid, 5000) FROM pg_locks "
                "WHERE locktype = 'advisory' AND granted AND objid = (:k & 4294967295)::oid"
            ),
            {"k": key},
        )
        assert ended.scalars().all() == [True]
    assert len(warnings) == 1
    async with locks.try_advisory_lock(key) as again:
        assert again is True


async def test_a_release_that_finds_no_lock_gives_a_warning(key: int, warnings: list[str]) -> None:
    async with db_engine.get_direct_engine().connect() as connection:
        await locks._unlock(connection, key)

    (warning,) = warnings
    assert "MEMORY_DATABASE_DIRECT_URL" in warning


@pytest.mark.parametrize("case", WRITE_CASES, ids=lambda case: case.__name__)
async def test_the_erase_marks_of_an_erase(processes, statements, case) -> None:  # noqa: F811
    await case(processes, statements)
