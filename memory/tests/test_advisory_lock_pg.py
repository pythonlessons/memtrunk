"""Live PostgreSQL proof of ``locks.try_advisory_lock`` and of the graph lock of one user.

Runs only when MEMTRUNK_TEST_PG_DIRECT_URL is set. SQLite has no advisory locks.

* While the lock is held, its connection is idle, has no open transaction and holds no snapshot.
* Another connection cannot take the lock until the block ends, also after an error or a cancel.
* A failed release closes the connection, so the lock does not stay on a pooled connection.
* A wait for the graph lock or the erase lock has a time limit of its own, and it leaves the
  statement timeout.
* A transaction takes the graph lock of a user one time, also after a savepoint rollback.
* ``entities prune`` waits for a writer of the graph, and it skips a user whose erase runs.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os

import pytest
import pytest_asyncio
from sqlalchemy import event, func, select, text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.ingestion import entity_cleanup, mention_pass
from memtrunk_memory.ingestion.statement_timeout import apply_worker_statement_timeout
from memtrunk_memory.repositories import erase_guard, graph, lock_wait
from memtrunk_memory.shared.models import MemoryEntity
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.platform import locks
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings
from tests.erase_race_support import waits_for_a_lock
from tests.graph_pg_support import (  # noqa: F401 (fixtures)
    TS,
    graph_state,
    new_user,
    seed,
    short_timeout,
)
from tests.session_erase_support import actor
from tests.test_entity_orphan_cleanup import (
    _PROJECT,
    _entity,
    _memory,
    _mention,
    _relation,
    _store,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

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


@pytest.mark.parametrize("holder", ["writer", "delete"])
async def test_a_lock_wait_longer_than_the_statement_timeout_succeeds(
    pg_sessionmaker, short_timeout, holder
):
    user = new_user()
    memory, _, _ = await seed(user)
    after: list[str] = []

    async def wait() -> None:
        async with get_memory_sessionmaker()() as session, session.begin():
            if holder == "writer":
                await graph.close_delete(session, {user: [memory]}, ())
            else:
                await graph.upsert_entities(session, user_id=user, names=["new"], ts_iso=TS)
            after.append(await session.scalar(text("SHOW statement_timeout")))

    async with get_memory_sessionmaker()() as session, session.begin():
        await graph.lock_entity_graph(session, user, exclusive=holder == "delete")
        task = asyncio.create_task(wait())
        assert await waits_for_a_lock(pg_sessionmaker, task)
        await asyncio.wait({task}, timeout=1.5)
        assert not task.done()

    await task
    assert after == ["1s"]


async def test_the_lock_keeps_a_higher_statement_timeout(pg_sessionmaker):
    async with get_memory_sessionmaker()() as session, session.begin():
        await apply_worker_statement_timeout(session, 60_000)
        await graph.lock_entity_graph(session, new_user())
        assert await session.scalar(text("SHOW statement_timeout")) == "1min"


async def test_a_failed_lock_in_a_savepoint_leaves_the_statement_timeout(
    pg_sessionmaker, short_timeout, monkeypatch
):
    monkeypatch.setattr(lock_wait, "LOCK_WAIT_MS", 1200)
    user = new_user()
    async with get_memory_sessionmaker()() as holder, holder.begin():
        await graph.lock_entity_graph(holder, user, exclusive=True)
        async with get_memory_sessionmaker()() as session, session.begin():
            with pytest.raises(Exception, match="statement timeout"):
                async with session.begin_nested():
                    await graph.lock_entity_graph(session, user)
            assert await session.scalar(text("SHOW statement_timeout")) == "1s"


@pytest.mark.parametrize("support", ["mention", "relation-source"])
async def test_the_cleanup_keeps_what_a_writer_of_the_same_time_supports(pg_sessionmaker, support):
    user = new_user()
    (live,) = await _store(_memory(userId=user))
    one, two = await _store(_entity("one", user_id=user), _entity("two", user_id=user))
    if support == "relation-source":
        await _store(_relation(one, two, live + 1_000_000, user_id=user))

    async with get_memory_sessionmaker()() as writer, writer.begin():
        await graph.upsert_entities(writer, user_id=user, names=["one", "two"], ts_iso=TS)
        task = asyncio.create_task(
            entity_cleanup.prune(get_memory_sessionmaker(), users=[user], delete=True)
        )
        assert await waits_for_a_lock(pg_sessionmaker, task)
        if support == "mention":
            await graph.link_mentions(writer, user_id=user, entity_ids=[one, two], memory_id=live)
        else:
            await graph.upsert_relation(
                writer,
                user_id=user,
                source_entity_id=one,
                target_entity_id=two,
                relation_type="uses",
                weight=0.5,
                source_memory_ids=[live],
                ts_iso=TS,
            )
    (result,) = await task

    assert (result.relations, result.mentions, result.entities) == (0, 0, 0)
    entities, mentions, sources = await graph_state(user)
    assert set(entities) == {"one", "two"}
    if support == "relation-source":
        assert sources == [[live, live + 1_000_000]]


async def test_the_cleanup_counts_and_deletes_on_postgresql(pg_sessionmaker):
    user = new_user()
    memory, one, two = await seed(user)
    dead, idle = await _store(_entity("dead", user_id=user), _entity("idle", user_id=user))
    await _store(
        _relation(dead, idle, memory + 1_000_000, user_id=user),
        _mention(dead, memory + 1_000_000, user_id=user),
    )
    sm = get_memory_sessionmaker()

    (planned,) = await entity_cleanup.prune(sm, users=[user], delete=False)
    (done,) = await entity_cleanup.prune(sm, users=[user], delete=True)
    (again,) = await entity_cleanup.prune(sm, users=[user], delete=True)

    assert (planned.relations, planned.mentions, planned.entities) == (1, 1, 2)
    assert (done.relations, done.mentions, done.entities) == (1, 1, 2)
    assert (again.relations, again.mentions, again.entities) == (0, 0, 0)
    assert set((await graph_state(user))[0]) == {"one", "two"}
    assert user in [r.user_id for r in await entity_cleanup.prune(sm, users=None, delete=False)]


async def test_the_cleanup_skips_a_user_while_an_erase_runs(pg_sessionmaker):
    user = new_user()
    await _store(_entity("idle", user_id=user))

    async with get_memory_sessionmaker()() as erase, erase.begin():
        await erase_guard.lock_for_erase(erase, user)
        (result,) = await entity_cleanup.prune(get_memory_sessionmaker(), users=[user], delete=True)

    assert (result.skipped, result.entities) == (True, 0)
    async with get_memory_sessionmaker()() as session:
        count = select(func.count()).where(MemoryEntity.userId == user)
        assert await session.scalar(count) == 1


async def test_a_project_delete_waits_past_the_statement_timeout_for_a_writer(
    pg_sessionmaker, short_timeout
):
    user = new_user()
    await seed(user)

    async with get_memory_sessionmaker()() as writer, writer.begin():
        assert await erase_guard.try_writer_lock(writer, user)
        call = AdminCall(body={"project": _PROJECT})
        task = asyncio.create_task(admin_projects.delete_project(actor(user), call))
        assert await waits_for_a_lock(pg_sessionmaker, task)
        await asyncio.wait({task}, timeout=1.5)
        assert not task.done()

    assert (await task).body["deletedMemories"] == 1


async def test_the_erase_lock_leaves_the_statement_timeout(pg_sessionmaker, short_timeout):
    async with get_memory_sessionmaker()() as session, session.begin():
        await erase_guard.lock_for_erase(session, new_user())
        assert await session.scalar(text("SHOW statement_timeout")) == "1s"


@pytest.fixture
def lock_statements(pg_sessionmaker) -> list[str]:
    """Each statement of the engine that takes an advisory lock."""
    seen: list[str] = []

    def record(conn, cursor, statement, *_args) -> None:
        if "pg_advisory_xact_lock" in statement:
            seen.append(statement)

    event.listen(pg_sessionmaker.kw["bind"].sync_engine, "before_cursor_execute", record)
    return seen


async def test_a_transaction_takes_the_graph_lock_of_a_user_one_time(
    pg_sessionmaker, lock_statements
):
    user = new_user()

    async with get_memory_sessionmaker()() as session:
        for name in ("one", "two"):
            await graph.upsert_entities(session, user_id=user, names=[name], ts_iso=TS)
        async with session.begin_nested():
            await graph.lock_entity_graph(session, user)
        assert len(lock_statements) == 1
        await graph.lock_entity_graph(session, user, exclusive=True)
        await graph.lock_entity_graph(session, new_user())
        assert len(lock_statements) == 3
        await session.commit()
        await graph.lock_entity_graph(session, user)

    assert len(lock_statements) == 4


async def test_a_mention_transaction_takes_the_graph_lock_one_time(
    pg_sessionmaker, lock_statements
):
    user = new_user()
    memories = [_memory(userId=user, content=f"We use Name{n} here.") for n in range(3)]
    await _store(*memories)
    names = ("id", "userId", "content", "ts", "enrichedAt", "role", "project", "sessionId")
    rows = [{name: getattr(row, name) for name in names} for row in memories]

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    # The erase lock has the seed 0, so only the graph lock has this seed.
    graph_locks = [s for s in lock_statements if f", {graph._LOCK_SEED}))" in s]
    assert len(graph_locks) == 1
    assert len((await graph_state(user))[1]) == 3


async def test_a_savepoint_rollback_releases_the_lock_and_the_next_call_takes_it_again(
    pg_sessionmaker, lock_statements
):
    user = new_user()

    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(text("SELECT 1"))
        with pytest.raises(LookupError):
            async with session.begin_nested():
                await graph.lock_entity_graph(session, user, exclusive=True)
                raise LookupError
        await graph.lock_entity_graph(session, user, exclusive=True)
        assert len(lock_statements) == 2
        # PostgreSQL holds it: a writer of the same user waits.
        writer = asyncio.create_task(_lock_shared(user))
        assert await waits_for_a_lock(pg_sessionmaker, writer)

    await writer


async def _lock_shared(user: str) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await graph.lock_entity_graph(session, user)
