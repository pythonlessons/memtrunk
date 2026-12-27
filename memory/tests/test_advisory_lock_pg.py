"""Live PostgreSQL proof of ``locks.try_advisory_lock`` and of the locks of a session erase.

Runs only when MEMTRUNK_TEST_PG_DIRECT_URL is set. SQLite has no advisory locks.

* While the lock is held, its connection is idle, has no open transaction and holds no snapshot.
* Another connection cannot take the lock until the block ends, also after an error or a cancel.
* A failed release closes the connection, so the lock does not stay on a pooled connection.
* A release of relations waits for a writer that adds a source.
* A real deadlock ends an erase, and the erase runs again.

The session erase also needs PostgreSQL for two more points. asyncpg refuses a statement with more
than 32767 bind parameters. A query over the source lists must not join its id set, because
PostgreSQL can read a joined set again for each row. The scenarios are in
session_erase_support.py.

The tests in between run how an erase writes its marks (erase_mark_scenarios.py). An erase locks
the mark rows after its advisory lock of the user, so they are the last lock of the same transaction.

The last test runs the claim guards of the consolidation queue (test_claim_lease_races.py).
The place reads and the lock order of the two retention sweeps are in places_lock_pg_cases.py.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import event, select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall, AdminResult
from memtrunk_memory.repositories import (
    erase_guard,
    graph,
    id_sets,
    restatement,
    session_erasure,
)
from memtrunk_memory.shared.models import MemoryRelation, SessionMemory
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.platform import locks
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings
from tests import session_erase_support as support
from tests import test_claim_lease_races as claim_races
from tests.capture_support import capture_turn
from tests.erase_mark_scenarios import WRITE_CASES, mark, statements  # noqa: F401
from tests.erase_race_support import waits_for_a_lock
from tests.places_lock_pg_cases import (  # noqa: F401
    queue,
    test_a_batch_with_no_place_to_store_waits_for_the_other_sweep,
    test_a_capture_sweep_locks_doomed_and_waiting_turns_in_id_order_on_postgresql,
    test_the_archive_sweep_locks_no_memory_row,
    test_the_archive_sweep_stores_its_places_after_the_memory_sweep,
    test_the_enrichment_holds_the_free_turns_in_id_order_on_postgresql,
    test_the_reads_place_turns_by_captured_rows,
    test_the_two_sweeps_store_their_places_in_turn,
)
from tests.session_erase_support import PROJECT, add, derived, memory, new_user
from tests.test_migration_revisions_pg import _dsn
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)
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
async def test_the_erase_marks_of_an_erase(processes, statements, case) -> None:
    await case(processes, statements)


async def test_a_session_of_more_ids_than_a_statement_can_bind_erases(pg_sessionmaker) -> None:
    # asyncpg binds at most 32767 parameters. SQLAlchemy sends a list of values that a statement
    # uses two times only once, so the set itself must pass the limit.
    await support.large_session_erases(33_000)


def _nodes(plan: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield plan
    for child in plan.get("Plans", ()):
        yield from _nodes(child)


class _Captured(Exception):
    pass


async def _plan(sm, marker: str, run: Callable[[Any], Awaitable[Any]]) -> list[dict[str, Any]]:
    """The nodes of the plan of the first statement of *run* that holds *marker*, with a
    ``work_mem`` that the id set of the statement does not fit in."""
    sent: list[tuple[str, Any]] = []

    def capture(_conn, _cursor, statement, parameters, *_args) -> None:
        if marker in statement:
            sent.append((statement, parameters))
            raise _Captured

    async with sm() as session:
        connection = await session.connection()
        event.listen(connection.sync_connection, "before_cursor_execute", capture)
        with pytest.raises(_Captured):
            await run(session)
    async with sm() as session, session.begin():
        await session.execute(text("SET LOCAL work_mem = '64kB'"))
        statement, parameters = sent[0]
        connection = await session.connection()
        result = await connection.exec_driver_sql(
            "EXPLAIN (ANALYZE, FORMAT JSON) " + statement, parameters
        )
        (plan,) = result.fetchone()
    plan = json.loads(plan) if isinstance(plan, str) else plan
    return list(_nodes(plan[0]["Plan"]))


_WIDE = list(range(1, 20_001))  # ids that do not fit in the work_mem of _plan


@pytest.mark.parametrize("column", ["sourceIds", "sourceMemoryIds"])
async def test_a_list_query_joins_no_id_set(pg_sessionmaker, column: str) -> None:
    user = new_user()
    await add(*(derived(user, [1]) for _ in range(300)))
    await support.add_relations(*(support.relation(user, [1]) for _ in range(100)))
    model = SessionMemory if column == "sourceIds" else MemoryRelation

    async def run(session: Any) -> None:
        listed = getattr(model, column)
        query = id_sets.naming(session, model.id, listed, _WIDE).where(model.userId == user)
        await session.execute(query)

    plan = await _plan(pg_sessionmaker, "json_array_elements", run)

    # A join with the id set reads it again for each row here. The statement then meets its
    # time limit, or the plan holds the set as a table.
    assert [n for n in plan if n.get("Function Name") == "unnest"] == []


async def test_a_release_on_a_connection_that_keeps_statements_gets_no_generic_plan(
    pg_sessionmaker, migrated_url: str
) -> None:
    user = new_user()
    await support.add_relations(*(support.relation(user, [n]) for n in range(1, 501)))
    engine = create_async_engine(migrated_url)  # it keeps its prepared statements
    try:
        async with AsyncSession(engine) as session, session.begin():
            await session.execute(text("SET LOCAL statement_timeout = 5000"))
            # Small sets first, on ids that no relation names. The large set comes last.
            for run in range(8):
                assert (await graph.release_relations(session, user, [10**9 + run]))[0] == 0
            assert (await graph.release_relations(session, user, range(1, 150_001)))[0] == 500
            # The pattern is a parameter, so that this statement does not match itself.
            plans = text(
                "SELECT generic_plans, custom_plans FROM pg_prepared_statements "
                "WHERE statement LIKE :pattern"
            )
            found = await session.execute(plans, {"pattern": "%json_array_elements%"})
            (runs,) = found.all()
    finally:
        await engine.dispose()

    assert tuple(runs) == (0, 9)


async def test_a_handover_reads_no_id_set_again_for_each_row(pg_sessionmaker) -> None:
    user = new_user()

    async def run(session: Any) -> None:
        doomed = select(SessionMemory.id).where(
            SessionMemory.userId == user, SessionMemory.id.in_(id_sets.id_select(session, _WIDE))
        )
        await restatement.hand_over(session, user, doomed)

    plan = await _plan(pg_sessionmaker, "unnest", run)

    # A NOT IN stays a subplan. PostgreSQL turns the anti join into a join.
    assert [n for n in plan if n.get("Parent Relationship") == "SubPlan"] == []


@pytest.mark.parametrize("old_source_stays", [True, False], ids=["kept", "only-source-goes"])
async def test_a_release_waits_for_a_writer_that_adds_a_source(
    pg_sessionmaker, monkeypatch: pytest.MonkeyPatch, old_source_stays: bool
) -> None:
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    get_memory_settings.cache_clear()
    user = new_user()
    erased, kept, added = await add(memory(user), memory(user, "s2"), memory(user, "s3"))
    old = [erased, kept] if old_source_stays else [erased]

    async def state(session: Any, sources: list[int]) -> None:
        names = await graph.upsert_entities(
            session, user_id=user, names=["alpha", "beta"], ts_iso=support.stamp(20)
        )
        await graph.upsert_relation(
            session,
            user_id=user,
            source_entity_id=names["alpha"],
            target_entity_id=names["beta"],
            relation_type="uses",
            weight=1.0,
            source_memory_ids=sources,
            ts_iso=support.stamp(20),
        )

    async with pg_sessionmaker() as session, session.begin():
        await state(session, old)
    async with pg_sessionmaker() as writer:
        await state(writer, [added])
        await writer.flush()
        erase = asyncio.ensure_future(support.erase(user))
        async with asyncio.timeout(30):
            assert await waits_for_a_lock(pg_sessionmaker, erase)
        await writer.commit()
    await erase

    (relation,) = (await support.relations(user)).values()
    assert relation.sourceMemoryIds == sorted({*old, added} - {erased})


async def test_a_large_session_with_mixed_lineage_refuses(pg_sessionmaker) -> None:
    await support.large_session_with_mixed_lineage_refuses(5_001)


@pytest.mark.parametrize("order", [("s1", "s2"), ("s2", "s1")], ids="-".join)
async def test_a_shared_relation_goes_with_its_last_session(
    pg_sessionmaker, order: tuple[str, str]
) -> None:
    await support.shared_relation_goes_with_its_last_session(order)


async def test_an_erase_of_both_sessions_deletes_their_relation(pg_sessionmaker) -> None:
    await support.both_sessions_in_one_erase()


async def test_each_relation_keeps_its_remaining_sources(pg_sessionmaker) -> None:
    await support.each_relation_keeps_its_remaining_sources()


@pytest.mark.parametrize("level", [1, 2])
async def test_a_missing_parent_in_a_chain_of_derived_rows_refuses(
    pg_sessionmaker, level: int
) -> None:
    await support.chain_with_a_missing_parent(level)


async def _deadlocked(url: str, row_id: int, turn_id: int, erase: Awaitable[Any]) -> Any:
    """Run *erase* into a deadlock with a second connection and return its result.

    The writer locks a capture turn, which the erase deletes after its memory rows. When the
    erase waits for that lock, the writer updates a memory row that the erase deleted. Only the
    erase has a short ``deadlock_timeout``, so PostgreSQL ends the erase."""
    writer = await asyncpg.connect(**_dsn(url))
    try:
        async with writer.transaction():
            await writer.execute("SET LOCAL deadlock_timeout = '60s'")
            await writer.execute(
                'UPDATE memory_capture_turn SET project = project WHERE "id" = $1', turn_id
            )
            task = asyncio.ensure_future(erase)
            async with asyncio.timeout(30):
                assert await waits_for_a_lock(get_memory_sessionmaker(), task)
            await writer.execute(
                'UPDATE session_memory SET "content" = "content" WHERE "id" = $1', row_id
            )
        return await task
    finally:
        await writer.close()


@pytest.mark.parametrize("kind", ["session", "project"])
async def test_an_erase_that_a_real_deadlock_ends_runs_again(
    pg_sessionmaker, migrated_url: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    owner = await asyncpg.connect(**_dsn(migrated_url))
    try:
        name = migrated_url.rsplit("/", 1)[1]
        # The writer must join the wait before the deadlock check of the erase.
        await owner.execute(f"ALTER DATABASE \"{name}\" SET deadlock_timeout = '3s'")
    finally:
        await owner.close()
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    get_memory_settings.cache_clear()
    monkeypatch.setattr(erase_guard, "_PAUSE_S", 0)
    user = new_user()
    (row_id,) = await add(memory(user))
    turn = capture_turn(
        userId=user, project=PROJECT, sessionId="s1", role="user", content="t", ts=support.stamp(1)
    )
    async with pg_sessionmaker() as session, session.begin():
        session.add(turn)
    module = session_erasure if kind == "session" else admin_projects
    real = module.lock_for_erase
    attempts: list[str] = []

    async def counted(session: Any, user_id: str) -> None:
        attempts.append(user_id)
        await real(session, user_id)

    monkeypatch.setattr(module, "lock_for_erase", counted)
    actor = support.actor(user)
    body = {"project": PROJECT, "sessionIds": ["s1"]}
    erase = (
        admin_sessions.erase_sessions(actor, AdminCall(body=body))
        if kind == "session"
        else admin_projects.delete_project(actor, AdminCall(body={"project": PROJECT}))
    )

    result: AdminResult = await _deadlocked(migrated_url, row_id, turn.id, erase)

    assert len(attempts) == 2
    if kind == "session":
        assert result.body["deleted"]["session_memory"] == 1
        assert result.body["deleted"]["memory_capture_turn"] == 1
    else:
        assert result.body["deletedMemories"] == 1
    assert await support.memory_ids(user) == set()
    assert await mark(user) is not None


@pytest.mark.parametrize("scenario", claim_races.PG_SCENARIOS)
async def test_the_queue_writes_keep_to_their_claim(pg_sessionmaker, monkeypatch, scenario) -> None:
    await scenario(pg_sessionmaker, monkeypatch)
