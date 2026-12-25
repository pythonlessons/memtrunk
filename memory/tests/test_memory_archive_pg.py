"""Tier-2 live-PostgreSQL proof of the archive step of the retention batch.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The SQLite tests in test_memory_archive_batch.py cannot
show that on asyncpg:

* the parent delete returns the archive columns and the insert accepts the compressed bytes;
* a failing archive write rolls the parent delete back with the rest of the batch;
* the all-or-none content check lets an owner without consent keep ids and metadata only.

The second part of the file proves four more things on PostgreSQL: the erase of loose turns, the
retention rule of enrichment, a failed read of a sweep or a count, and the plan of the first read
of the parked sweep. Its cases use the ``sm`` fixture, and the archive cases do not request it.

The file also runs the cases of the memory graph in ``graph_lock_pg_cases.py`` and the cases of
the parked sweep in ``parked_expiry_pg_cases.py``. The latter use their ``bed`` fixture.
"""

# ruff: noqa: F401, F811 -- the imported tests and fixtures are collected and requested by name

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Iterator
from typing import Any

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import event, func, select, text
from sqlalchemy.exc import DBAPIError

from memtrunk_memory import api
from memtrunk_memory.repositories import graph, parked_turns, session_memory, stats
from memtrunk_memory.repositories.erase_guard import try_writer_lock
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryConcept,
    MemoryPrincipal,
    SessionMemory,
    SessionMemoryArchive,
)
from memtrunk_memory.shared.platform.engine import get_memory_engine
from memtrunk_memory.shared.settings import get_memory_settings
from memtrunk_memory.shared.zstd_codec import decompress_text
from tests import erase_loose_turns_support as loose
from tests import parked_expiry_support as parked
from tests.erase_race_support import USER, configure, waits_for_a_lock
from tests.graph_lock_pg_cases import (
    emptied,
    test_a_large_enrichment_batch_and_a_project_delete_both_succeed,
    test_a_long_writer_of_one_user_does_not_stop_the_delete_of_another,
    test_a_mention_pass_that_times_out_once_writes_in_the_second_attempt,
    test_a_retention_delete_during_the_mention_pass_leaves_no_mention,
    test_the_mention_pass_and_the_parked_sweep_both_succeed,
    test_the_next_sweep_repeats_a_delete_that_a_deadlock_ended,
)
from tests.graph_pg_support import short_timeout
from tests.parked_expiry_pg_cases import (
    bed,
    test_a_session_of_two_projects_is_read_and_expired_by_project,
    test_a_switch_waits_for_the_delete_that_read_the_gate,
    test_an_open_switch_wakes_the_job_and_keeps_the_turns,
    test_the_turns_of_a_closed_project_expire,
)
from tests.settings_support import reset_settings_caches
from tests.test_digest_chunk_coverage import QUIET
from tests.test_enrichment_retention_skip import (
    test_a_deleted_row_does_not_come_again,
    test_a_late_turn_that_no_digest_covers_gets_its_row,
    test_a_turn_that_no_digest_reads_is_not_made_again,
    test_active_days_count_each_scope_on_its_own,
    test_the_backlog_counts_leave_out_the_skipped_turns,
    test_the_skip_rule_reads_client_text_as_the_digest_does,
    test_the_lane_of_live_sessions_skips_the_same_turns,
)
from tests.test_erase_of_loose_turns import (
    test_a_captured_turn_that_waits_for_enrichment_is_erased_too,
    test_a_session_erase_deletes_the_chunks_of_a_turn_that_it_takes,
    test_a_session_erase_takes_the_turns_that_follow_its_project,
    test_an_archived_turn_places_a_later_turn,
    test_an_erase_takes_only_the_turns_that_follow_its_project,
    test_captured_turns_of_one_time_keep_their_order,
    test_no_digest_reads_a_turn_of_the_erased_project,
    test_the_project_counts_hold_the_turns_that_an_erase_takes,
    test_the_session_counts_hold_the_turns_that_an_erase_takes,
)
from tests.test_erase_of_waiting_turns import (
    test_a_session_with_every_turn_in_the_archive_is_placed,
    test_a_turn_behind_a_captured_turn_of_another_project_stays_with_it,
    test_a_turn_that_no_digest_read_is_erased,
    test_a_turn_that_only_the_stored_rows_put_in_the_project_moves,
    test_an_archived_turn_with_no_project_is_erased,
)
from tests.test_hidden_row_counts_pg import _node_types, _plans, _statements
from tests.test_memory_archive_batch import (
    _delete_old,
    _principal,
    _seed,
    _stamp,
    _text,
    _turn,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)
from tests.test_parked_expiry_failures import _parked_user, warnings

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)


@pytest_asyncio.fixture(autouse=True)
async def _empty_tables(pg_sessionmaker, monkeypatch):
    monkeypatch.setattr(extensions, "_registered", [])
    yield
    async with pg_sessionmaker() as session:
        for model in (SessionMemoryArchive, MemoryConcept, SessionMemory, MemoryPrincipal):
            await session.execute(model.__table__.delete())
        await session.commit()


async def _archive(sm) -> list[SessionMemoryArchive]:
    async with sm() as session:
        return list(await session.scalars(select(SessionMemoryArchive).order_by("id")))


async def _count(sm, model) -> int:
    async with sm() as session:
        return await session.scalar(select(func.count()).select_from(model)) or 0


async def test_an_archiving_batch_keeps_the_text_of_a_consenting_owner_and_only_the_metadata_of_another(
    pg_sessionmaker,
) -> None:
    await _principal("a", opted_in=True)
    await _principal("b", opted_in=False)
    await _seed(
        _turn("consented", days_ago=10),
        _turn("withheld secret", days_ago=10, user="b"),
        _turn("new", days_ago=0),
    )

    assert await _delete_old(archive=True) == 2

    rows = {row.userId: row for row in await _archive(pg_sessionmaker)}
    assert _text(rows["a"]) == "consented"
    assert (rows["b"].contentZ, rows["b"].codec, rows["b"].rawBytes) == (None, None, None)
    assert await _count(pg_sessionmaker, SessionMemory) == 1


async def test_a_failing_archive_write_rolls_the_parent_delete_back_on_postgresql(
    pg_sessionmaker, monkeypatch
) -> None:
    await _principal("a", opted_in=True)
    old = await _seed(*(_turn(f"old-{n}", days_ago=10) for n in range(3)))
    async with pg_sessionmaker() as session:
        session.add_all(
            MemoryConcept(memoryId=memory_id, userId="a", concept="c") for memory_id in old
        )
        await session.commit()
    monkeypatch.setattr(session_memory, "_archive_row", lambda *a, **k: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        await _delete_old(archive=True)

    assert await _count(pg_sessionmaker, SessionMemory) == 3
    assert await _count(pg_sessionmaker, MemoryConcept) == 3
    assert await _count(pg_sessionmaker, SessionMemoryArchive) == 0


async def test_a_rejected_archive_insert_rolls_the_parent_delete_back_on_postgresql(
    pg_sessionmaker, monkeypatch
) -> None:
    await _principal("a", opted_in=True)
    await _seed(_turn("old", days_ago=10))
    real = session_memory._archive_row

    def half_content(*args, **kwargs):
        row = real(*args, **kwargs)
        row["codec"] = None
        return row

    monkeypatch.setattr(session_memory, "_archive_row", half_content)

    with pytest.raises(DBAPIError) as info:
        await _delete_old(archive=True)

    assert isinstance(info.value.orig.__cause__, asyncpg.CheckViolationError)
    assert await _count(pg_sessionmaker, SessionMemory) == 1
    assert await _count(pg_sessionmaker, SessionMemoryArchive) == 0


async def test_a_held_memory_is_neither_archived_nor_deleted_on_postgresql(
    pg_sessionmaker, monkeypatch
) -> None:
    await _principal("a", opted_in=True)
    held_id, _other = await _seed(_turn("held", days_ago=10), _turn("expired", days_ago=10))
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(
        extensions,
        "_registered",
        [MemoryExtension(retention_hold=lambda: SessionMemory.id == held_id)],
    )

    assert await _delete_old(archive=True) == 1

    assert [_text(row) for row in await _archive(pg_sessionmaker)] == ["expired"]
    async with pg_sessionmaker() as session:
        assert list(await session.scalars(select(SessionMemory.content))) == ["held"]


async def test_the_stored_frame_round_trips_through_bytea_on_postgresql(pg_sessionmaker) -> None:
    await _principal("a", opted_in=True)
    text = "naïve café 你好 " * 500
    await _seed(_turn(text, days_ago=10))

    assert await _delete_old(archive=True) == 1

    (row,) = await _archive(pg_sessionmaker)
    assert row.contentZ is not None and len(row.contentZ) < len(text.encode())
    assert decompress_text(row.contentZ, row.codec, row.rawBytes) == text


async def _until_a_statement_waits_on_a_lock(sm, blocker_pid: int) -> None:
    blocked = text("SELECT count(*) FROM pg_stat_activity WHERE :pid = ANY(pg_blocking_pids(pid))")
    for _ in range(200):
        # A transaction does not list a connection that opens after its first pg_stat_activity read.
        async with sm() as session:
            if await session.scalar(blocked, {"pid": blocker_pid}):
                return
        await asyncio.sleep(0.05)
    raise AssertionError("no statement waited on a row lock")


@pytest.mark.parametrize("project", ["/p", None])
async def test_an_erase_that_waits_on_an_uncommitted_archiving_batch_leaves_no_archive_row(
    pg_sessionmaker, project: str | None
) -> None:
    await _principal("a", opted_in=True)
    row = _turn("expired", days_ago=10)
    row.project = project
    await _seed(row)

    async def erase() -> int:
        async with pg_sessionmaker() as session:
            erased = await (
                session_memory.delete_null_project(session, user_id="a")
                if project is None
                else session_memory.delete_by_project(session, user_id="a", project=project)
            )
            await session.commit()
            return erased

    async with pg_sessionmaker() as sweep:
        assert (
            await session_memory.delete_old(
                sweep, _stamp(5), limit=100, grace_cutoff_iso=_stamp(5), archive=True
            )
            == 1
        )
        sweep_pid = await sweep.scalar(text("SELECT pg_backend_pid()"))
        erasing = asyncio.create_task(erase())
        await _until_a_statement_waits_on_a_lock(pg_sessionmaker, sweep_pid)
        assert not erasing.done()
        await sweep.commit()
    assert await asyncio.wait_for(erasing, timeout=10) == 0

    assert await _count(pg_sessionmaker, SessionMemory) == 0
    assert await _count(pg_sessionmaker, SessionMemoryArchive) == 0


# --- erase of loose turns, retention rule and failed reads ----------------------------------------


@pytest_asyncio.fixture
async def sm(pg_sessionmaker, monkeypatch):
    """The migrated scratch database of one tenant, with empty tables after each test."""
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    configure(monkeypatch)
    reset_settings_caches()
    get_memory_settings.cache_clear()
    await api.set_memory_settings(QUIET)
    yield pg_sessionmaker
    async with pg_sessionmaker() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


async def test_a_session_erase_waits_for_a_writer_before_it_places_the_turns(sm) -> None:
    await loose.add(sm, 1, loose.B)
    follower = "a turn that a writer stores while the erase waits"
    async with sm() as writer:
        assert await try_writer_lock(writer, USER)
        writer.add(
            SessionMemory(
                userId=USER,
                sessionId=loose.SESSION,
                ts=loose.ts(2),
                role="user",
                content=follower,
                tier="working",
                enrichedAt=loose.ts(2),
            )
        )
        await writer.flush()
        erasing = asyncio.create_task(loose.erase_sessions())
        done, _pending = await asyncio.wait({erasing}, timeout=1)
        assert not done
        await writer.commit()

    result = await asyncio.wait_for(erasing, timeout=30)

    assert result["deleted"]["session_memory"] == 2
    assert await loose.stored_texts(sm) == set()


@pytest.fixture
def sql_error(sm) -> Iterator[list]:
    """Replace each statement that an installed rule names with one that PostgreSQL refuses."""
    engine = get_memory_engine().sync_engine
    rules: list = []

    def listener(_conn, _cursor, statement, parameters, _context, _many):
        if any(rule(statement, tuple(parameters)) for rule in rules):
            return "SELECT 1/0", ()
        return statement, parameters

    event.listen(engine, "before_cursor_execute", listener, retval=True)
    yield rules
    event.remove(engine, "before_cursor_execute", listener)


@pytest.mark.parametrize(
    "fails",
    [
        lambda statement, params: (
            "GROUP BY consolidation_job.id" in statement and "healthy" not in params
        ),
        lambda statement, params: "turns_before" in statement and "broken" in params,
    ],
    ids=["first_statement", "placing_pass"],
)
async def test_a_real_sql_error_of_one_user_leaves_the_others(
    sm, sql_error, warnings, fails
) -> None:
    broken = await _parked_user(sm, "broken", loose=True)
    healthy = await _parked_user(sm, "healthy", loose=True)
    await parked.settings()
    sql_error.append(fails)

    with pytest.raises(DBAPIError):
        await parked.sweep(sm)

    assert await parked.kept(sm, broken + healthy) == broken
    assert any("DBAPIError" in line or "ProgrammingError" in line for line in warnings)
    assert not any("quasarmarker" in line for line in warnings)


async def test_a_real_sql_error_in_the_placing_read_keeps_the_stored_project_counts(
    sm, sql_error, warnings
) -> None:
    await loose.add(sm, 1, loose.B)
    await loose.add(sm, 2, None)
    sql_error.append(lambda statement, _params: "turns_before" in statement)

    async with sm() as session, session.begin():
        counts = await stats.project_counts(sm, user_id=USER, session=session)
        assert await session.scalar(select(func.count()).select_from(SessionMemory)) == 2

    assert counts == {loose.B: 1, "(none)": 1}
    assert any("waiting turns not counted" in line for line in warnings)
    assert not any("division" in line for line in warnings)


@pytest.fixture
def transactions(sm) -> Iterator[list[list[tuple[str, Any]]]]:
    """The statements and parameters of each transaction that ends, in the order that they ran."""
    engine = get_memory_engine().sync_engine
    running: dict[Any, list[tuple[str, Any]]] = {}
    ended: list[list[tuple[str, Any]]] = []

    def record(conn, _cursor, statement, parameters, _context, _many) -> None:
        running.setdefault(conn, []).append((statement, parameters))

    def end(conn) -> None:
        ended.append(running.pop(conn, []))

    event.listen(engine, "before_cursor_execute", record)
    event.listen(engine, "commit", end)
    event.listen(engine, "rollback", end)
    yield ended
    event.remove(engine, "before_cursor_execute", record)
    event.remove(engine, "commit", end)
    event.remove(engine, "rollback", end)


def _takes_the_graph_lock(statement: str, parameters: Any) -> bool:
    exclusive = "pg_advisory_xact_lock(" in statement
    return exclusive and any(str(p).startswith("memory-entity-graph:") for p in parameters)


async def test_no_memory_delete_follows_the_graph_lock_in_a_sweep(sm, transactions) -> None:
    """A delete after the graph lock can deadlock with a writer of entities."""
    await parked.switch(sm, on=False)
    ids = [await parked.turn(sm), await parked.turn(sm, project=None, ts=parked.NEWER)]
    await parked.park(sm)
    await parked.settings()
    async with sm() as session, session.begin():
        names = await graph.upsert_entities(
            session, user_id=USER, names=["Invoice Service"], ts_iso=parked.OLD
        )
        for memory_id in ids:
            await graph.link_mentions(
                session, user_id=USER, entity_ids=list(names.values()), memory_id=memory_id
            )
    transactions.clear()

    assert await parked.sweep(sm) == 2

    deletes = locks = 0
    for statements in transactions:
        locked = False
        for statement, parameters in statements:
            locked = locked or _takes_the_graph_lock(statement, parameters)
            if re.match(r"DELETE FROM session_memory\s", statement):
                assert not locked
                deletes += 1
        locks += locked
    assert (deletes, locks) == (2, 2)


def _sqlstate(error: BaseException) -> str:
    return getattr(getattr(error, "orig", None), "sqlstate", None) or type(error).__name__


async def test_a_writer_that_asks_for_the_graph_lock_meets_no_deadlock_in_a_sweep(
    sm, monkeypatch
) -> None:
    """The writer holds the row of the second turn and then asks for the graph lock. A sweep that
    deletes both turns in one transaction holds that lock while it waits for the row."""
    await parked.switch(sm, on=False)
    own = await parked.turn(sm)
    follower = await parked.turn(sm, project=None, ts=parked.NEWER)
    await parked.park(sm)
    await parked.settings()
    async with sm() as session, session.begin():
        names = await graph.upsert_entities(
            session, user_id=USER, names=["Invoice Service"], ts_iso=parked.OLD
        )
        await graph.link_mentions(
            session, user_id=USER, entity_ids=list(names.values()), memory_id=follower
        )
    locked, asked = asyncio.Event(), asyncio.Event()
    real = graph.reconcile_entities

    async def reconcile(session: Any, touched: Any) -> None:
        await real(session, touched)
        if touched and not locked.is_set():
            locked.set()
            await asked.wait()

    monkeypatch.setattr(graph, "reconcile_entities", reconcile)

    async with asyncio.timeout(30), sm() as writer:
        row = select(SessionMemory.id).where(SessionMemory.id == own)
        await writer.execute(row.with_for_update(read=True, key_share=True))

        async def write() -> None:
            try:
                await graph.lock_entity_graph(writer, USER)
                await writer.commit()
            except BaseException:
                await writer.rollback()
                raise

        sweeping = asyncio.create_task(parked.sweep(sm))
        await locked.wait()
        writing = asyncio.create_task(write())
        assert await waits_for_a_lock(sm, writing)
        asked.set()
        results = await asyncio.gather(sweeping, writing, return_exceptions=True)

    assert [_sqlstate(result) for result in results if isinstance(result, BaseException)] == []
    assert results[0] == 2
    assert await parked.kept(sm, [own, follower]) == []


# 500 users with one parked session each, among 20,000 sessions of 5 turns in 3 projects.
_PARKED_JOBS = """
INSERT INTO consolidation_job
    ("userId", "sessionId", status, "lastDeferReason", deferrals, "nextAttemptAt", "createdAt",
     "updatedAt")
SELECT 'u' || n, 's-' || n, 'pending', 'gate_off', 3, '2999-01-01T00:00:00.000Z',
    '2020-01-01T00:00:00.000Z', '2020-01-01T00:00:00.000Z'
FROM generate_series(0, 499) AS n
"""
_TURNS = """
INSERT INTO session_memory
    ("userId", "sessionId", project, ts, role, tier, content, "enrichedAt")
SELECT 'u' || (n % 20000 % 500), 's-' || (n % 20000), '/w/p' || (n % 3),
    '2020-01-01T00:00:00.000Z', 'user', 'working', 'turn ' || n, '2020-01-01T00:00:00.000Z'
FROM generate_series(0, 99999) AS n
"""


async def test_the_first_read_of_old_parked_turns_reads_the_memories_through_an_index(
    sm, migrated_url
) -> None:
    async with sm() as session, session.begin():
        for statement in (_PARKED_JOBS, _TURNS):
            await session.execute(text(statement))
        for table in ("consolidation_job", "session_memory"):
            await session.execute(text(f"ANALYZE {table}"))

    def read() -> Any:
        return parked_turns.old_parked_turns(
            sm, cutoff_iso=parked.NEWER, grace_cutoff_iso=None, deadline=0.0, failures=[]
        )

    (statement,) = await _statements(read, sm)
    (plan,) = await _plans(migrated_url, [statement])

    kinds = _node_types(plan)
    assert ("Seq Scan", "session_memory") not in kinds, kinds
    assert any(name and name.startswith("ix_session_memory_") for _, name in kinds), kinds
    assert len(await read()) == 1500
