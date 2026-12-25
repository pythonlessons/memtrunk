"""Cases of the memory graph on PostgreSQL: the graph lock of a user, the enrichment mention pass
and the parked sweep next to the deletes.

``test_memory_archive_pg.py`` imports and runs them. That file holds the database fixtures, the
``sm`` fixture and the PostgreSQL switch.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.ingestion import enrichment, mention_pass
from memtrunk_memory.repositories import graph, lock_wait, parked_turns, session_memory
from memtrunk_memory.shared.models import MemoryBase, MemoryConcept, SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings
from tests import parked_expiry_support as parked
from tests.capture_support import insert_capture_turns
from tests.erase_race_support import USER, waits_for_a_lock
from tests.graph_pg_support import TS, delete_project, graph_state, new_user, seed
from tests.session_erase_support import actor
from tests.test_entity_orphan_cleanup import _PROJECT, _memory, _store

_OLD = "2020-01-01T00:00:00.000Z"
_NAMED = "We decided to keep the Invoice service in the Shared repository."


@pytest_asyncio.fixture
async def emptied(pg_sessionmaker):
    """Other cases of the importing file count the rows of a sweep, so no row stays."""
    yield
    async with pg_sessionmaker() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


@contextlib.asynccontextmanager
async def _writer(user: str) -> AsyncIterator[AsyncSession]:
    """A writer transaction that holds the graph lock of *user* and commits at the end."""
    async with get_memory_sessionmaker()() as session:
        await graph.upsert_entities(session, user_id=user, names=["writer"], ts_iso=TS)
        yield session
        await session.commit()


@pytest.mark.usefixtures("emptied")
async def test_a_long_writer_of_one_user_does_not_stop_the_delete_of_another(pg_sessionmaker):
    busy, user = new_user(), new_user()
    await seed(user)

    async with _writer(busy):
        assert await asyncio.wait_for(delete_project(user), timeout=20) == 1

    assert await graph_state(user) == ({}, set(), [])


async def _stored(user: str, count: int) -> list[dict[str, Any]]:
    memories = [
        _memory(userId=user, project="/kept", content=f"We use Kept{n} here.") for n in range(count)
    ]
    await _store(*memories)
    names = ("id", "userId", "content", "ts", "enrichedAt", "role", "project", "sessionId")
    return [{name: getattr(row, name) for name in names} for row in memories]


@pytest.mark.usefixtures("emptied")
@pytest.mark.parametrize("deleted", [False, True], ids=["kept", "deleted"])
async def test_a_mention_pass_that_times_out_once_writes_in_the_second_attempt(
    pg_sessionmaker, short_timeout, monkeypatch, deleted
):
    monkeypatch.setattr(lock_wait, "LOCK_WAIT_MS", 0)  # the lock wait ends with the default timeout
    user = new_user()
    rows = await _stored(user, 2)
    attempts: list[str] = []
    held = get_memory_sessionmaker()()
    await graph.lock_entity_graph(held, user, exclusive=True)
    real = mention_pass._write

    async def write(sm, user_id, group) -> None:
        try:
            await real(sm, user_id, group)
        except Exception as exc:
            attempts.append(exc.orig.sqlstate)  # type: ignore[attr-defined]
            if deleted:
                async with sm() as session, session.begin():
                    await session.execute(
                        SessionMemory.__table__.delete().where(SessionMemory.id == rows[0]["id"])
                    )
            await held.close()
            raise

    monkeypatch.setattr(mention_pass, "_write", write)

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    assert attempts == ["57014"]
    expected = {row["id"] for row in rows[1 if deleted else 0 :]}
    assert (await graph_state(user))[1] == expected


@pytest.mark.usefixtures("emptied")
async def test_a_large_enrichment_batch_and_a_project_delete_both_succeed(
    pg_sessionmaker, monkeypatch
):
    # No part of this test depends on the speed of the host.
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    get_memory_settings.cache_clear()
    user = new_user()
    await seed(user)
    turns = [
        {
            "userId": user,
            "sessionId": "s2",
            "project": "/kept",
            "ts": TS,
            "role": "user",
            "content": f"We decided to keep the Name{n} service in the Shared repository.",
        }
        for n in range(150)
    ]
    async with get_memory_sessionmaker()() as session, session.begin():
        await insert_capture_turns(session, turns)

    async def batch_size(_sm: Any) -> int:
        return len(turns)

    monkeypatch.setattr(enrichment, "_current_batch_size", batch_size)
    monkeypatch.setattr(enrichment, "get_embedder", lambda: None)
    warnings: list[str] = []
    monkeypatch.setattr(mention_pass.logger, "warn", lambda message, **_: warnings.append(message))
    deletes: list[asyncio.Task[Any]] = []
    done_before: list[bool] = []
    real_upsert, real_write = mention_pass.upsert_entities, mention_pass._write

    async def upsert(session: AsyncSession, **kwargs: Any) -> Any:
        result = await real_upsert(session, **kwargs)
        if not deletes:
            call = AdminCall(body={"project": _PROJECT})
            deletes.append(asyncio.create_task(admin_projects.delete_project(actor(user), call)))
            assert await waits_for_a_lock(pg_sessionmaker, deletes[0])
        return result

    async def write(*args: Any) -> None:
        # The delete gets in between two transactions of the pass, not after the last one.
        if deletes:
            await asyncio.wait_for(asyncio.shield(deletes[0]), timeout=60)
            done_before.append(True)
        await real_write(*args)

    monkeypatch.setattr(mention_pass, "upsert_entities", upsert)
    monkeypatch.setattr(mention_pass, "_write", write)

    assert await enrichment.enrich_batch(pg_sessionmaker) == len(turns)

    assert (await deletes[0]).body["deletedMemories"] == 1
    assert done_before and warnings == []
    entities, mentions, sources = await graph_state(user)
    assert "one" not in entities and "two" not in entities and sources == []
    assert entities["shared"] == len(mentions) == len(turns)


@pytest.mark.usefixtures("emptied")
@pytest.mark.parametrize("first", ["pass", "delete"])
async def test_a_retention_delete_during_the_mention_pass_leaves_no_mention(
    pg_sessionmaker, monkeypatch, first
):
    user = new_user()
    (memory,) = await _store(_memory(userId=user, ts=_OLD, content="We use Orphan here."))
    async with get_memory_sessionmaker()() as session:
        row = await session.get(SessionMemory, memory)
    names = ("id", "userId", "content", "ts", "enrichedAt", "role", "project", "sessionId")
    rows = [{name: getattr(row, name) for name in names}]

    async def expire(session: AsyncSession) -> None:
        clause = SessionMemory.userId == user
        assert await session_memory._delete_doomed_batch(session, clause, 10, archive=False) == 1

    if first == "delete":
        async with get_memory_sessionmaker()() as session, session.begin():
            await expire(session)
            task = asyncio.create_task(
                mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)
            )
            assert await waits_for_a_lock(pg_sessionmaker, task)
        await task
    else:
        deletes: list[asyncio.Task[None]] = []
        real = mention_pass.upsert_entities

        async def upsert(session: AsyncSession, **kwargs: Any) -> Any:
            # The row lock of the pass stops a delete only. An update of the row does not wait.
            async with get_memory_sessionmaker()() as other, other.begin():
                touch = SessionMemory.__table__.update().where(SessionMemory.id == memory)
                await asyncio.wait_for(other.execute(touch.values(accessCount=1)), timeout=5)

            async def run() -> None:
                async with get_memory_sessionmaker()() as other, other.begin():
                    await expire(other)

            deletes.append(asyncio.create_task(run()))
            assert await waits_for_a_lock(pg_sessionmaker, deletes[0])
            return await real(session, **kwargs)

        monkeypatch.setattr(mention_pass, "upsert_entities", upsert)
        await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)
        await deletes[0]

    assert await graph_state(user) == ({}, set(), [])


async def _parked_pair(sm) -> tuple[int, int]:
    """Two old turns of a parked job. The sweep deletes ``first`` in its first batch and
    ``second`` in the next one. ``first`` has an entity mention, so its batch takes the graph
    lock. Each turn has a concept."""
    await parked.switch(sm, on=False)
    second = await parked.turn(sm, content=_NAMED)
    first = await parked.turn(sm, project=None, ts=parked.NEWER)
    await parked.park(sm)
    await parked.settings(action="retain-inactive")
    async with sm() as session, session.begin():
        names = await graph.upsert_entities(
            session, user_id=USER, names=["Ledger"], ts_iso=parked.OLD
        )
        await graph.link_mentions(
            session, user_id=USER, entity_ids=list(names.values()), memory_id=first
        )
        session.add_all(
            MemoryConcept(memoryId=memory_id, userId=USER, concept="c")
            for memory_id in (first, second)
        )
    return first, second


async def _row(sm, memory_id: int) -> dict[str, Any]:
    async with sm() as session:
        row = await session.get(SessionMemory, memory_id)
    names = ("id", "userId", "content", "ts", "enrichedAt", "role", "project", "sessionId")
    return {name: getattr(row, name) for name in names}


async def _concepts(sm) -> list[int]:
    async with sm() as session:
        return sorted(await session.scalars(select(MemoryConcept.memoryId)))


def _failed_writes(monkeypatch) -> list[str]:
    """The SQLSTATE of each failed transaction of the mention pass."""
    failed: list[str] = []
    real = mention_pass._write

    async def write(*args: Any) -> None:
        try:
            await real(*args)
        except DBAPIError as exc:
            failed.append(exc.orig.sqlstate)  # type: ignore[union-attr]
            raise

    monkeypatch.setattr(mention_pass, "_write", write)
    return failed


async def test_the_mention_pass_and_the_parked_sweep_both_succeed(sm, monkeypatch) -> None:
    """The writer holds the row of the second turn and waits for the graph lock of the first
    batch. A second batch in that transaction would wait for the row, and close the circle."""
    first, second = await _parked_pair(sm)
    rows = [await _row(sm, second)]
    failed = _failed_writes(monkeypatch)
    linked: list[int] = []
    paused, asked = asyncio.Event(), asyncio.Event()
    real_reconcile, real_link = graph.reconcile_entities, mention_pass.link_mentions

    async def reconcile(session: AsyncSession, touched: Any) -> int:
        deleted = await real_reconcile(session, touched)
        if not paused.is_set():
            paused.set()
            await asked.wait()
        return deleted

    async def link(session: AsyncSession, **kwargs: Any) -> None:
        linked.append(kwargs["memory_id"])
        await real_link(session, **kwargs)

    monkeypatch.setattr(graph, "reconcile_entities", reconcile)
    monkeypatch.setattr(mention_pass, "link_mentions", link)

    async with asyncio.timeout(30):
        sweeping = asyncio.create_task(parked.sweep(sm))
        await paused.wait()
        writing = asyncio.create_task(mention_pass.link_batch_mentions(sm, rows))
        assert await waits_for_a_lock(sm, writing)
        asked.set()
        assert await sweeping == 2
        await writing

    assert failed == [] and linked == [second]
    assert await parked.kept(sm, [first, second]) == []
    assert await parked.archived(sm) == sorted([first, second])
    assert await _concepts(sm) == []
    assert await graph_state(USER) == ({}, set(), [])


async def test_the_next_sweep_repeats_a_delete_that_a_deadlock_ended(sm, monkeypatch) -> None:
    """PostgreSQL ends the sweep and not the writer. The circle is made here: the second batch
    takes the graph lock before its delete, which the product code does not do."""
    first, second = await _parked_pair(sm)
    rows = [await _row(sm, second)]
    failed = _failed_writes(monkeypatch)
    writing: list[asyncio.Task[None]] = []
    batches = 0
    real_batch, real_begin = parked_turns._delete_doomed_batch, mention_pass.begin_write

    async def patient(session: AsyncSession) -> None:
        await real_begin(session)
        # The writer looks for the circle late, so the sweep finds it first. A superuser may.
        await session.execute(text("SET LOCAL deadlock_timeout = '20s'"))

    async def batch(session: AsyncSession, clause: Any, limit: int, *, archive: bool) -> int:
        nonlocal batches
        batches += 1
        if batches == 2:
            await graph.lock_entity_graph(session, USER, exclusive=True)
            writing.append(asyncio.create_task(mention_pass.link_batch_mentions(sm, rows)))
            assert await waits_for_a_lock(sm, writing[0])
        return await real_batch(session, clause, limit, archive=archive)

    monkeypatch.setattr(mention_pass, "begin_write", patient)
    monkeypatch.setattr(parked_turns, "_delete_doomed_batch", batch)

    async with asyncio.timeout(30):
        with pytest.raises(DBAPIError) as ended:
            await parked.sweep(sm)
        await writing[0]

    assert ended.value.orig.sqlstate == "40P01"  # type: ignore[union-attr]
    assert failed == []
    # The first batch stays committed. Nothing of the second turn is half deleted.
    assert await parked.kept(sm, [first, second]) == [second]
    assert await parked.archived(sm) == [first]
    assert await _concepts(sm) == [second]
    entities, mentions, _ = await graph_state(USER)
    assert mentions == {second} and "ledger" not in entities
    assert entities and set(entities.values()) == {1}

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [first, second]) == []
    assert await parked.archived(sm) == sorted([first, second])
    assert await _concepts(sm) == []
    assert await graph_state(USER) == ({}, set(), [])
