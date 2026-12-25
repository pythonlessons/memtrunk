"""A user purge leaves no add-on row from a source it deleted, and no child of a deleted memory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import insert

from memtrunk_memory.repositories import purge
from memtrunk_memory.shared.models import MemoryBase, MemoryConcept, MemoryInjectionEvent
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.user_purge_support import (
    CHILDREN,
    NOTES,
    OTHER,
    SOURCES,
    TS,
    USER,
    Sessionmaker,
    before_drain,
    check_a_hook_row_goes,
    check_a_stopped_purge_leaves_no_child,
    child_owners,
    event_hook,
    memory_ids,
    notes,
    register,
    seed_children,
    seed_sources,
)


@pytest_asyncio.fixture
async def sm(db_file: Any) -> AsyncIterator[Sessionmaker]:
    async with db_file.begin() as conn:
        await conn.run_sync(NOTES.metadata.create_all)
    yield get_memory_sessionmaker()


@pytest.mark.parametrize("stops", [False, True], ids=["complete", "stops-at-the-next-table"])
@pytest.mark.parametrize("source", SOURCES, ids=lambda m: m.__tablename__)
async def test_a_row_that_a_hook_stored_during_the_purge_goes_with_its_source(
    sm, monkeypatch, source: Any, stops: bool
) -> None:
    await check_a_hook_row_goes(sm, monkeypatch, source, stops=stops)


async def test_the_provider_runs_before_the_delete_of_each_last_batch(sm, monkeypatch) -> None:
    addon = register(monkeypatch)
    await seed_sources(sm)

    await purge.delete_by_user(sm, USER)

    assert addon.calls == [(2, 2, 2), (0, 2, 2), (0, 0, 2)]


async def test_the_provider_runs_one_time_for_each_source_table_with_small_batches(
    sm, monkeypatch
) -> None:
    addon = register(monkeypatch)
    await seed_sources(sm, count=3)

    await purge.delete_by_user(sm, USER, batch=2)

    assert addon.calls == [(1, 3, 3), (0, 1, 3), (0, 0, 1)]


async def test_a_row_that_another_writer_deletes_does_not_end_the_drain_early(
    sm, monkeypatch
) -> None:
    """The retention sweep takes no erase lock, so a delete can remove fewer rows than the
    batch holds."""
    addon = register(monkeypatch)
    await seed_sources(sm, count=5)
    real = purge._delete_rows
    pending = [True]

    async def delete_rows(session, model, user_id, rows):
        if pending:
            pending.pop()
            await real(session, model, user_id, rows[:1])
        return await real(session, model, user_id, rows)

    monkeypatch.setattr(purge, "_delete_rows", delete_rows)

    await purge.delete_by_user(sm, USER, batch=2)

    assert len(addon.calls) == 3
    assert not any((await purge.count_by_user(sm, USER)).values())


async def test_a_purge_of_a_user_with_no_source_still_calls_the_provider(sm, monkeypatch) -> None:
    """The retention sweep can remove a source and leave the row that a hook stored from it."""
    addon = register(monkeypatch)
    async with sm() as session, session.begin():
        await session.execute(insert(NOTES).values(userId=USER))

    await purge.delete_by_user(sm, USER)

    assert addon.calls == [(0, 0, 0)] * 3
    assert await notes(sm) == []


async def test_an_error_of_the_provider_stops_the_purge_before_the_delete(sm, monkeypatch) -> None:
    addon = register(monkeypatch)
    addon.fail_on = 2
    await seed_sources(sm)

    report = await purge.purge_user(sm, USER)

    assert report.failed_table == "session_memory"
    assert report.deleted["memory_capture_turn"] == 2
    assert len(await memory_ids(sm, USER)) == 2


async def test_a_source_that_arrives_after_its_drain_stays_until_the_next_purge(
    sm, monkeypatch
) -> None:
    """The contract states this limit: a purge does not stop a live writer."""
    register(monkeypatch)
    await seed_sources(sm)

    async def late_event() -> None:
        async with sm() as session, session.begin():
            session.add(MemoryInjectionEvent(ts=TS, userId=USER, outcome="injected"))
        await event_hook(sm)

    after = purge._PURGE_MODELS[purge._PURGE_MODELS.index(MemoryInjectionEvent) + 1]
    before_drain(monkeypatch, after, late_event)

    report = await purge.purge_user(sm, USER)

    assert report.remaining is not None
    assert report.remaining["memory_injection_event"] == 1
    assert await notes(sm) == [USER]

    again = await purge.purge_user(sm, USER)

    assert again.remaining is not None and not any(again.remaining.values())
    assert await notes(sm) == []


async def test_a_batch_is_never_larger_than_the_limit_of_one_statement(sm, monkeypatch) -> None:
    """asyncpg refuses a statement with more than 32767 bind parameters."""
    monkeypatch.setattr(purge, "_BATCH", 2)
    await seed_sources(sm, count=5)
    real = purge._delete_rows
    sizes: list[int] = []

    async def delete_rows(session, model, user_id, rows):
        sizes.append(len(rows))
        return await real(session, model, user_id, rows)

    monkeypatch.setattr(purge, "_delete_rows", delete_rows)

    await purge.delete_by_user(sm, USER, batch=100)

    assert max(sizes) == 2


async def test_a_purge_that_stops_after_any_batch_leaves_no_child_row(sm, monkeypatch) -> None:
    async def clear() -> None:
        async with sm() as session, session.begin():
            for table in MemoryBase.metadata.sorted_tables:
                await session.execute(table.delete())

    await check_a_stopped_purge_leaves_no_child(sm, monkeypatch, clear)


async def test_the_counts_name_the_table_of_each_row_and_the_other_owner_keeps_its_rows(
    sm,
) -> None:
    ids = await seed_children(sm)
    async with sm() as session, session.begin():
        session.add(MemoryConcept(memoryId=9999, userId=USER, concept="orphan"))

    report = await purge.purge_user(sm, USER)

    assert report.failed_table is None
    assert [report.deleted[m.__tablename__] for m in CHILDREN] == [3, 4, 3]
    assert report.deleted["session_memory"] == 3
    assert report.deleted["memory_label_stat"] == 1
    assert await child_owners(sm, USER) == [[], [], []]
    other = await memory_ids(sm, OTHER)
    assert len(other) == 1
    assert await child_owners(sm, OTHER) == [
        sorted(other),
        sorted([*other, ids[0]]),
        sorted(other),
    ]
