"""The reads that place turns and the lock order of the retention sweeps and enrichment, on
PostgreSQL.

``test_advisory_lock_pg.py`` imports and runs it, with its database fixtures. Each sweep works on
the rows of all users, so ``queue`` empties the tables before and after each case.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text
from sqlalchemy.exc import DBAPIError

from memtrunk_memory.repositories import (
    capture_inbox,
    erase_guard,
    erased_turns,
    session_memory,
    session_memory_archive,
    stored_places,
)
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryCaptureTurn,
    SessionMemory,
    SessionMemoryArchive,
)
from tests import keep_place_pg_cases as places
from tests import test_project_runs_captured as captured
from tests.test_memory_retention_batches import _stamp


async def _empty(sm) -> None:
    async with sm() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


@pytest_asyncio.fixture
async def queue(pg_sessionmaker):
    """The migrated scratch database with empty tables before and after each test."""
    await _empty(pg_sessionmaker)
    yield pg_sessionmaker
    await _empty(pg_sessionmaker)


async def test_the_reads_place_turns_by_captured_rows(queue) -> None:
    await captured.places_by_captured_rows(queue)


@pytest.mark.parametrize("lower_is", ["waiting", "doomed"])
async def test_a_capture_sweep_locks_doomed_and_waiting_turns_in_id_order_on_postgresql(
    queue, lower_is: str
) -> None:
    """A captured turn of a project that the sweep deletes, and a waiting one with no project. An
    enrichment holds the lower id, so the sweep waits for it and holds no higher id. A turn of
    another session stays locked by a third writer, and the sweep does not wait for it."""
    doomed, waiting = places._captured("a"), places._captured("a")
    doomed.ts, doomed.project = _stamp(10), "/work/project-a"
    lower, higher = (waiting, doomed) if lower_is == "waiting" else (doomed, waiting)
    other = places._captured("a")
    other.sessionId = "s-other"
    async with queue() as session, session.begin():
        for turn in (lower, higher, other):
            session.add(turn)
            await session.flush()

    async def sweep() -> int:
        async with queue() as session, session.begin():
            return await capture_inbox.delete_old(session, _stamp(5), limit=10)

    async with queue() as bystander, bystander.begin():
        await places._lock_one(bystander, other.id, read=False, nowait=False)
        async with queue() as enrich, enrich.begin():
            await places._lock_one(enrich, lower.id, read=True, nowait=False)
            swept = asyncio.create_task(sweep())
            waited = await places._waits_for_a_lock(queue, swept)
            await places._lock_one(enrich, higher.id, read=True, nowait=True)

        assert await asyncio.wait_for(swept, timeout=30) == 1
    assert waited
    async with queue() as session:
        statement = select(MemoryCaptureTurn.id, MemoryCaptureTurn.placedProject).order_by(
            MemoryCaptureTurn.id
        )
        assert list(await session.execute(statement)) == sorted(
            [(waiting.id, "/work/project-a"), (other.id, None)]
        )


async def _sweeps_together(sm, monkeypatch, pause_after: str) -> tuple[int, int]:
    """Run the capture sweep up to the first return of ``erased_turns.<pause_after>``, for
    ``_write`` after its first group of rows. Then start the memory sweep. Return the rows that
    each one deleted. The memory sweep must wait for a lock."""
    real = getattr(erased_turns, pause_after)
    paused, resume = asyncio.Event(), asyncio.Event()

    async def pause(*args: Any) -> None:
        await real(*args)
        if not paused.is_set():
            paused.set()
            await resume.wait()

    async def pause_in_groups(session: Any, user_id: str, writes: dict) -> None:
        for key, row_ids in writes.items():
            await pause(session, user_id, {key: row_ids})

    hook = pause_in_groups if pause_after == "_write" else pause
    monkeypatch.setattr(erased_turns, pause_after, hook)

    async def sweep(delete: Any) -> int:
        async with sm() as session, session.begin():
            # A hash or merge join can delete the rows in another order than the table holds them.
            for join in ("hashjoin", "mergejoin"):
                await session.execute(text(f"SET LOCAL enable_{join} = off"))
            return await delete(session, _stamp(5), limit=10)

    captured = asyncio.create_task(sweep(capture_inbox.delete_old))
    await asyncio.wait_for(paused.wait(), timeout=30)
    memory = asyncio.create_task(sweep(session_memory.delete_old))
    waited = await places._waits_for_a_lock(sm, memory)
    resume.set()

    deleted = await asyncio.wait_for(captured, timeout=30)
    others = await asyncio.wait_for(memory, timeout=30)
    assert waited
    return deleted, others


def _waiting_row(session_id: str, project: str | None, days_ago: int) -> SessionMemory:
    return SessionMemory(
        userId="a",
        sessionId=session_id,
        project=project,
        ts=_stamp(days_ago),
        role="user",
        tier="working",
        content="text",
        enrichedAt="n",
    )


async def test_the_two_sweeps_store_their_places_in_turn(queue, monkeypatch) -> None:
    """The capture sweep holds captured turns and then writes a memory row. The memory sweep holds
    that row and then locks captured turns. Without one lock before both, they deadlock."""
    async with queue() as session, session.begin():
        anchor = _waiting_row("s", "/work/project-a", 12)
        loose = _waiting_row("s", None, 10)
        doomed, waiting = places._captured("a"), places._captured("a")
        doomed.ts, doomed.project = _stamp(11), "/work/project-b"
        for row in (anchor, loose, doomed, waiting):
            session.add(row)
            await session.flush()

    assert await _sweeps_together(queue, monkeypatch, "_lock_captures") == (1, 2)

    async with queue() as session:
        statement = select(MemoryCaptureTurn.id, MemoryCaptureTurn.placedProject)
        assert list(await session.execute(statement)) == [(waiting.id, "/work/project-b")]


async def test_a_batch_with_no_place_to_store_waits_for_the_other_sweep(queue, monkeypatch) -> None:
    """Two sessions have a turn with no project behind a captured turn of a project. The capture
    sweep writes the row with the higher id and then the other one. The memory sweep deletes both
    rows and stores no place. Without the lock it takes the lower id first, and they deadlock."""
    monkeypatch.setattr(erased_turns, "SESSIONS_PER_PASS", 1)
    async with queue() as session, session.begin():
        lower, higher = _waiting_row("s-2", None, 12), _waiting_row("s-1", None, 10)
        anchors = [places._captured("a"), places._captured("a")]
        for anchor, number in zip(anchors, (1, 2), strict=True):
            anchor.sessionId, anchor.project = f"s-{number}", f"/work/project-{number}"
            anchor.ts = _stamp(13)
        for row in (lower, higher, *anchors):
            session.add(row)
            await session.flush()

    assert await _sweeps_together(queue, monkeypatch, "_write") == (2, 2)


def _archived(row_id: int, session_id: str, project: str | None) -> SessionMemoryArchive:
    return SessionMemoryArchive(
        id=row_id,
        memoryId=row_id,
        userId="a",
        sessionId=session_id,
        project=project,
        ts=_stamp(11),
        role="user",
        tier="working",
        archivedAt=_stamp(10),
    )


async def _sweep_archive(sm) -> int:
    async with sm() as session, session.begin():
        delete = session_memory_archive.delete_older_than
        return await delete(session, cutoff_iso=_stamp(5), limit=10)


async def test_the_archive_sweep_stores_its_places_after_the_memory_sweep(
    queue, monkeypatch
) -> None:
    """The memory sweep writes a place on two archived turns, first on the one with the higher id.
    The archive sweep deletes both. Without the lock of the places it takes the lower id first,
    and they deadlock."""
    monkeypatch.setattr(erased_turns, "SESSIONS_PER_PASS", 1)
    async with queue() as session, session.begin():
        for row_id, session_id in ((8_000_001, "s-2"), (8_000_002, "s-1")):
            session.add(_archived(row_id, session_id, None))
            await session.flush()
            session.add(_waiting_row(session_id, f"/work/{session_id}", 12))
            await session.flush()
    real = erased_turns._write
    paused, resume = asyncio.Event(), asyncio.Event()

    async def pause_in_groups(session: Any, user_id: str, writes: dict) -> None:
        for key, row_ids in writes.items():
            await real(session, user_id, {key: row_ids})
            if not paused.is_set():
                paused.set()
                await resume.wait()

    monkeypatch.setattr(erased_turns, "_write", pause_in_groups)

    async def sweep_memory() -> int:
        async with queue() as session, session.begin():
            return await session_memory.delete_old(session, _stamp(5), limit=10)

    memory = asyncio.create_task(sweep_memory())
    await asyncio.wait_for(paused.wait(), timeout=30)
    archive = asyncio.create_task(_sweep_archive(queue))
    waited = await places._waits_for_a_lock(queue, archive)
    resume.set()

    assert await asyncio.wait_for(memory, timeout=30) == 2
    assert await asyncio.wait_for(archive, timeout=30) == 2
    assert waited


async def test_the_archive_sweep_locks_no_memory_row(queue) -> None:
    """The ids of the two tables overlap. Another writer holds the memory row with the id of the
    archived turn, and the sweep stores a place."""
    async with queue() as session, session.begin():
        unrelated, loose = _waiting_row("s-other", None, 1), _waiting_row("s", None, 1)
        unrelated.id = 8_000_001
        for row in (unrelated, loose, _archived(8_000_001, "s", "/work/project-a")):
            session.add(row)
    async with queue() as writer, writer.begin():
        held = select(SessionMemory.id).where(SessionMemory.id == 8_000_001).with_for_update()
        await writer.execute(held)
        archive = asyncio.create_task(_sweep_archive(queue))
        waited = await places._waits_for_a_lock(queue, archive)

    assert await asyncio.wait_for(archive, timeout=30) == 1
    assert not waited
    async with queue() as session:
        statement = select(SessionMemory.placedProject).where(SessionMemory.id == loose.id)
        assert await session.scalar(statement) == "/work/project-a"


async def test_the_enrichment_holds_the_free_turns_in_id_order_on_postgresql(
    queue, monkeypatch
) -> None:
    """The first user by name has the higher id, and a sweep holds the lower one. A third user has
    an erase that deletes its turn. The enrichment waits for the sweep, not for the erase. Each
    lock statement takes one turn, and the enrichment then holds both turns until it ends."""
    monkeypatch.setattr(stored_places, "_IDS_PER_STATEMENT", 1)
    lower, higher, erased = places._captured("b"), places._captured("a"), places._captured("c")
    async with queue() as session, session.begin():
        for turn in (lower, higher, erased):
            session.add(turn)
            await session.flush()
    held, end = asyncio.Event(), asyncio.Event()

    async def read() -> set[int]:
        turns = [(turn.userId, turn.id) for turn in (higher, lower, erased)]
        async with queue() as session, session.begin():
            found = await erase_guard.surviving_turns(session, turns, hold=True)
            held.set()
            await end.wait()
        return found

    try:
        async with queue() as erase, erase.begin():
            await erase_guard.lock_for_erase(erase, "c")
            await erase.execute(delete(MemoryCaptureTurn).where(MemoryCaptureTurn.id == erased.id))
            async with queue() as sweep, sweep.begin():
                await places._lock_one(sweep, lower.id, read=False, nowait=False)
                reading = asyncio.create_task(read())
                waited = await places._waits_for_a_lock(queue, reading)
                await places._lock_one(sweep, higher.id, read=False, nowait=True)

            await asyncio.wait_for(held.wait(), timeout=30)
            for turn in (lower, higher):
                with pytest.raises(DBAPIError) as refused:
                    async with queue() as other, other.begin():
                        await places._lock_one(other, turn.id, read=False, nowait=True)
                assert refused.value.orig.sqlstate == "55P03"  # lock_not_available
    finally:
        end.set()

    assert await asyncio.wait_for(reading, timeout=30) == {lower.id, higher.id}
    assert waited
