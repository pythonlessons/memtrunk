"""PostgreSQL proof of the digest queue: the claim order, two workers and the revive columns.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.repositories import (
    capture_inbox,
    consolidation_jobs,
    consolidation_revive,
    erased_turns,
    session_memory,
)
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    MemoryBase,
    MemoryCaptureTurn,
    SessionMemory,
)
from memtrunk_memory.shared.platform import clock
from tests import keep_place_pg_cases as places
from tests import parked_queue_scenarios as queue_scenarios
from tests import test_project_runs_captured as captured
from tests import test_unread_turns as placing
from tests.erase_race_support import configure
from tests.test_memory_retention_batches import _stamp
from tests.test_migration_revisions_pg import (  # noqa: F401 (fixtures)
    _execute,
    _fetch,
    _migrate,
    _version,
    bed,
    template,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)

_PARENT = "0025_facts_hnsw_index"
_REVISION = "0026_consolidation_job_revive"
PAST = "2020-01-01T00:00:00.000Z"


@pytest_asyncio.fixture
async def queue(pg_sessionmaker):
    """The migrated scratch database with empty tables after each test."""
    yield pg_sessionmaker
    async with pg_sessionmaker() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


async def _jobs(sm, count: int, user: str = "u", **fields: Any) -> list[int]:
    values = {
        "status": "dead",
        "attempts": 5,
        "createdAt": PAST,
        "updatedAt": PAST,
    } | fields
    async with sm() as session, session.begin():
        jobs = [
            ConsolidationJob(userId=user, sessionId=f"s-{n:03d}", **values) for n in range(count)
        ]
        session.add_all(jobs)
        await session.flush()
        return [job.id for job in jobs]


async def _counts(sm) -> list[tuple[str, int, int]]:
    statement = (
        select(ConsolidationJob.status, ConsolidationJob.reviveCount, func.count())
        .group_by(ConsolidationJob.status, ConsolidationJob.reviveCount)
        .order_by(ConsolidationJob.status, ConsolidationJob.reviveCount)
    )
    async with sm() as session:
        return [tuple(row) for row in await session.execute(statement)]


def _revive(sm, limit: int = 20):
    return consolidation_revive.revive_dead(sm, now=clock.now_iso(), revive_max=5, limit=limit)


@pytest.mark.parametrize("jobs", [12, 50])
async def test_two_workers_revive_each_job_one_time(queue, monkeypatch, jobs: int) -> None:
    """The first worker stops between its read and its update, with its row locks. The second
    worker then runs. It skips the locked rows and takes others."""
    await _jobs(queue, jobs)
    read = asyncio.Event()
    go = asyncio.Event()
    real = AsyncSession.scalars
    first = {"pending": True}

    async def held(self: AsyncSession, statement: Any, *args: Any, **kwargs: Any) -> Any:
        result = await real(self, statement, *args, **kwargs)
        if first.pop("pending", False):
            read.set()
            await go.wait()
        return result

    monkeypatch.setattr(AsyncSession, "scalars", held)
    one = asyncio.create_task(_revive(queue))
    await asyncio.wait_for(read.wait(), timeout=30)
    two = await asyncio.wait_for(_revive(queue), timeout=30)
    go.set()

    assert (await one, two) == (min(20, jobs), min(20, max(0, jobs - 20)))
    revived = min(40, jobs)
    expected = [("dead", 0, jobs - revived)] if jobs > revived else []
    assert await _counts(queue) == [*expected, ("pending", 1, revived)]


async def test_the_claim_takes_the_longest_waiting_user_first(queue) -> None:
    """A job that went back to the queue has a low id and a late time."""
    (long_session,) = await _jobs(
        queue, 1, "u-long", status="pending", nextAttemptAt="2020-01-03T00:00:00.000Z"
    )
    (other,) = await _jobs(
        queue, 1, "u-other", status="pending", nextAttemptAt="2020-01-02T00:00:00.000Z"
    )

    claimed = await consolidation_jobs.claim_batch(
        queue, limit=1, now=clock.now_iso(), claimed_by="w"
    )

    assert [job["id"] for job in claimed] == [other]
    assert claimed[0]["reviveCount"] == 0
    assert long_session < other


async def test_a_partial_run_returns_the_job_and_a_death_sets_the_next_chance(queue) -> None:
    (job_id,) = await _jobs(queue, 1, status="claimed", attempts=3)

    await consolidation_jobs.complete(queue, job_id, remainder=True)

    async with queue() as session:
        job = await session.get(ConsolidationJob, job_id)
    assert (job.status, job.attempts, job.nextAttemptAt) == ("pending", 0, job.updatedAt)
    (claimed,) = await consolidation_jobs.claim_batch(
        queue, limit=1, now=clock.now_iso(), claimed_by="w"
    )
    assert await consolidation_jobs.fail(
        queue, claimed, "Boom", backoff_base=1, backoff_max=1, dead_threshold=1
    )
    async with queue() as session:
        job = await session.get(ConsolidationJob, job_id)
    assert job.deadAt and job.reviveNotBefore > job.deadAt
    assert not await consolidation_revive.has_revivable(queue, now=clock.now_iso(), revive_max=5)


async def test_many_waiting_jobs_run_one_project_each_when_a_switch_opens(
    queue, monkeypatch
) -> None:
    configure(monkeypatch)

    await queue_scenarios.many_waiting_jobs(queue, monkeypatch)


@pytest.mark.parametrize("seed", range(3))
async def test_the_reads_that_place_turns_follow_the_rule(queue, seed: int) -> None:
    await placing.follows_the_rule(queue, seed)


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


def _columns(url: str) -> list[tuple]:
    return _fetch(
        url,
        "SELECT column_name, is_nullable, coalesce(column_default, '') "
        "FROM information_schema.columns WHERE table_name = 'consolidation_job' "
        "AND column_name IN ('reviveCount', 'deadAt', 'reviveNotBefore') ORDER BY column_name",
    )


def test_the_revision_adds_the_columns_and_the_older_service_still_writes(bed) -> None:
    _migrate(bed, "upgrade", _PARENT)
    old_insert = (
        'INSERT INTO consolidation_job ("userId", "sessionId", status, attempts, "createdAt", '
        "\"updatedAt\") VALUES ('u', $1, 'dead', 5, 'n', 'n')"
    )
    _execute(bed, old_insert, "before")

    _migrate(bed, "upgrade", _REVISION)

    assert _version(bed) == _REVISION
    assert _columns(bed) == [
        ("deadAt", "YES", ""),
        ("reviveCount", "NO", "0"),
        ("reviveNotBefore", "YES", ""),
    ]
    _execute(bed, old_insert, "after")
    assert _fetch(bed, 'SELECT "reviveCount", "deadAt" FROM consolidation_job') == [(0, None)] * 2

    _migrate(bed, "downgrade", _PARENT)

    assert _columns(bed) == []
    assert _fetch(bed, "SELECT count(*) FROM consolidation_job") == [(2,)]
    _migrate(bed, "upgrade", _REVISION)
    assert _version(bed) == _REVISION
