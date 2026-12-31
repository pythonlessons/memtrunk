"""PostgreSQL proof of the digest queue: the claim order, two workers, the revive columns, the queue
statements of a failing project and the pages of the digest read.

``test_consolidation_statement_timeout_pg.py`` imports and runs these cases. That file imports the
database fixtures. It skips the cases unless MEMTRUNK_TEST_PG_DIRECT_URL is set.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.repositories import (
    consolidation_jobs,
    consolidation_revive,
    parked_turns,
    session_memory,
)
from memtrunk_memory.shared.models import ConsolidationJob, MemoryBase, SessionMemory
from memtrunk_memory.shared.platform import clock
from tests import parked_queue_scenarios as queue_scenarios
from tests import test_unread_turns as placing
from tests.erase_race_support import configure
from tests.test_migration_revisions_pg import _execute, _fetch, _migrate, _version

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

    claim = {"id": job_id, "claimedAt": None, "claimedBy": None}
    await consolidation_jobs.complete(queue, claim, remainder=True)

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


async def _job(sm, job_id: int) -> ConsolidationJob:
    async with sm() as session:
        return await session.get(ConsolidationJob, job_id)


def _kept(job: ConsolidationJob) -> tuple[Any, ...]:
    return job.status, job.attempts, job.project, job.reviveCount, job.deadAt, job.lastError


async def test_a_success_of_another_project_keeps_the_failures(queue) -> None:
    (job_id,) = await _jobs(
        queue,
        1,
        status="claimed",
        attempts=2,
        project="/p/a",
        reviveCount=1,
        deadAt=PAST,
        lastError="Boom",
    )

    job = {"id": job_id, "claimedAt": None, "claimedBy": None}
    await consolidation_jobs.complete(queue, job, project="/p/b", remainder=True, failed_next=True)

    assert _kept(await _job(queue, job_id)) == ("pending", 2, "/p/a", 1, PAST, "Boom")
    (claimed,) = await consolidation_jobs.claim_batch(
        queue, limit=5, now=clock.now_iso(), claimed_by="w"
    )
    assert (claimed["deferrals"], claimed["lastDeferReason"]) == (1, None)
    await consolidation_jobs.complete(queue, claimed, project="/p/a", remainder=True)
    assert _kept(await _job(queue, job_id)) == ("pending", 0, "/p/a", 0, None, "Boom")


@pytest.mark.parametrize(("attempts", "named", "stored"), [
    (0, "/p/c", "/p/c"),
    (0, None, None),
    (2, "/p/c", "/p/a"),
    (2, None, "/p/a"),
])  # fmt: skip
async def test_a_gate_release_keeps_the_failing_project(
    queue, attempts: int, named: str | None, stored: str | None
) -> None:
    (job_id,) = await _jobs(queue, 1, status="claimed", attempts=attempts, project="/p/a")

    claim = {"id": job_id, "claimedAt": None, "claimedBy": None}
    await consolidation_jobs.release(queue, claim, reason="gate_off", project=named)

    job = await _job(queue, job_id)
    assert (job.status, job.lastDeferReason, job.project) == ("pending", "gate_off", stored)


@pytest.mark.parametrize(("attempts", "stored"), [(0, "/p/c"), (2, "/p/a")])
async def test_a_parked_job_with_failures_keeps_its_project(
    queue, attempts: int, stored: str
) -> None:
    (job_id,) = await _jobs(
        queue, 1, status="pending", lastDeferReason="gate_off", attempts=attempts, project="/p/a"
    )

    async with queue() as session:
        await parked_turns.store_project(session, [job_id], project="/p/c")
        await session.commit()

    assert (await _job(queue, job_id)).project == stored


def _row(user: str, day: int, **fields: Any) -> SessionMemory:
    """An open digest of *user*, or another row when *fields* say so."""
    stamp = f"2020-01-0{day}T00:00:00.000Z"
    values = {"tier": "episodic", "role": "summary", "content": "digest"} | fields
    return SessionMemory(userId=user, ts=stamp, enrichedAt=stamp, **values)


async def _page_ids(sm, without_users: tuple[str, ...]) -> list[int]:
    """Read pages of two rows until a page is empty, and return the ids in read order."""
    seen: list[int] = []
    after = None
    for _ in range(10):
        page = await session_memory.get_unconsumed_digests(
            sm, limit=2, without_users=without_users, after=after
        )
        if not page:
            return seen
        seen += [row["id"] for row in page]
        after = (page[-1]["ts"], page[-1]["id"])
    raise AssertionError(f"the pages do not end: {seen}")


@pytest.mark.parametrize("without_users", [(), ("u-b",)], ids=["all", "without"])
async def test_the_digest_pages_follow_the_cursor_through_equal_times(
    queue, without_users: tuple[str, ...]
) -> None:
    """Several rows share one time, and a page of two ends inside that tie. The ids do not follow
    the time order."""
    digests = [
        _row(user, day)
        for user, day in [
            ("u-a", 3),
            ("u-b", 2),
            ("u-a", 2),
            ("u-b", 2),
            ("u-a", 1),
            ("u-b", 3),
            ("u-a", 2),
        ]
    ]
    others = [
        _row("u-a", 2, consolidatedAt=PAST),
        _row("u-a", 2, tier="working"),
        _row("u-a", 2, role="user"),
    ]
    async with queue() as session, session.begin():
        session.add_all([*others, *digests])

    ordered = sorted(digests, key=lambda row: (row.ts, row.id))
    expected = [row.id for row in ordered if row.userId not in without_users]

    assert await _page_ids(queue, without_users) == expected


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
