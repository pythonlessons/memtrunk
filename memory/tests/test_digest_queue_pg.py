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
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.repositories import consolidation_jobs, consolidation_revive
from memtrunk_memory.shared.models import ConsolidationJob, MemoryBase
from memtrunk_memory.shared.platform import clock
from tests import parked_queue_scenarios as queue_scenarios
from tests import test_unread_turns as placing
from tests.erase_race_support import configure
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
