"""The heartbeat, the reaper, the release and the completion act only for their own claim.

The scenarios at the end need the row locks of PostgreSQL. ``test_advisory_lock_pg`` runs them.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.item_progress import _INSTANCE_TAG, _ItemProgress
from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    ConsolidationJobProgress,
    DigestSpendDaily,
    MemoryConcept,
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelation,
    SessionMemory,
)
from memtrunk_memory.shared.platform.clock import iso_after_seconds
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import (
    Model,
    Sessionmaker,
    configure,
    count,
    install,
    seed,
    waits_for_a_lock,
)

sm = coverage.sm

# The claim times differ, also between two claims of one test.
FIRST = "2020-01-01T00:00:00.001Z"
SECOND = "2020-01-01T00:00:00.002Z"
BEAT = "2020-01-01T00:00:01.000Z"
CUTOFF = "2021-01-01T00:00:00.000Z"
NOW = "2022-01-01T00:00:00.000Z"
LATER = "2022-01-01T00:00:01.000Z"


async def _jobs(sm: Sessionmaker, count: int = 1) -> list[int]:
    """*count* pending jobs, in tables that hold no other job."""
    values = {"status": "pending", "createdAt": FIRST, "updatedAt": FIRST}
    async with sm() as session, session.begin():
        await session.execute(delete(ConsolidationJobProgress))
        await session.execute(delete(ConsolidationJob))
        jobs = [ConsolidationJob(userId=f"u{n}", sessionId="s", **values) for n in range(count)]
        session.add_all(jobs)
        await session.flush()
        return [job.id for job in jobs]


async def _claim(sm: Sessionmaker, now: str = FIRST, worker: str = "w1") -> dict[str, Any]:
    (job,) = await consolidation_jobs.claim_batch(sm, limit=1, now=now, claimed_by=worker)
    return job


async def _set(sm: Sessionmaker, job_id: int, **values: Any) -> None:
    async with sm() as session, session.begin():
        await session.execute(
            update(ConsolidationJob).where(ConsolidationJob.id == job_id).values(**values)
        )


async def _release(sm: Sessionmaker, job_id: int) -> None:
    await _set(sm, job_id, status="pending", claimedAt=None, claimedBy=None)


async def _beat(sm: Sessionmaker, job: dict[str, Any], now: str = BEAT, units: int = 0) -> None:
    await consolidation_jobs.upsert_progress(sm, job, phase="digest", units=units, now=now)


async def _beats(sm: Sessionmaker) -> dict[int, tuple[Any, ...]]:
    async with sm() as session:
        rows = await session.scalars(select(ConsolidationJobProgress))
        return {r.jobId: (r.claimedBy, r.heartbeatAt, r.phase, r.units, r.updatedAt) for r in rows}


async def _claim_of(sm: Sessionmaker, job_id: int) -> tuple[str, str | None, str | None]:
    async with sm() as session:
        job = await session.get_one(ConsolidationJob, job_id)
        return job.status, job.claimedBy, job.claimedAt


async def _reclaim(sm: Sessionmaker) -> int:
    return await consolidation_jobs.reclaim_stale_claimed(
        sm, NOW, claim_cutoff_iso=CUTOFF, heartbeat_cutoff_iso=CUTOFF
    )


async def test_a_live_claim_writes_its_heartbeat(sm) -> None:
    job_id, _ = await _jobs(sm, 2)
    # One batch gives both jobs the same ``claimedBy`` and ``claimedAt``.
    job, other = await consolidation_jobs.claim_batch(sm, limit=2, now=FIRST, claimed_by="w1")
    assert (job["id"], job["claimedAt"]) == (job_id, other["claimedAt"])

    await _beat(sm, job)
    assert await _beats(sm) == {job_id: ("w1", BEAT, "digest", 0, BEAT)}

    await _beat(sm, job, LATER, units=3)
    assert await _beats(sm) == {job_id: ("w1", LATER, "digest", 3, LATER)}


@pytest.mark.parametrize(
    ("worker", "claimed_at"),
    [("w1", SECOND), ("w2", FIRST), ("w2", SECOND)],
    ids=["same-worker", "same-time", "other-worker"],
)
async def test_a_late_heartbeat_leaves_the_new_claim_unchanged(
    sm, worker: str, claimed_at: str
) -> None:
    (job_id,) = await _jobs(sm)
    old = await _claim(sm)
    await _release(sm, job_id)
    new = await _claim(sm, claimed_at, worker)
    await _beat(sm, new)

    await _beat(sm, old, LATER, units=9)

    assert await _beats(sm) == {job_id: (worker, BEAT, "digest", 0, BEAT)}


@pytest.mark.parametrize("status", ["done", "pending", "failed", "dead"])
async def test_a_job_that_left_the_claim_takes_no_heartbeat(sm, status: str) -> None:
    (job_id,) = await _jobs(sm)
    job = await _claim(sm)
    # The claim columns stay, as after ``complete``.
    await _set(sm, job_id, status=status)

    await _beat(sm, job)

    assert await _beats(sm) == {}


async def test_the_item_progress_writes_for_its_claim_only(sm) -> None:
    (job_id,) = await _jobs(sm)
    job = await _claim(sm)
    async with asyncio.timeout(None) as deadline:
        progress = _ItemProgress(sm, job=job, stall_sec=60, deadline=deadline)
        await progress.start("start")
    written = await _beats(sm)
    assert written[job_id][0] == "w1" and written[job_id][2:4] == ("start", 0)

    await _release(sm, job_id)
    await _claim(sm, SECOND)
    async with asyncio.timeout(None) as deadline:
        await _ItemProgress(sm, job=job, stall_sec=60, deadline=deadline).start("late")

    assert await _beats(sm) == written


@pytest.mark.parametrize("beat", [True, False], ids=["stale-heartbeat", "no-heartbeat"])
async def test_the_reaper_frees_a_stale_claim(sm, beat: bool) -> None:
    (job_id,) = await _jobs(sm)
    job = await _claim(sm)
    if beat:
        await _beat(sm, job)

    assert await _reclaim(sm) == 1

    assert await _claim_of(sm, job_id) == ("pending", None, None)
    assert await _beats(sm) == {}


def _after_the_read(monkeypatch: pytest.MonkeyPatch, change: Any) -> None:
    """Run *change* between the read of the reaper or the release and its update."""
    real = AsyncSession.scalars
    pending = [change]

    async def patched(self: AsyncSession, statement: Any, *args: Any, **kwargs: Any) -> Any:
        result = await real(self, statement, *args, **kwargs)
        if pending:
            await pending.pop()()
        return result

    monkeypatch.setattr(AsyncSession, "scalars", patched)


# SQLite has no row locks, so here only the staleness term of the update keeps the new claim.
@pytest.mark.parametrize("beat", [True, False], ids=["with-heartbeat", "no-heartbeat"])
async def test_the_reaper_keeps_a_claim_made_after_its_read(sm, monkeypatch, beat: bool) -> None:
    (job_id,) = await _jobs(sm)
    old = await _claim(sm)
    await _beat(sm, old)

    async def claim_again() -> None:
        await _release(sm, job_id)
        new = await _claim(sm, NOW, "w2")
        if beat:
            await _beat(sm, new, NOW)

    _after_the_read(monkeypatch, claim_again)

    assert await _reclaim(sm) == 0

    assert await _claim_of(sm, job_id) == ("claimed", "w2", NOW)
    # With no heartbeat of its own, the new claim leaves the old row in place.
    holder, stamp = ("w2", NOW) if beat else ("w1", BEAT)
    assert await _beats(sm) == {job_id: (holder, stamp, "digest", 0, stamp)}


async def test_the_reaper_keeps_a_claim_that_beats_after_its_read(sm, monkeypatch) -> None:
    (job_id,) = await _jobs(sm)
    job = await _claim(sm)
    await _beat(sm, job)
    _after_the_read(monkeypatch, lambda: _beat(sm, job, NOW))

    assert await _reclaim(sm) == 0

    assert await _claim_of(sm, job_id) == ("claimed", "w1", FIRST)
    assert await _beats(sm) == {job_id: ("w1", NOW, "digest", 0, NOW)}


async def heartbeat_does_not_wait_for_an_open_completion(
    sm: Sessionmaker, _: pytest.MonkeyPatch
) -> None:
    """``complete`` holds the job row until the digest commits, and the digest still reports."""
    await _jobs(sm)
    job = await _claim(sm)
    job_id = job["id"]
    await _beat(sm, job)

    async with sm() as session, session.begin():
        await consolidation_jobs.complete(sm, job, session=session)
        await asyncio.wait_for(_beat(sm, job, LATER), timeout=10)

    assert await _beats(sm) == {job_id: ("w1", BEAT, "digest", 0, BEAT)}


async def heartbeat_does_not_deadlock_with_an_erase(
    sm: Sessionmaker, _: pytest.MonkeyPatch
) -> None:
    """An erase deletes the progress row and then the job row, in one transaction."""
    (job_id,) = await _jobs(sm)
    job = await _claim(sm)
    await _beat(sm, job)
    progress = ConsolidationJobProgress

    async with sm() as session, session.begin():
        await session.execute(delete(progress).where(progress.jobId == job_id))
        beat = asyncio.create_task(_beat(sm, job, LATER))
        assert await waits_for_a_lock(sm, beat)
        await session.execute(delete(ConsolidationJob).where(ConsolidationJob.id == job_id))
    await asyncio.wait_for(beat, timeout=10)

    assert await _beats(sm) == {}


async def heartbeat_and_reaper_follow_the_claim(sm: Sessionmaker, _: pytest.MonkeyPatch) -> None:
    (job_id,) = await _jobs(sm)
    old = await _claim(sm)
    await _beat(sm, old)
    assert await _reclaim(sm) == 1
    new = await _claim(sm, NOW, "w2")
    await _beat(sm, new, NOW)

    await _beat(sm, old, LATER)

    assert await _reclaim(sm) == 0
    assert await _claim_of(sm, job_id) == ("claimed", "w2", NOW)
    assert await _beats(sm) == {job_id: ("w2", NOW, "digest", 0, NOW)}


async def a_new_claim_waits_for_the_reaper(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reaper holds the job from its read, so the claim changes only after its commit."""
    (job_id,) = await _jobs(sm)
    await _beat(sm, await _claim(sm))
    changes: list[asyncio.Task[None]] = []

    async def claim_again() -> None:
        await _release(sm, job_id)
        await _beat(sm, await _claim(sm, NOW, "w2"), NOW)

    async def start_the_change() -> None:
        changes.append(asyncio.create_task(claim_again()))
        assert await waits_for_a_lock(sm, changes[0])

    _after_the_read(monkeypatch, start_the_change)

    assert await _reclaim(sm) == 1
    await asyncio.wait_for(changes[0], timeout=10)

    assert await _claim_of(sm, job_id) == ("claimed", "w2", NOW)
    assert await _beats(sm) == {job_id: ("w2", NOW, "digest", 0, NOW)}


async def reaper_leaves_a_job_whose_heartbeat_is_in_flight(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    (job_id,) = await _jobs(sm)
    job = await _claim(sm)
    await _beat(sm, job)
    reapers: list[asyncio.Task[int]] = []
    real = AsyncSession.commit

    async def reap_then_commit(self: AsyncSession) -> None:
        monkeypatch.setattr(AsyncSession, "commit", real)
        reapers.append(asyncio.create_task(_reclaim(sm)))
        # A reaper that waits for the job row goes on only after this commit.
        await waits_for_a_lock(sm, reapers[0])
        await real(self)

    monkeypatch.setattr(AsyncSession, "commit", reap_then_commit)
    await _beat(sm, job, NOW)

    assert await asyncio.wait_for(reapers[0], timeout=10) == 0
    assert await _claim_of(sm, job_id) == ("claimed", "w1", FIRST)
    assert await _beats(sm) == {job_id: ("w1", NOW, "digest", 0, NOW)}


async def reaper_never_waits_for_an_erase(sm: Sessionmaker, _: pytest.MonkeyPatch) -> None:
    """The erase holds the progress row and then wants the job row, which the reaper locks."""
    (job_id,) = await _jobs(sm)
    await _beat(sm, await _claim(sm))
    progress = ConsolidationJobProgress

    async with sm() as session, session.begin():
        await session.execute(delete(progress).where(progress.jobId == job_id))
        assert await asyncio.wait_for(_reclaim(sm), timeout=10) == 1
        await session.execute(delete(ConsolidationJob).where(ConsolidationJob.id == job_id))

    assert await _beats(sm) == {}


async def reaper_skips_a_job_that_a_writer_holds(sm: Sessionmaker, _: pytest.MonkeyPatch) -> None:
    """``complete`` holds the job row until the digest commits, so the reaper does not wait."""
    (job_id,) = await _jobs(sm)
    job = await _claim(sm)
    await _beat(sm, job)

    async with sm() as session, session.begin():
        await consolidation_jobs.complete(sm, job, session=session)
        assert await asyncio.wait_for(_reclaim(sm), timeout=10) == 0

    assert (await _claim_of(sm, job_id))[0] == "done"


async def release_keeps_the_row_of_a_new_claim(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, *, beat: bool = True, ends: bool = False
) -> None:
    """Another worker claims the job between the read and the delete of the release."""
    (job_id,) = await _jobs(sm)
    await _beat(sm, await _claim(sm))

    async def claim_again() -> None:
        await _release(sm, job_id)
        new = await _claim(sm, NOW, "w2")
        if beat:
            await _beat(sm, new, NOW)
        if ends:
            await _release(sm, job_id)

    _after_the_read(monkeypatch, claim_again)

    assert await consolidation_jobs.release_claimed_by(sm, "w1", now_iso=LATER) == 0

    claim = ("pending", None, None) if ends else ("claimed", "w2", NOW)
    assert await _claim_of(sm, job_id) == claim
    # With no heartbeat of its own, the new claim leaves the old row in place.
    holder, stamp = ("w2", NOW) if beat else ("w1", BEAT)
    assert await _beats(sm) == {job_id: (holder, stamp, "digest", 0, stamp)}


# Only the claim status keeps the row in ``no-heartbeat``. Only ``claimedBy`` keeps it in
# ``claim-ended``.
@pytest.mark.parametrize(
    ("beat", "ends"),
    [(True, False), (False, False), (True, True)],
    ids=["with-heartbeat", "no-heartbeat", "claim-ended"],
)
async def test_the_release_keeps_the_row_of_a_new_claim(
    sm, monkeypatch, beat: bool, ends: bool
) -> None:
    await release_keeps_the_row_of_a_new_claim(sm, monkeypatch, beat=beat, ends=ends)


async def test_the_release_frees_its_jobs_and_their_rows(sm) -> None:
    await _jobs(sm, 3)
    mine = await consolidation_jobs.claim_batch(sm, limit=2, now=FIRST, claimed_by="w1")
    other = await _claim(sm, FIRST, "w2")
    for job in (*mine, other):
        await _beat(sm, job)

    assert await consolidation_jobs.release_claimed_by(sm, "w1", now_iso=NOW) == 2

    assert [await _claim_of(sm, job["id"]) for job in mine] == [("pending", None, None)] * 2
    assert await _beats(sm) == {other["id"]: ("w2", BEAT, "digest", 0, BEAT)}


_GRAPH = (MemoryEntity, MemoryEntityMention, MemoryRelation)


async def _row(sm: Sessionmaker, job_id: int) -> dict[str, Any]:
    table = ConsolidationJob.__table__
    async with sm() as session:
        rows = await session.execute(select(table).where(table.c.id == job_id))
        return dict(rows.mappings().one())


async def a_worker_that_lost_its_claim_stores_nothing(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second worker takes the job during the digest call, so before the first one stores."""
    configure(monkeypatch)
    written = (*reversed(_GRAPH), MemoryConcept, SessionMemory, DigestSpendDaily)
    async with sm() as session, session.begin():
        for table in (ConsolidationJobProgress, ConsolidationJob, *written):
            await session.execute(delete(table))
    await seed(sm, "digest")
    claims: list[dict[str, Any]] = []

    async def take_the_claim() -> None:
        async with sm() as session:
            job_id = (await session.scalars(select(ConsolidationJob.id))).one()
        first, later = await _row(sm, job_id), iso_after_seconds(60)
        cutoffs = {"claim_cutoff_iso": later, "heartbeat_cutoff_iso": later}
        assert await consolidation_jobs.reclaim_stale_claimed(sm, later, **cutoffs) == 1
        # Two ticks of one process share the tag, so only ``claimedAt`` differs.
        await _claim(sm, later, _INSTANCE_TAG)
        claims.extend((first, await _row(sm, job_id)))

    model = Model(take_the_claim)
    install(monkeypatch, model, "digest")
    info: list[str] = []
    warned: list[str] = []
    monkeypatch.setattr(consolidation.logger, "info", lambda line, *_, **__: info.append(line))
    monkeypatch.setattr(consolidation.logger, "warn", lambda line, *_, **__: warned.append(line))

    assert await consolidation.consolidate_working_to_episodic(sm) == 0
    first, second = claims
    await consolidation_jobs.complete(sm, first)  # With no session, it changes nothing too.

    assert model.calls == ["digest"]
    assert await _row(sm, second["id"]) == second
    # No digest, fact or entity is stored, and the turns stay working and unstamped.
    unread = (SessionMemory.tier == "working", SessionMemory.consolidatedAt.is_(None))
    assert (await count(sm, SessionMemory), await count(sm, SessionMemory, *unread)) == (2, 2)
    assert [await count(sm, table) for table in _GRAPH] == [0, 0, 0]
    # The paid call stays charged, and the lost claim is no failure of the session.
    assert await count(sm, DigestSpendDaily) == 1
    assert sum("claim is lost" in line for line in info) == 1
    assert not any("digest failed" in line for line in warned)

    # Positive control: the next run of the job stores what the lost claim did not.
    model.hook = None
    await consolidation_jobs.release(sm, second, reason="cancelled")
    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    assert await count(sm, SessionMemory, *unread) == 0
    assert all([await count(sm, table) for table in _GRAPH])


async def test_a_worker_that_lost_its_claim_stores_nothing(sm, monkeypatch) -> None:
    await a_worker_that_lost_its_claim_stores_nothing(sm, monkeypatch)


PG_SCENARIOS = (
    a_worker_that_lost_its_claim_stores_nothing,
    heartbeat_does_not_wait_for_an_open_completion,
    heartbeat_does_not_deadlock_with_an_erase,
    heartbeat_and_reaper_follow_the_claim,
    a_new_claim_waits_for_the_reaper,
    reaper_leaves_a_job_whose_heartbeat_is_in_flight,
    reaper_never_waits_for_an_erase,
    reaper_skips_a_job_that_a_writer_holds,
    release_keeps_the_row_of_a_new_claim,
)
