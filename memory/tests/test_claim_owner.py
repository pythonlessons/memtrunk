"""A late cancel or error of a worker leaves the claim that another worker holds.

A digest with turns left gives its job back inside the store transaction. Another claim can take the
job before the first worker ends. ``release`` and ``fail`` then must not change the job. A claim can
also go before the store transaction. ``complete`` then raises, and the worker stores nothing.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.item_progress import _INSTANCE_TAG
from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.shared.models import ConsolidationJob
from memtrunk_memory.shared.platform.clock import iso_after_seconds, now_iso
from tests.erase_race_support import (
    ERASED,
    OTHER_PROJECT,
    USER,
    Sessionmaker,
    allow_deep,
    seed_turns,
)
from tests.held_call_support import wait_for_entry
from tests.lookahead_support import (
    USAGE,
    Saying,
    _before_the_store_of,
    _results,
    _seed,
    _write,
    fake_env,  # noqa: F401
)
from tests.test_consolidation_lookahead import Trace, _drain, _install, _jobs, _spend, _store
from tests.test_failed_digest_spend import (  # noqa: F401 (fixtures)
    Server,
    digest,
    install,
    seed,
    sm,
    tick,
)


def _hold_after_the_digest(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the worker between the commit of its digest and the return. Then raise *error*."""
    entered, release = asyncio.Event(), asyncio.Event()
    real = consolidation._digest_and_store

    async def store(*args: Any, **kwargs: Any) -> Any:
        result = await real(*args, **kwargs)
        entered.set()
        await release.wait()
        if error is not None:
            raise error
        return result

    monkeypatch.setattr(consolidation, "_digest_and_store", store)
    return entered, release


async def _claim_of_the_job(sm: Sessionmaker) -> tuple[Any, ...]:
    async with sm() as session:
        job = (await session.scalars(select(ConsolidationJob))).one()
    return job.status, job.claimedBy, job.claimedAt, job.attempts, job.lastDeferReason


@pytest.mark.parametrize("tag", ["other", _INSTANCE_TAG], ids=["other_tag", "same"])
@pytest.mark.parametrize("end", ["cancel", "error"])
async def test_a_late_end_leaves_the_claim_of_the_next_worker(
    sm, monkeypatch, end: str, tag: str
) -> None:
    """A second project stays for a later run, so the job is pending after the commit."""
    install(monkeypatch, Server(digest=[digest()]), "digest")
    await seed(sm)
    await seed_turns(sm, project=OTHER_PROJECT)
    await allow_deep(sm, project=OTHER_PROJECT)
    await api.set_memory_settings({"consolidationDeadLetterThreshold": 1})
    monkeypatch.setattr(consolidation, "emit_memory_event", notice := AsyncMock())
    error = RuntimeError("late") if end == "error" else None
    entered, release = _hold_after_the_digest(monkeypatch, error)
    running = asyncio.create_task(tick(sm))
    await wait_for_entry(entered, running)
    later = iso_after_seconds(1)
    assert len(await consolidation_jobs.claim_batch(sm, limit=5, now=later, claimed_by=tag)) == 1

    if end == "cancel":
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    else:
        release.set()
        await running

    assert await _claim_of_the_job(sm) == ("claimed", tag, later, 0, None)
    notice.assert_not_awaited()


@pytest.mark.parametrize("end", ["release", "fail"])
async def test_a_claim_of_another_worker_with_the_same_time_stays(sm, end: str) -> None:
    """The clocks of two hosts can give one time stamp to two claims."""
    stamp = now_iso()
    await consolidation_jobs.enqueue_idle_sessions(sm, sessions=[(USER, ERASED)], now=stamp)
    (job,) = await consolidation_jobs.claim_batch(sm, limit=1, now=stamp, claimed_by="second")
    first = {**job, "claimedBy": "first", "claimedAt": stamp}

    if end == "release":
        await consolidation_jobs.release(sm, first, reason="cancelled")
    else:
        assert not await consolidation_jobs.fail(
            sm, first, "Boom", backoff_base=1, backoff_max=1, dead_threshold=1
        )

    assert await _claim_of_the_job(sm) == ("claimed", "second", stamp, 0, None)


async def _row_of_the_job(sm: Sessionmaker) -> dict[str, Any]:
    async with sm() as session:
        rows = await session.execute(select(ConsolidationJob.__table__))
        return dict(rows.mappings().one())


async def _set(sm: Sessionmaker, **values: Any) -> None:
    async with sm() as session, session.begin():
        await session.execute(update(ConsolidationJob).values(**values))


@pytest.mark.parametrize(
    "change",
    [
        {"status": "done"},
        {"status": "pending"},
        {"status": "failed"},
        {"status": "dead"},
        {"claimedBy": "other"},
        {"claimedAt": "2020-01-01T00:00:00.000Z"},
    ],
    ids=["done", "pending", "failed", "dead", "other-worker", "other-claim"],
)
async def test_complete_changes_a_job_only_under_its_claim(sm, change: dict[str, str]) -> None:
    await consolidation_jobs.enqueue_idle_sessions(sm, sessions=[(USER, ERASED)], now=now_iso())
    (job,) = await consolidation_jobs.claim_batch(sm, limit=1, now=now_iso(), claimed_by="first")
    await _set(sm, **change)
    before = await _row_of_the_job(sm)

    await consolidation_jobs.complete(sm, job, project=OTHER_PROJECT)
    with pytest.raises(consolidation_jobs.ClaimLost):
        async with sm() as session, session.begin():
            await consolidation_jobs.complete(sm, job, project=OTHER_PROJECT, session=session)

    assert await _row_of_the_job(sm) == before
    # Positive control: with the claim back, the same call ends the job.
    await _set(sm, status="claimed", claimedBy=job["claimedBy"], claimedAt=job["claimedAt"])
    await consolidation_jobs.complete(sm, job, project=OTHER_PROJECT)
    after = await _row_of_the_job(sm)
    assert (after["status"], after["project"]) == ("done", OTHER_PROJECT)


async def test_an_early_result_whose_claim_is_lost_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Another worker takes the job of s1 after its early call and before its store."""
    trace = Trace()

    async def take() -> None:
        job = ConsolidationJob.sessionId == "s1"
        await _write(update(ConsolidationJob).where(job).values(claimedBy="other"))

    async with _store(tmp_path / "early.db", monkeypatch):
        await _seed(2, 2)
        stub = Saying(trace, usage=USAGE)
        _install(monkeypatch, stub, trace)
        _before_the_store_of(monkeypatch, "s1", take)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            await _drain()
        jobs, spend = await _jobs(), await _spend()

    assert len(stub.prompts) == 2
    assert jobs[1][:2] == ("s1", "claimed")
    assert spend == pytest.approx(2 * USAGE)
    assert _results(caplog) == [(0, 1, " claim_lost=1")]
