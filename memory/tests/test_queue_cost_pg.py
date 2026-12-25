"""PostgreSQL proof of the queue statements of a failing project and of the charge of the mining
stage.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import os
from typing import Any

import pytest

from memtrunk_memory.ingestion import consolidation, mining_spend
from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.shared.models import ConsolidationJob
from memtrunk_memory.shared.platform import clock
from tests.erase_race_support import USER, configure
from tests.test_digest_queue_pg import PAST, _jobs, queue  # noqa: F401 (fixtures)
from tests.test_failed_digest_spend import DIGEST_COST, stored_spend
from tests.test_mining_spend import PROCEDURE_COST, _digest, _serve, _spent, _unmined
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)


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

    await consolidation_jobs.complete(
        queue, job_id, project="/p/b", remainder=True, failed_next=True
    )

    assert _kept(await _job(queue, job_id)) == ("pending", 2, "/p/a", 1, PAST, "Boom")
    (claimed,) = await consolidation_jobs.claim_batch(
        queue, limit=5, now=clock.now_iso(), claimed_by="w"
    )
    assert (claimed["deferrals"], claimed["lastDeferReason"]) == (1, None)
    await consolidation_jobs.complete(queue, job_id, project="/p/a", remainder=True)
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

    await consolidation_jobs.release(queue, job_id, reason="gate_off", project=named)

    job = await _job(queue, job_id)
    assert (job.status, job.lastDeferReason, job.project) == ("pending", "gate_off", stored)


async def test_the_mining_stage_charges_its_calls_and_skips_a_capped_user(
    queue, monkeypatch
) -> None:
    configure(monkeypatch)
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 1)
    monkeypatch.setattr(mining_spend, "effective_daily_digest_cap_usd", lambda: 1.0)
    capped = await _digest(queue, "capped-user")
    await _digest(queue, USER, minute=1)
    await _spent(queue, 1.0, "capped-user")
    server = _serve(monkeypatch)

    await consolidation._consolidate_and_mine(queue)

    assert server.calls == ["facts", "procedures"]
    assert await stored_spend(queue) == (DIGEST_COST + PROCEDURE_COST, 2)
    assert await _unmined(queue) == [capped]
