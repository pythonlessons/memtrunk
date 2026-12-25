"""A cancel during the charge of a digest releases the job of a discarded one only."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.consolidation_memory_gate import MemoryGateDiscard
from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.repositories.erase_guard import SourceErasedError
from memtrunk_memory.shared.models import ConsolidationJob
from memtrunk_memory.shared.platform.clock import now_iso
from tests.erase_race_support import OTHER_PROJECT, allow_deep, seed_turns
from tests.held_call_support import wait_for_entry
from tests.test_failed_digest_spend import (  # noqa: F401 (fixtures)
    DIGEST_COST,
    Server,
    cancel_during_the_write,
    digest,
    hold_a_charge_write,
    install,
    jobs,
    seed,
    sm,
    stored_spend,
    tick,
)


@pytest.mark.parametrize(
    ("check", "discard"),
    [
        ("require_sources", SourceErasedError("erased")),
        ("require_memory_on", MemoryGateDiscard(project_off=True)),
        ("require_memory_on", MemoryGateDiscard()),
    ],
    ids=["source_erased", "project_off", "user_off"],
)
async def test_a_cancel_during_the_charge_of_a_discarded_digest_releases_the_job(
    sm, monkeypatch, check: str, discard: Exception
) -> None:
    install(monkeypatch, Server(digest=[digest()]), "digest")
    await seed(sm)
    monkeypatch.setattr(consolidation, check, AsyncMock(side_effect=discard))
    entered, release = hold_a_charge_write(monkeypatch)

    await cancel_during_the_write(sm, entered, release)

    assert await jobs(sm) == [("pending", None)]
    assert await stored_spend(sm) == (DIGEST_COST, 1)


async def test_a_cancel_after_a_stored_digest_leaves_the_claim_of_another_worker(
    sm, monkeypatch
) -> None:
    """A second project stays for a later run, so the job is pending during the charge."""
    install(monkeypatch, Server(digest=[digest()]), "digest")
    await seed(sm)
    await seed_turns(sm, project=OTHER_PROJECT)
    await allow_deep(sm, project=OTHER_PROJECT)
    entered, release = hold_a_charge_write(monkeypatch)
    running = asyncio.create_task(tick(sm))
    await wait_for_entry(entered, running)
    claim = consolidation_jobs.claim_batch(sm, limit=5, now=now_iso(), claimed_by="other")
    assert len(await claim) == 1

    running.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await running

    async with sm() as session:
        job = (await session.scalars(select(ConsolidationJob))).one()
    assert (job.status, job.claimedBy) == ("claimed", "other")
