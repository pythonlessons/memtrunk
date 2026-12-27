"""A consolidation run releases only its own claims.

A background run and a tool call can share one process. Each claim records its owner, so the release
at the end of the run leaves the claim of the tool tick.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
from argparse import Namespace

import pytest
from sqlalchemy import select

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.ingestion import consolidation, item_progress
from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.shared.models import ConsolidationJob, SessionMemory
from memtrunk_memory.shared.platform.clock import now_iso
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import (
    PROJECT,
    USER,
    Model,
    Sessionmaker,
    allow_deep,
    install,
    seed_turns,
)
from tests.held_call_support import wait_for_entry

sm = coverage.sm

RUN_SESSIONS = ("s-run-1", "s-run-2")
Claim = tuple[str, str | None, str | None]


async def _claims(sm: Sessionmaker) -> dict[str, Claim]:
    """The status, owner and claim time of the job of each session."""
    async with sm() as session:
        rows = await session.scalars(select(ConsolidationJob))
        return {job.sessionId: (job.status, job.claimedBy, job.claimedAt) for job in rows}


async def _digested(sm: Sessionmaker) -> list[str | None]:
    async with sm() as session:
        query = select(SessionMemory.sessionId).where(SessionMemory.role == "summary")
        return list(await session.scalars(query))


async def _background_run(sm: Sessionmaker, entry: str) -> None:
    """A run as the hooks start it. ``wait`` is the ``--wait`` hook, whose tick runs in the tool."""
    if entry == "tick":
        await hooks_cli._consolidate_with(
            USER, [PROJECT], lambda: consolidation.run_memory_consolidation_tick(sm)
        )
        return
    args = Namespace(wait=True, user_id=USER)
    send = hooks_cli.local_transport(USER)
    await hooks_cli._consolidate_locally(send, args, RUN_SESSIONS[0], PROJECT)


@pytest.mark.parametrize("entry", ["tick", "wait"])
async def test_a_background_run_releases_its_claims_and_leaves_the_claim_of_a_tool_tick(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    await api.set_memory_settings({"consolidationMaxConcurrency": 1})
    tool_in, tool_out, run_in = asyncio.Event(), asyncio.Event(), asyncio.Event()
    # The digest call of the tool tick comes first. The digest call of the run never returns.
    gates = [(tool_in, tool_out), (run_in, asyncio.Event())]

    async def hold() -> None:
        entered, leave = gates.pop(0)
        entered.set()
        await leave.wait()

    install(monkeypatch, Model(hold), "digest")
    await allow_deep(sm)
    await seed_turns(sm, session_id="s-tool")
    # A tool call starts its tick outside every run.
    tool = asyncio.create_task(consolidation.run_memory_consolidation_tick(sm))
    await wait_for_entry(tool_in, tool)
    held = (await _claims(sm))["s-tool"]
    assert held[:2] == ("claimed", item_progress._INSTANCE_TAG)

    for session_id in RUN_SESSIONS:
        await seed_turns(sm, session_id=session_id)
    run = asyncio.create_task(_background_run(sm, entry))
    await wait_for_entry(run_in, run)
    # One digest runs at a time, so the run holds one job that it never started.
    claimed = await _claims(sm)
    assert [claimed[session_id][0] for session_id in RUN_SESSIONS] == ["claimed", "claimed"]
    run.cancel()  # As the time limit of a run does.
    with pytest.raises(asyncio.CancelledError):
        await run

    after = await _claims(sm)
    assert after["s-tool"] == held
    assert [after[session_id] for session_id in RUN_SESSIONS] == [("pending", None, None)] * 2
    (owner,) = {claimed[session_id][1] for session_id in RUN_SESSIONS}
    assert owner != item_progress._INSTANCE_TAG
    assert str(owner).startswith(f"{item_progress._INSTANCE_TAG}:")

    tool_out.set()
    assert await tool == 1
    assert (await _claims(sm))["s-tool"][0] == "done"
    assert await _digested(sm) == ["s-tool"]


async def _scope(
    sm: Sessionmaker, claimed: asyncio.Event, leave: asyncio.Event, error: Exception | None = None
) -> None:
    """Claim one job inside a run, hold it until *leave*, then end with *error*."""
    async with item_progress.claim_run(sm):
        await consolidation_jobs.claim_batch(
            sm, limit=1, now=now_iso(), claimed_by=item_progress.claim_owner()
        )
        claimed.set()
        await leave.wait()
        if error is not None:
            raise error


@pytest.mark.parametrize("end", ["success", "error", "cancel"])
async def test_a_run_that_ends_leaves_the_claims_of_an_overlapping_run(
    sm: Sessionmaker, end: str
) -> None:
    await consolidation_jobs.enqueue_idle_sessions(
        sm, sessions=[(USER, "s-first"), (USER, "s-second")], now=now_iso()
    )
    events = [asyncio.Event() for _ in range(4)]
    first_in, first_out, second_in, second_out = events
    error = RuntimeError("tick failed") if end == "error" else None
    first = asyncio.create_task(_scope(sm, first_in, first_out, error))
    await wait_for_entry(first_in, first)
    second = asyncio.create_task(_scope(sm, second_in, second_out))
    await wait_for_entry(second_in, second)
    held = (await _claims(sm))["s-second"]
    assert held[0] == "claimed"

    if end == "cancel":
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    else:
        first_out.set()
        if error is not None:
            with pytest.raises(RuntimeError, match="tick failed"):
                await first
        else:
            await first

    after = await _claims(sm)
    assert after["s-first"] == ("pending", None, None)
    assert after["s-second"] == held
    second_out.set()
    await second
    assert (await _claims(sm))["s-second"] == ("pending", None, None)


async def test_the_end_of_a_run_restores_the_claim_owner(sm: Sessionmaker) -> None:
    assert item_progress.claim_owner() == item_progress._INSTANCE_TAG
    async with item_progress.claim_run(sm):
        outer = item_progress.claim_owner()
        async with item_progress.claim_run(sm):
            assert item_progress.claim_owner() not in (outer, item_progress._INSTANCE_TAG)
        assert item_progress.claim_owner() == outer
    assert item_progress.claim_owner() == item_progress._INSTANCE_TAG
