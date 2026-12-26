"""The retention sweep expires the parked turns of each closed project of a session."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import pytest
from sqlalchemy import select

from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import parked_turns, unread_turns
from memtrunk_memory.shared.models import SessionMemory
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import ERASED, OTHER_PROJECT, PROJECT, USER, Sessionmaker

_job = coverage._job
sm = coverage.sm

OPEN = "/w/open"


def _ts(day: int) -> str:
    return f"2020-01-{day:02d}T00:00:00.000Z"


async def _closed(sm: Sessionmaker) -> None:
    await parked.switch(sm, on=False)
    await parked.switch(sm, on=False, project=OTHER_PROJECT)


async def test_each_closed_project_expires_in_one_sweep(sm) -> None:
    await _closed(sm)
    await parked.switch(sm, on=True, project=OPEN)
    first = await parked.turn(sm, ts=_ts(1))
    second = await parked.turn(sm, ts=_ts(2), project=OTHER_PROJECT)
    waits = await parked.turn(sm, ts=_ts(3), project=OPEN)
    await parked.park(sm, project=PROJECT)
    await parked.settings()

    assert await parked.sweep(sm) == 2

    assert await parked.kept(sm, [first, second, waits]) == [waits]
    assert (await _job(sm)).lastDeferReason == "gate_off"
    assert await parked.sweep(sm) == 0
    assert (await _job(sm)).lastDeferReason is None


async def _places(sm: Sessionmaker) -> dict[int, str | None]:
    async with sm() as session:
        places = await unread_turns.loose_places(session, user_id=USER, session_ids=[ERASED])
    return {turn_id: owner for turn_id, _, owner in places}


@pytest.mark.parametrize("batches", range(1, 9))
async def test_a_sweep_that_ends_between_two_projects_moves_no_turn(
    sm, monkeypatch, batches: int
) -> None:
    await _closed(sm)
    projects = (PROJECT, OTHER_PROJECT, None, PROJECT, None)
    ids = [await parked.turn(sm, ts=_ts(n + 1), project=p) for n, p in enumerate(projects)]
    await parked.park(sm, project=PROJECT)
    await parked.settings()
    before = await _places(sm)
    assert before == {ids[2]: OTHER_PROJECT, ids[4]: PROJECT}
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", batches)

    await parked.sweep(sm)

    after = await _places(sm)
    assert after == {turn_id: before[turn_id] for turn_id in after}


async def test_the_turns_with_no_project_expire_over_several_reads(sm, monkeypatch) -> None:
    """The first reads find turns that a recent recall keeps. The later ones still count. The turn
    of PROJECT expires too, and each kept turn keeps PROJECT as its stored place."""
    await _closed(sm)
    monkeypatch.setattr(parked_turns, "IDS_PER_STATEMENT", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 3)
    own = await parked.turn(sm, ts=_ts(1))
    recalled = {"lastAccessedAt": "2999-01-01T00:00:00.000Z"}
    kept = [await parked.turn(sm, ts=_ts(n), project=None, **recalled) for n in (2, 3, 4)]
    old = [await parked.turn(sm, ts=_ts(n), project=None) for n in range(5, 10)]
    await parked.park(sm, project=PROJECT)
    await parked.settings()

    assert await parked.sweep(sm) == 6

    assert await parked.kept(sm, [own, *kept, *old]) == kept
    async with sm() as session:
        statement = select(SessionMemory.placedProject).where(SessionMemory.id.in_(kept))
        assert list(await session.scalars(statement)) == [PROJECT] * 3


async def test_a_budget_that_ends_between_the_two_steps_keeps_the_turns_of_the_project(
    sm, monkeypatch
) -> None:
    await _closed(sm)
    own = await parked.turn(sm, ts=_ts(1))
    follower = await parked.turn(sm, ts=_ts(2), project=None)
    await parked.park(sm, project=PROJECT)
    await parked.settings()
    # The step of the turns with no project takes the only batch.
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [own, follower]) == [own]
    monkeypatch.undo()
    assert await parked.sweep(sm) == 1
    assert await parked.kept(sm, [own]) == []
