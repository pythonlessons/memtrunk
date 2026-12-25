"""A small budget over several sweeps expires the same parked turns as the default budget.

The budget decides when a turn goes, and never which turn goes. So each data set runs two times on
the same database: with the default budget, and with one row for each batch, three rows for each
sweep and one row for each turn of a user.
"""

# ruff: noqa: F811 -- the imported fixture is requested by name

from __future__ import annotations

import random
from typing import Any

import pytest
from sqlalchemy import delete

from memtrunk_memory.ingestion import enrichment, parked_expiry
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    MemoryPrincipalProject,
    SessionMemory,
    SessionMemoryArchive,
)
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import Sessionmaker

sm = coverage.sm

PROJECTS = ("/w/p0", "/w/p1", "/w/p2")
NEVER_OLD = "2999-01-01T00:00:00.000Z"


async def _turn(sm: Sessionmaker, user: str, session_id: str, **fields: Any) -> int:
    return await parked.turn(sm, userId=user, sessionId=session_id, **fields)


async def _random_turn(sm: Sessionmaker, rng: random.Random, user: str, session_id: str) -> int:
    day, second = rng.randint(1, 4), rng.randint(0, 59)
    ts = f"2020-01-{day:02d}T00:00:{second:02d}.000Z"
    role = rng.choice(("user", "user", "assistant", "summary"))
    return await _turn(
        sm,
        user,
        session_id,
        project=rng.choice((None, None, *PROJECTS)),
        ts=NEVER_OLD if rng.random() < 0.08 else ts,
        role=role,
        tier="episodic" if role == "summary" else "working",
        consolidatedAt=parked.OLD if rng.random() < 0.1 else None,
        sessionKind="subagent" if rng.random() < 0.1 else None,
        lastAccessedAt=NEVER_OLD if rng.random() < 0.1 else None,
    )


async def _seed(sm: Sessionmaker, rng: random.Random) -> tuple[list[int], list[int]]:
    """Four users with random turns in two sessions each. A third session holds two old turns of a
    closed project, which expire in each case. Return the ids of all turns and of the sure ones."""
    ids: list[int] = []
    sure: list[int] = []
    for number in range(4):
        user = f"u{number}"
        await parked.switch(sm, on=False, user=user, project=PROJECTS[0])
        await parked.switch(sm, on=rng.random() < 0.3, user=user, project=PROJECTS[1])
        session_id = f"sure-{user}"
        sure += [await _turn(sm, user, session_id, project=PROJECTS[0]) for _ in range(2)]
        await parked.park(sm, session_id, userId=user)
        # A newer day of each scope that no sweep deletes, so each active-days cutoff stays.
        for project in (*PROJECTS, None):
            ids.append(await _turn(sm, user, f"newer-{user}", project=project, ts=parked.NEWER))
        for part in range(2):
            session_id = f"s{part}-{user}"
            for _ in range(rng.randint(2, 6)):
                ids.append(await _random_turn(sm, rng, user, session_id))
            if rng.random() < 0.8:
                project = rng.choice((None, *PROJECTS))
                await parked.park(sm, session_id, userId=user, project=project)
    return ids + sure, sure


async def _empty(sm: Sessionmaker) -> None:
    async with sm() as session, session.begin():
        for model in (
            SessionMemoryArchive,
            ConsolidationJob,
            SessionMemory,
            MemoryPrincipalProject,
        ):
            await session.execute(delete(model))
    parked_expiry.reset_for_testing()


async def _expire_all(sm: Sessionmaker, seed: int, mode: str) -> dict[str, Any]:
    """Seed the database and sweep until three sweeps in a row delete nothing. The turns are named
    by their place in the seed, because each run gives them new ids."""
    await _empty(sm)
    ids, sure = await _seed(sm, random.Random(seed))
    await parked.settings(mode, "retain-inactive")
    idle = sweeps_that_deleted = 0
    for _ in range(80):
        deleted = await parked.sweep(sm)
        sweeps_that_deleted += bool(deleted)
        idle = 0 if deleted else idle + 1
        if idle == 3:
            break
    assert idle == 3
    kept, archived = set(await parked.kept(sm, ids)), set(await parked.archived(sm))
    return {
        "kept": [place for place, turn_id in enumerate(ids) if turn_id in kept],
        "archived": [place for place, turn_id in enumerate(ids) if turn_id in archived],
        "sure_left": kept & set(sure),
        "sweeps_that_deleted": sweeps_that_deleted,
    }


@pytest.mark.parametrize(("seed", "mode"), [(1, "calendar-days"), (2, "active-days")])
async def test_a_small_budget_expires_the_same_turns_as_the_default_one(
    sm, monkeypatch, seed: int, mode: str
) -> None:
    monkeypatch.setattr(parked_expiry, "_random", random.Random(seed))
    monkeypatch.setattr(parked_expiry._line, "random", random.Random(seed))
    default = await _expire_all(sm, seed, mode)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 3)
    monkeypatch.setattr(parked_expiry, "_USER_BATCHES", 1)

    small = await _expire_all(sm, seed, mode)

    assert (small["kept"], small["archived"]) == (default["kept"], default["archived"])
    assert not default["sure_left"]
    # The 8 sure turns do not fit in 2 sweeps of 3 rows.
    assert small["sweeps_that_deleted"] >= 3
