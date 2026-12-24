"""The duplicate sweep never puts a source of another session on the survivor of a merge.

A loser of another session keeps its sources and becomes a restatement, so an erase of either
session succeeds. The tests run on SQLite, and test_dedup_sweep_reads_pg.py runs cases again.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.ingestion import dedup_sweep
from memtrunk_memory.shared.models import MemoryConcept
from tests.dedup_sweep_support import script, settings, verdict_per_pair
from tests.erase_race_support import PROJECT, USER, erase, leaks
from tests.restated_support import (
    LATEST,
    MARKS,
    ONE,
    S1,
    S2,
    S3,
    TEXTS,
    TWO,
    chunk,
    derived,
    forget,
    restated,
    row,
    say,
    search,
    shapes,
)
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)


async def _two_facts(sm, monkeypatch, *, second_session: str = S2) -> tuple[int, int]:
    """Two latest facts with near wordings. The longer one survives a sweep."""
    await say(sm, monkeypatch, S1, verdict="DISTINCT")
    await say(sm, monkeypatch, second_session, TWO, verdict="DISTINCT")
    return (await row(sm, ONE)).id, (await row(sm, TWO)).id


async def _sweep(sm, monkeypatch) -> dict[str, Any]:
    settings(monkeypatch, consolidationMaxRequestsPerMinute=0.0)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    return await dedup_sweep.run_dedup_sweep(sm, user_id=USER, project=PROJECT, dry_run=False)


async def test_a_sweep_restates_the_loser_of_another_session(sm, monkeypatch) -> None:
    survivor, loser = await _two_facts(sm, monkeypatch)
    before = {r.id: r.sourceIds for r in await derived(sm)}
    await chunk(sm)

    assert (await _sweep(sm, monkeypatch))["retired"] == 1

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}
    assert {r.id: r.sourceIds for r in await derived(sm)} == before
    assert (await row(sm, ONE)).reinforcements == 1
    assert (await row(sm, TWO)).tvalidEnd is not None
    found = await search(sm, loser, None)
    assert found == dict.fromkeys(("lexical", "dense", "concept", "chunk", "chunk search"), False)


@pytest.mark.parametrize("erased", [S1, S2])
async def test_an_erase_after_a_sweep_succeeds(sm, monkeypatch, erased: str) -> None:
    other = S2 if erased == S1 else S1
    await _two_facts(sm, monkeypatch)
    await _sweep(sm, monkeypatch)

    await erase(sm, "session", session_id=erased)

    assert await shapes(sm) == {TEXTS[other]: LATEST}
    assert await leaks(sm, MARKS[erased]) == []
    left = await row(sm, TEXTS[other])
    concepts = select(MemoryConcept.concept).where(MemoryConcept.memoryId == left.id)
    async with sm() as session:
        assert sorted(await session.scalars(concepts)) == sorted(left.concepts)


async def test_a_sweep_restates_between_two_facts_of_unknown_sessions(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1, verdict="DISTINCT", source_ids=[999_998])
    await say(sm, monkeypatch, S2, verdict="DISTINCT", source_ids=[999_999])

    await _sweep(sm, monkeypatch)

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}
    assert (await row(sm, ONE)).sourceIds == [999_998]


async def test_a_sweep_merges_two_facts_of_one_session(sm, monkeypatch) -> None:
    await _two_facts(sm, monkeypatch, second_session=S1)
    sources = [r.sourceIds[0] for r in await derived(sm)]

    await _sweep(sm, monkeypatch)

    assert await shapes(sm) == {ONE: LATEST, TWO: ("semantic", False, ONE)}
    assert (await row(sm, ONE)).sourceIds == sorted(sources)


@pytest.mark.parametrize("loser_session", [S1, S2])
async def test_a_sweep_moves_the_restatements_of_a_loser(
    sm, monkeypatch, loser_session: str
) -> None:
    await _two_facts(sm, monkeypatch, second_session=loser_session)
    # The same words in capitals fold into the second fact without an adjudicator.
    await say(sm, monkeypatch, S3, TWO.upper())
    assert (await shapes(sm))[TWO] == ("semantic", True, None)
    (third,) = [r for r in await derived(sm) if r.tier == "restated"]
    assert third.supersededBy == (await row(sm, TWO)).id

    await _sweep(sm, monkeypatch)

    survivor = (await row(sm, ONE)).id
    (moved,) = [r for r in await derived(sm) if r.id == third.id]
    assert (moved.tier, moved.supersededBy) == ("restated", survivor)
    await forget(sm, *{S1, loser_session})
    assert await shapes(sm) == {moved.content: LATEST}
