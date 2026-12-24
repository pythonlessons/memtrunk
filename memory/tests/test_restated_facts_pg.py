"""The restatement cases of test_restated_facts.py on a live PostgreSQL, and the cases that only
a real server can show: a digest whose transaction is open while an erase commits, and an erase
that waits for a writer.

Runs only when MEMTRUNK_TEST_PG_DIRECT_URL is set. The module creates its own scratch database.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.repositories import erase_guard, restatement, session_memory
from memtrunk_memory.shared.models import MemoryBase
from tests.erase_race_support import (
    PROJECT,
    USER,
    Sessionmaker,
    allow_deep,
    configure,
    during,
    erase,
    install,
    leaks,
    seed_turns,
    waits_for_a_lock,
)
from tests.restated_support import (
    LATEST,
    MARKS,
    ONE,
    S1,
    S2,
    TWO,
    Claims,
    adjudicate_with,
    claim_is_latest_and_alone,
    derived,
    nothing,
    restated,
    say,
    shapes,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)
from tests.test_restated_facts import (  # noqa: F401 (the shared cases run here too)
    test_a_fact_of_one_session_goes_with_it,
    test_a_global_fact_is_handed_over_in_each_project,
    test_a_handed_over_fact_starts_its_decay_at_the_erase,
    test_a_handover_keeps_a_corrected_fact_closed,
    test_a_handover_never_reaches_another_user,
    test_a_hidden_arm_stores_no_restatement,
    test_a_procedure_takes_over_as_a_procedure,
    test_a_project_delete_hands_over_to_another_project,
    test_a_restatement_that_an_erase_moved_stays_a_restatement,
    test_a_purge_that_stops_part_way_leaves_nothing_on_the_next_run,
    test_a_restatement_keeps_its_own_wording_and_source,
    test_a_session_has_one_restatement_of_a_fact,
    test_a_writer_restates_a_fact_of_another_session,
    test_an_erase_after_the_target_read_keeps_the_claim,
    test_an_erase_around_a_correction_of_another_session,
    test_an_erase_follows_a_chain_of_restatements,
    test_an_erase_inside_the_adjudicator_call_keeps_the_claim,
    test_an_erase_keeps_what_the_other_session_states,
    test_an_erase_of_two_sessions_hands_the_fact_to_the_third,
    test_an_erase_that_refused_for_a_global_fact_succeeds,
    test_each_search_finds_the_promoted_row,
    test_lists_and_counts_leave_restatements_out,
    test_no_search_finds_a_restatement,
    test_the_oldest_restatement_of_each_project_takes_over,
    test_three_sessions_hand_the_fact_over,
)
from tests.test_restated_sweep import (  # noqa: F401 (the shared cases run here too)
    test_a_sweep_merges_two_facts_of_one_session,
    test_a_sweep_moves_the_restatements_of_a_loser,
    test_a_sweep_restates_between_two_facts_of_unknown_sessions,
    test_a_sweep_restates_the_loser_of_another_session,
    test_an_erase_after_a_sweep_succeeds,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)


@pytest_asyncio.fixture
async def sm(pg_sessionmaker, monkeypatch) -> AsyncIterator[Sessionmaker]:
    """The scratch database, emptied after each test, with the fake models."""
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    configure(monkeypatch)
    yield pg_sessionmaker
    async with pg_sessionmaker() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


async def _ready_digest(sm: Sessionmaker, monkeypatch) -> None:
    """A fact of the first session, and working turns of the second one that restate it."""
    await say(sm, monkeypatch, S1)
    await seed_turns(sm, session_id=S2, text=TWO)
    await allow_deep(sm, USER, PROJECT)
    install(monkeypatch, Claims(), "digest")
    monkeypatch.setattr(consolidation, "known_facts_enabled", lambda: False)


async def test_a_digest_restates_a_fact_of_another_session(sm, monkeypatch) -> None:
    await _ready_digest(sm, monkeypatch)
    adjudicate_with(monkeypatch, nothing)

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}


async def test_a_digest_keeps_its_claim_after_an_erase_inside_the_adjudicator_call(
    sm, monkeypatch
) -> None:
    await _ready_digest(sm, monkeypatch)
    ran = adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1))

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    assert ran == ["hook"]
    await claim_is_latest_and_alone(sm)


async def test_a_digest_keeps_its_claim_after_an_erase_after_the_target_read(
    sm, monkeypatch
) -> None:
    await _ready_digest(sm, monkeypatch)
    adjudicate_with(monkeypatch, nothing)
    during(
        monkeypatch,
        restatement,
        "insert_memories",
        lambda: erase(sm, "session", session_id=S1),
        before=True,
    )

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    await claim_is_latest_and_alone(sm)


async def test_an_erase_that_meets_a_fold_waits_and_the_writer_discards(sm, monkeypatch) -> None:
    await _ready_digest(sm, monkeypatch)
    adjudicate_with(monkeypatch, nothing)
    erasing: list[asyncio.Task[None]] = []
    waited: list[bool] = []

    async def start_the_erase() -> None:
        erasing.append(asyncio.ensure_future(erase(sm, "session", session_id=S1)))
        waited.append(await waits_for_a_lock(sm, erasing[0]))

    # The fold holds the row lock of the fact now, and the writer has not checked its sources.
    during(monkeypatch, session_memory, "reinforce_fact", start_the_erase)

    assert await consolidation.consolidate_working_to_episodic(sm) == 0
    await erasing[0]

    assert waited == [True]
    assert await derived(sm) == []
    assert await leaks(sm, MARKS[S1]) == []
    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    assert await shapes(sm) == {TWO: LATEST}


async def test_a_fold_of_its_own_stores_nothing_while_an_erase_runs(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    async with sm() as holder, holder.begin():
        await erase_guard.lock_for_erase(holder, USER)
        await say(sm, monkeypatch, S2)

    assert await shapes(sm) == {ONE: LATEST}


async def test_an_erase_waits_for_a_checked_restatement_and_hands_it_over(sm, monkeypatch) -> None:
    await _ready_digest(sm, monkeypatch)
    adjudicate_with(monkeypatch, nothing)
    erasing: list[asyncio.Task[None]] = []
    waited: list[bool] = []

    async def start_the_erase() -> None:
        erasing.append(asyncio.ensure_future(erase(sm, "session", session_id=S1)))
        waited.append(await waits_for_a_lock(sm, erasing[0]))

    during(monkeypatch, consolidation, "keep_targets", start_the_erase)

    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    await erasing[0]

    assert waited == [True]
    await claim_is_latest_and_alone(sm)
