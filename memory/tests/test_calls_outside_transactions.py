"""The writers plan first and write afterwards, so the store can change during a slow call.

Every test opens its own SQLite file. The PostgreSQL tests are in
test_calls_outside_transactions_pg.py, which also shows that no transaction is open during a
slow call.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory.clients import embedder_client
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.shared.models import SessionMemory
from tests.erase_race_support import (
    ERASED,
    ERASES,
    OTHER_PROJECT,
    PROJECT,
    Sessionmaker,
    add_row,
    allow_deep,
    leaks,
)
from tests.held_call_scenarios import (
    PLANNING_CALLS,
    closed_target,
    concurrent_fold,
    erase_inside,
    unread_consent,
    withdraw_early,
    withdraw_inside,
)
from tests.held_call_support import (
    BASE,
    CANDIDATE,
    CLAIM,
    PLACES,
    WITHDRAWALS,
    Calls,
    graph_rows,
    unmined_digests,
    writer,
)
from tests.restated_support import derived, fact, row
from tests.settings_support import reset_settings_caches
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)

APPLIERS = ("digest", "mining", "report", "turns")
CLOSE_TO_THE_CLAIM = f"{BASE} otterthird"


@pytest.mark.parametrize("kind", ERASES)
@pytest.mark.parametrize("point", PLANNING_CALLS)
@pytest.mark.parametrize("place", PLACES)
async def test_an_erase_inside_a_planning_call_stops_the_write(
    sm, monkeypatch, place: str, point: str, kind: str
) -> None:
    await erase_inside(sm, monkeypatch, place, point, kind)


@pytest.mark.parametrize("withdrawal", WITHDRAWALS)
@pytest.mark.parametrize("point", PLANNING_CALLS)
@pytest.mark.parametrize("place", PLACES)
async def test_a_consent_that_is_withdrawn_during_a_call_stops_the_write(
    sm, monkeypatch, place: str, point: str, withdrawal: str
) -> None:
    await withdraw_inside(sm, monkeypatch, place, point, withdrawal)


@pytest.mark.parametrize("place", ["digest", "mining"])
async def test_a_consent_that_cannot_be_read_stops_the_write(sm, monkeypatch, place: str) -> None:
    await unread_consent(sm, monkeypatch, place)


@pytest.mark.parametrize("withdrawal", WITHDRAWALS)
async def test_a_consent_that_is_withdrawn_during_the_procedure_call_keeps_the_digest_unmined(
    sm, monkeypatch, withdrawal: str
) -> None:
    """The semantic stage committed before the withdrawal. The procedural stage stores nothing."""
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    calls = Calls(on={"procedures": lambda: WITHDRAWALS[withdrawal](sm)})
    job = await writer(sm, monkeypatch, "mining", calls, candidate=False)

    await job.run()

    assert calls.on == {}
    assert [(r.tier, r.content) for r in await derived(sm)] == [("semantic", CLAIM)]
    assert await unmined_digests(sm) == 1


@pytest.mark.parametrize("place", PLACES)
async def test_a_writer_without_a_change_stores_its_rows(sm, monkeypatch, place: str) -> None:
    calls = Calls()
    job = await writer(sm, monkeypatch, place, calls)

    await job.run()

    assert "session_memory.content" in await leaks(sm, "yaksecond")
    assert (await graph_rows(sm) > 0) == (place == "digest")
    assert await unmined_digests(sm) == 0


@pytest.mark.parametrize("place", APPLIERS)
async def test_a_fold_during_the_calls_of_another_writer_is_not_lost(
    sm, monkeypatch, place: str
) -> None:
    await concurrent_fold(sm, monkeypatch, place)


@pytest.mark.parametrize("place", APPLIERS)
async def test_a_target_that_another_writer_closed_keeps_its_successor(
    sm, monkeypatch, place: str
) -> None:
    await closed_target(sm, monkeypatch, place)


@pytest.mark.parametrize("place", APPLIERS)
async def test_two_claims_of_one_batch_fold_into_one_fact(sm, monkeypatch, place: str) -> None:
    job = await writer(
        sm, monkeypatch, place, Calls(), facts=[CLAIM, CLOSE_TO_THE_CLAIM], procedures=[]
    )

    await job.run()

    fact = await row(sm, CANDIDATE)
    assert fact.reinforcements == 2
    assert (fact.confidence, fact.importance) == pytest.approx((0.676, 0.8))


FIRST_CALLS = [
    ("digest", "digest"),
    ("digest", "synthesis"),
    ("mining", "facts"),
    ("mining", "procedures"),
    ("report", "single"),
    ("turns", "single"),
    ("shadow", "single"),
]


@pytest.mark.parametrize("withdrawal", WITHDRAWALS)
@pytest.mark.parametrize(("place", "call"), FIRST_CALLS)
async def test_no_call_follows_a_call_during_which_the_consent_was_withdrawn(
    sm, monkeypatch, place: str, call: str, withdrawal: str
) -> None:
    await withdraw_early(sm, monkeypatch, place, call, withdrawal)


async def test_no_embedding_follows_a_withdrawal_during_a_digest_without_a_roll_up(
    sm, monkeypatch
) -> None:
    await api.set_memory_settings({"memorySynthesisEnabled": False})

    await withdraw_early(sm, monkeypatch, "digest", "digest", "project")


@pytest.mark.parametrize("call", ["facts", "procedures"])
async def test_a_withdrawal_during_one_project_stops_the_calls_for_the_next(
    sm, monkeypatch, call: str
) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    calls = Calls(on={call: lambda: WITHDRAWALS["user"](sm)})
    job = await writer(sm, monkeypatch, "mining", calls)
    await add_row(sm, project=OTHER_PROJECT, content="Digest. Notes of another project.")
    await allow_deep(sm, project=OTHER_PROJECT)

    await job.run()

    assert calls.seen.count(call) == 1
    assert calls.seen[calls.seen.index(call) + 1 :] == []
    assert await unmined_digests(sm) == 2


# --- the procedural tier sees the facts of the same batch -------------------------------------


async def _tiers(sm: Sessionmaker) -> list[tuple[str, str, bool, int]]:
    """The facts and procedures of the store: (tier, content, isLatest, reinforcements)."""
    statement = (
        select(SessionMemory)
        .where(SessionMemory.tier.in_(("semantic", "procedural")))
        .order_by(SessionMemory.id)
    )
    async with sm() as session:
        return [
            (r.tier, r.content, r.isLatest, r.reinforcements)
            for r in await session.scalars(statement)
        ]


async def _one_digest(sm: Sessionmaker, monkeypatch, calls: Calls, **kwargs: Any) -> None:
    job = await writer(sm, monkeypatch, "digest", calls, **kwargs)
    assert await job.run() == 1


@pytest.mark.parametrize("place", APPLIERS[::2])
async def test_a_procedure_that_repeats_a_new_fact_folds_into_it(
    sm, monkeypatch, place: str
) -> None:
    calls = Calls()
    job = await writer(sm, monkeypatch, place, calls, procedures=[CLAIM], candidate=False)

    await job.run()

    assert await _tiers(sm) == [("semantic", CLAIM, True, 1)]
    assert calls.prompts == []


async def test_a_procedure_without_a_vector_folds_into_the_new_fact_that_it_repeats(
    sm, monkeypatch
) -> None:
    calls = Calls()
    job = await writer(sm, monkeypatch, "digest", calls, procedures=[CLAIM], candidate=False)
    embed = embedder_client.embed_documents_classified

    async def no_procedure_vector(embedder: Any, texts: list[str], *, log_prefix: str) -> Any:
        if log_prefix == "consolidation:procedures":
            return [None] * len(texts), "rejected", "BadInput"
        return await embed(embedder, texts, log_prefix=log_prefix)

    monkeypatch.setattr(embedder_client, "embed_documents_classified", no_procedure_vector)

    assert await job.run() == 1

    assert await _tiers(sm) == [("semantic", CLAIM, True, 1)]


async def test_a_procedure_above_the_ceiling_folds_into_a_new_fact(sm, monkeypatch) -> None:
    await api.set_memory_settings({"memorySemanticDuplicateCeiling": 0.5})
    calls = Calls()

    await _one_digest(sm, monkeypatch, calls, procedures=[CLOSE_TO_THE_CLAIM], candidate=False)

    assert await _tiers(sm) == [("semantic", CLAIM, True, 1)]
    assert calls.prompts == []


async def test_a_procedure_that_the_adjudicator_calls_a_duplicate_folds_into_a_new_fact(
    sm, monkeypatch
) -> None:
    calls = Calls()

    await _one_digest(sm, monkeypatch, calls, procedures=[CLOSE_TO_THE_CLAIM], candidate=False)

    assert await _tiers(sm) == [("semantic", CLAIM, True, 1)]
    (prompt,) = calls.prompts
    assert 'tier="semantic" similarity=' in prompt and f">{CLAIM}</stored>" in prompt


async def test_a_procedure_that_corrects_a_new_fact_retires_it(sm, monkeypatch) -> None:
    await _one_digest(
        sm,
        monkeypatch,
        Calls(),
        procedures=[CLOSE_TO_THE_CLAIM],
        candidate=False,
        verdict="CORRECTION",
    )

    assert await _tiers(sm) == [
        ("semantic", CLAIM, False, 0),
        ("procedural", CLOSE_TO_THE_CLAIM, True, 0),
    ]
    async with sm() as session:
        fact, procedure = [
            await session.scalar(select(SessionMemory).where(SessionMemory.content == text))
            for text in (CLAIM, CLOSE_TO_THE_CLAIM)
        ]
    assert (fact.supersededBy, fact.tvalidEnd) == (procedure.id, procedure.ts)


async def test_the_candidate_cap_counts_a_new_fact_in_similarity_order(sm, monkeypatch) -> None:
    await api.set_memory_settings({"memoryDedupCandidatesPerFact": 1})
    calls = Calls()

    await _one_digest(sm, monkeypatch, calls, procedures=[f"{CLAIM} today"], verdict="DISTINCT")

    _facts, procedures = calls.prompts
    assert CLAIM in procedures.split("<stored", 1)[1]
    assert CANDIDATE not in procedures and procedures.count("<stored ") == 1


async def test_a_fact_that_the_fact_tier_retires_is_no_candidate_of_a_procedure(
    sm, monkeypatch
) -> None:
    calls = Calls()

    await _one_digest(
        sm, monkeypatch, calls, procedures=[f"{CANDIDATE} today"], verdict="CORRECTION"
    )

    _facts, procedures = calls.prompts
    assert CANDIDATE not in procedures.split("</new_claim>", 1)[1]


async def test_a_retired_fact_takes_no_place_of_the_candidate_cap(sm, monkeypatch) -> None:
    """The second stored fact is closer to the procedure than the new fact. It must be offered,
    although the retired fact is closer than both."""
    await api.set_memory_settings({"memoryDedupCandidatesPerFact": 1})
    second = f"{CANDIDATE} otterthird"
    calls = Calls()
    job = await writer(
        sm, monkeypatch, "digest", calls, procedures=[f"{CANDIDATE} today"], verdict="CORRECTION"
    )
    await fact(sm, second, sessionId=ERASED, project=PROJECT)

    await job.run()

    _facts, procedures = calls.prompts
    assert f">{second}</stored>" in procedures and procedures.count("<stored ") == 1


async def test_a_new_fact_of_another_embedder_model_is_no_candidate_by_similarity(
    sm, monkeypatch
) -> None:
    """The model changes between the two plans, so their vectors cannot be compared."""
    calls = Calls()
    job = await writer(
        sm, monkeypatch, "digest", calls, procedures=[CLOSE_TO_THE_CLAIM], candidate=False
    )
    embed, model = embedder_client.embed_documents_classified, consolidation.current_embedder_model
    switched: list[str] = []

    async def embedding(embedder: Any, texts: list[str], *, log_prefix: str) -> Any:
        if log_prefix == "consolidation:procedures":
            switched.append("another-model")
        return await embed(embedder, texts, log_prefix=log_prefix)

    monkeypatch.setattr(embedder_client, "embed_documents_classified", embedding)
    monkeypatch.setattr(
        consolidation, "current_embedder_model", lambda: switched[0] if switched else model()
    )

    assert await job.run() == 1

    assert calls.prompts == []
    assert await _tiers(sm) == [
        ("semantic", CLAIM, True, 0),
        ("procedural", CLOSE_TO_THE_CLAIM, True, 0),
    ]


async def test_a_hidden_arm_plans_both_tiers_against_the_stored_rows_only(sm, monkeypatch) -> None:
    calls = Calls()
    job = await writer(sm, monkeypatch, "shadow", calls, procedures=[CLAIM], candidate=False)

    await job.run()

    assert await _tiers(sm) == [("semantic", CLAIM, False, 0), ("procedural", CLAIM, False, 0)]
