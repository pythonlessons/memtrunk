"""`plan_ingest` decides and writes nothing, and `ingest_facts` applies exactly that plan."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import func, select

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.adjudicator import Verdict
from memtrunk_memory.ingestion.ingest_plan import (
    IngestPlan,
    PlanHooks,
    PlanOutcome,
    plan_ingest,
    plan_outcome,
    procedure_ingest_kwargs,
)
from memtrunk_memory.ingestion.summarizer import reset_summarizer_for_testing
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

TS = "2026-01-01T10:00:00.000Z"
# One word apart: above the candidate floor and below the duplicate ceiling for FakeEmbedder,
# so the second claim reaches the adjudicator instead of folding verbatim.
MARIA = "The primary on call engineer for the payments team is Maria"
PRIYA = "The primary on call engineer for the payments team is Priya"
UNRELATED = "Quarterly invoices are archived in the cold storage bucket"


@pytest.fixture(autouse=True)
def _fake_providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    reset_summarizer_for_testing()
    yield
    reset_models_for_testing()
    reset_summarizer_for_testing()
    reset_settings_caches()


def _claims(*texts: str) -> list[dict[str, Any]]:
    return [{"text": text, "type": "fact"} for text in texts]


def _verdicts(decision: str, *, outcome: str | None = None):
    """An adjudicator stand-in that gives every pair the same verdict on its first candidate."""

    async def adjudicate(_sm, *, user_id, pairs, session=None):
        return [
            Verdict(decision, 1 if decision != "DISTINCT" else None, 0.99, outcome or decision)
            for _pair in pairs
        ]

    return adjudicate


async def _ingest(*texts: str, source_ids: list[int] | None = None, **extra: Any) -> int:
    return await consolidation.ingest_facts(
        get_memory_sessionmaker(),
        user_id="u1",
        facts=_claims(*texts),
        source_ids=source_ids or [99],
        event_ts=TS,
        **extra,
    )


async def _plan(*texts: str, adjudicate=None, **extra: Any) -> IngestPlan:
    hooks = PlanHooks(adjudicate=adjudicate) if adjudicate else PlanHooks()
    return await plan_ingest(
        get_memory_sessionmaker(),
        user_id="u1",
        facts=_claims(*texts),
        source_ids=[7],
        event_ts=TS,
        project=None,
        tier="semantic",
        role="fact",
        importance=0.6,
        hooks=hooks,
        **extra,
    )


async def _rows() -> list[SessionMemory]:
    async with get_memory_sessionmaker()() as session:
        return list((await session.scalars(select(SessionMemory).order_by(SessionMemory.id))).all())


def _snapshot(rows: list[SessionMemory]) -> list[tuple[Any, ...]]:
    return [
        (r.id, r.content, r.isLatest, r.supersededBy, r.reinforcements, r.sourceIds) for r in rows
    ]


async def _count() -> int:
    async with get_memory_sessionmaker()() as session:
        return int(await session.scalar(select(func.count()).select_from(SessionMemory)) or 0)


async def test_planning_writes_nothing_and_reports_the_decisions(db_engine):
    await _ingest(MARIA)
    before = _snapshot(await _rows())

    plan = await _plan(PRIYA, UNRELATED, adjudicate=_verdicts("REFINEMENT"))

    assert _snapshot(await _rows()) == before
    assert [row["content"] for row in plan.new_rows] == [PRIYA, UNRELATED]
    assert len(plan.staged) == len(plan.claim_pairs) == len(plan.verdicts) == 1
    assert plan.deferred_outcomes == ["insert_only"]
    assert plan.changed == 2
    assert plan_outcome(plan) == PlanOutcome(plan.new_rows, 0, 1)


async def test_a_verbatim_restatement_is_planned_as_a_fold_with_nothing_to_adjudicate(db_engine):
    await _ingest(MARIA)
    offered: list[int] = []

    async def adjudicate(_sm, *, pairs, **_kwargs):
        offered.append(len(pairs))
        return []

    plan = await _plan(MARIA, adjudicate=adjudicate)

    assert offered == [0]

    assert [row["content"] for row in plan.verbatim_folds] == [MARIA]
    assert plan.new_rows == [] and plan.changed == 1
    assert plan_outcome(plan) == PlanOutcome([], 1, 0)


async def test_the_default_hooks_plan_without_the_consolidation_module(db_engine):
    plan = await _plan(MARIA)
    assert plan.model is not None and plan.new_rows[0]["embedding"] is not None
    assert plan.verdicts == []


async def test_row_extra_marks_new_rows_only(db_engine):
    plan = await _plan(MARIA, row_extra={"sessionKind": "subagent"}, origin_class="agent")
    assert plan.new_rows[0]["sessionKind"] == "subagent"
    assert plan.new_rows[0]["originClass"] == "agent"


@pytest.mark.parametrize(
    ("seed", "incoming", "decision", "rows", "folded", "retired"),
    [
        pytest.param([], [MARIA], None, 1, 0, 0, id="no-candidate-inserts"),
        pytest.param([MARIA], [MARIA], None, 0, 1, 0, id="verbatim-folds"),
        pytest.param([MARIA], [PRIYA], "DISTINCT", 1, 0, 0, id="adjudicated-distinct"),
        pytest.param([MARIA], [PRIYA], "DUPLICATE", 0, 1, 0, id="adjudicated-duplicate"),
        pytest.param([MARIA], [PRIYA], "REFINEMENT", 1, 0, 1, id="adjudicated-refinement"),
        pytest.param([MARIA], [PRIYA], "CORRECTION", 1, 0, 1, id="adjudicated-correction"),
        pytest.param([MARIA], [MARIA, PRIYA, UNRELATED], "DUPLICATE", 1, 2, 0, id="mixed-batch"),
        pytest.param([MARIA], [PRIYA, UNRELATED], "REFINEMENT", 2, 0, 1, id="refinement-and-new"),
    ],
)
async def test_the_plan_outcome_matches_what_the_apply_step_writes(
    db_engine, monkeypatch, seed, incoming, decision, rows, folded, retired
):
    if seed:
        await _ingest(*seed)
    if decision:
        monkeypatch.setattr(consolidation, "adjudicate", _verdicts(decision))
    base = await _rows()

    outcome = plan_outcome(
        await _plan(*incoming, adjudicate=_verdicts(decision) if decision else None)
    )
    assert (len(outcome.rows), outcome.folded, outcome.would_supersede) == (rows, folded, retired)

    await _ingest(*incoming, source_ids=[7])
    # A fold of a claim of another session also writes a restatement, which the plan does not count.
    after = [row for row in await _rows() if row.tier != "restated"]
    assert len(after) - len(base) == len(outcome.rows)
    assert sum(row.reinforcements for row in after) - sum(r.reinforcements for r in base) >= (
        outcome.folded
    )
    assert sum(not row.isLatest for row in after) == retired


async def test_ingest_facts_hands_its_own_patchable_seams_to_the_plan(db_engine, monkeypatch):
    await _ingest(MARIA)
    seen: list[str] = []

    def force_fold(text, _vec, candidates, _existing, _ceiling):
        seen.append(text)
        return candidates[0] if candidates else None

    monkeypatch.setattr(consolidation, "_verbatim_match", force_fold)
    await _ingest(PRIYA)

    assert seen == [PRIYA]
    assert [(row.content, row.tier) for row in await _rows()] == [
        (MARIA, "semantic"),
        (PRIYA, "restated"),
    ]


async def test_row_extra_reaches_facts_and_procedures_and_never_a_fold(db_engine):
    sm = get_memory_sessionmaker()
    await _ingest(MARIA)
    await _ingest(MARIA, UNRELATED, row_extra={"sessionKind": "subagent"})
    await consolidation._ingest_procedures(
        sm,
        user_id="u1",
        procedures=["Run the migration before the deploy"],
        source_ids=[99],
        event_ts=TS,
        row_extra={"sessionKind": "subagent"},
    )

    kinds = {(row.content, row.tier): row.sessionKind for row in await _rows()}
    assert kinds[(MARIA, "semantic")] is None
    # The second claim of MARIA comes from an unknown session, so it has a row of its own.
    assert kinds[(MARIA, "restated")] == "subagent"
    assert kinds[(UNRELATED, "semantic")] == "subagent"
    assert kinds[("Run the migration before the deploy", "procedural")] == "subagent"


async def test_a_planning_failure_writes_nothing_and_returns_zero(db_engine, monkeypatch):
    from memtrunk_memory.repositories import session_memory as repo

    async def boom(_sm, **_kwargs):
        raise RuntimeError("read failed")

    await _ingest(MARIA)
    monkeypatch.setattr(repo, "nearest_semantic_facts", boom)
    before = await _count()

    assert await _ingest(PRIYA) == 0
    assert await _count() == before


async def test_a_planning_failure_propagates_when_the_caller_owns_the_transaction(
    db_engine, monkeypatch
):
    from memtrunk_memory.repositories import session_memory as repo

    async def boom(_sm, **_kwargs):
        raise RuntimeError("read failed")

    await _ingest(MARIA)
    monkeypatch.setattr(repo, "nearest_semantic_facts", boom)
    async with get_memory_sessionmaker()() as session:
        with pytest.raises(RuntimeError, match="read failed"):
            await _ingest(PRIYA, session=session)


def test_the_procedure_tier_arguments_are_one_definition():
    kwargs = procedure_ingest_kwargs(["Run the migration"])
    assert kwargs == {
        "facts": [{"text": "Run the migration", "type": "workflow"}],
        "tier": "procedural",
        "role": "procedure",
        "importance": consolidation._PROCEDURE_BASE_IMPORTANCE,
    }


async def test_the_plan_reads_only_the_stored_rows_that_a_claim_can_restate(db_engine, monkeypatch):
    from memtrunk_memory.repositories import session_memory as repo

    seen: list[Any] = []
    original = repo.get_semantic_facts

    async def spy(sm, **kwargs):
        seen.append(kwargs.get("texts"))
        return await original(sm, **kwargs)

    monkeypatch.setattr(repo, "get_semantic_facts", spy)
    await _plan(f"  {MARIA}  ", "", UNRELATED)
    assert seen == [[MARIA, UNRELATED]]
