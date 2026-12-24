"""The dedup label seam: the batch that core builds and when core hands it to the hook.

Core owns the table, the purge and the hook call. A registered add-on does the writing. With
no hook registered, the ingest and the sweep build nothing and behave as before.
"""

# ruff: noqa: F811 -- the imported autouse fixture is requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import func, select

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.adjudicator import ADJUDICATOR_PROMPT_SHA256, Verdict
from memtrunk_memory.ingestion.dedup_label_hook import LabelRun, claim_for, emit_dedup_labels
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.dedup_label_batch import DedupLabelBatch, LabelClaim
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import MemoryDedupLabel
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.dedup_sweep_support import (  # noqa: F401 (the fixture is autouse)
    DEPLOY_DEVELOP,
    DEPLOY_MAIN,
    LATER_TS,
    MARIA,
    PRIYA,
    TS,
    USER,
    fake_providers,
    rows,
    script,
    seed,
    seed_two_pairs,
    settings,
    sweep,
    verdict_per_pair,
)


class _Sink:
    """A hook that records each batch and stores one label row per claim and candidate."""

    def __init__(self, *, fail: bool = False) -> None:
        self.batches: list[DedupLabelBatch] = []
        self.fail = fail

    async def __call__(self, session: Any, batch: DedupLabelBatch) -> None:
        self.batches.append(batch)
        for claim in batch.claims:
            for rank, candidate in enumerate(claim.candidates, start=1):
                session.add(
                    MemoryDedupLabel(
                        userId=batch.user_id,
                        project=claim.project,
                        sessionId=batch.session_id,
                        runId=batch.run_id,
                        createdAt=batch.created_at,
                        sourcePath=batch.source_path,
                        dryRun=batch.dry_run,
                        incomingMemoryId=claim.incoming_memory_id,
                        claimHash=f"h{rank}",
                        claimChars=len(claim.text),
                        existingMemoryId=candidate.memory_id,
                        candidateRank=rank,
                        candidateCount=len(claim.candidates),
                        named=candidate.ref == claim.ref,
                        decision=claim.decision,
                        outcome=claim.outcome,
                        applied=claim.applied,
                        judgeModel=claim.judge_model or "",
                        promptHash=claim.prompt_hash or "",
                    )
                )
        await session.flush()
        if self.fail:
            raise RuntimeError("label store down")


def _register(monkeypatch: pytest.MonkeyPatch, sink: _Sink | None) -> None:
    hooks = [] if sink is None else [MemoryExtension(dedup_labels=sink)]
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", hooks)


async def _label_count() -> int:
    async with get_memory_sessionmaker()() as session:
        return await session.scalar(select(func.count()).select_from(MemoryDedupLabel)) or 0


async def _ingest_shared(
    facts: list[dict[str, Any]], *, procedures: list[str] | None = None, session_id: str = "s-1"
) -> None:
    sm = get_memory_sessionmaker()
    async with sm() as session:
        if procedures is None:
            await consolidation.ingest_facts(
                sm,
                user_id=USER,
                facts=facts,
                source_ids=[7],
                event_ts=LATER_TS,
                session=session,
                source_session_id=session_id,
            )
        else:
            await consolidation._ingest_procedures(
                sm,
                user_id=USER,
                procedures=procedures,
                source_ids=[7],
                event_ts=LATER_TS,
                session=session,
                source_session_id=session_id,
            )
        await session.commit()


def _verdict(**changes: Any) -> Verdict:
    base: dict[str, Any] = {
        "decision": "DUPLICATE",
        "ref": 2,
        "confidence": 0.97,
        "outcome": "adjudicated_duplicate",
        "raw_decision": "DUPLICATE",
        "bar_used": 0.9,
        "gate": None,
        "judge_model": "fake-model",
        "prompt_hash": ADJUDICATOR_PROMPT_SHA256,
        "raw_ref": 2,
    }
    return Verdict(**(base | changes))


def _claim(verdict: Verdict, candidates: dict[int, dict[str, Any]]) -> LabelClaim | None:
    return claim_for(
        text="claim text",
        project="/p",
        tier="semantic",
        knowledge_type="fact",
        incoming_memory_id=None,
        applied="folded",
        candidates=candidates,
        verdict=verdict,
    )


def test_a_verdict_with_no_model_answer_yields_no_claim() -> None:
    assert _claim(_verdict(raw_decision=None), {1: {"id": 5}}) is None


def test_the_claim_copies_the_verdict_and_describes_each_candidate_in_ref_order() -> None:
    candidates = {
        2: {"id": 8, "tier": "procedural", "knowledgeType": "workflow", "project": None},
        1: {
            "id": 5,
            "tier": "semantic",
            "knowledgeType": "fact",
            "project": "/p",
            "content": "twelve chars",
            "similarity": 0.91,
        },
        3: {"id": None, "content": "no id, no label"},
    }
    claim = _claim(_verdict(gate="below_bar", raw_ref=1), candidates)
    assert claim is not None
    assert [(c.ref, c.memory_id) for c in claim.candidates] == [(1, 5), (2, 8)]
    first = claim.candidates[0]
    assert (first.tier, first.knowledge_type, first.project, first.chars, first.similarity) == (
        "semantic",
        "fact",
        "/p",
        len("twelve chars"),
        0.91,
    )
    assert claim.candidates[1].chars == 0 and claim.candidates[1].similarity is None
    assert (claim.decision, claim.ref, claim.raw_decision, claim.raw_ref, claim.gate) == (
        "DUPLICATE",
        2,
        "DUPLICATE",
        1,
        "below_bar",
    )
    assert (claim.bar_used, claim.judge_model, claim.prompt_hash) == (
        0.9,
        "fake-model",
        ADJUDICATOR_PROMPT_SHA256,
    )
    assert (claim.text, claim.project, claim.applied, claim.incoming_memory_id) == (
        "claim text",
        "/p",
        "folded",
        None,
    )


async def test_the_hook_gets_the_session_and_the_batch_of_one_run(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = _Sink()
    _register(monkeypatch, sink)
    claim = _claim(_verdict(), {1: {"id": 5}, 2: {"id": 6}})
    assert claim is not None
    run = LabelRun.new()

    async with get_memory_sessionmaker()() as session:
        await emit_dedup_labels(
            session,
            run=run,
            user_id="u",
            session_id="s",
            source_path="ingest-facts",
            claims=[claim],
        )
        await session.commit()

    (batch,) = sink.batches
    assert (batch.user_id, batch.session_id, batch.source_path, batch.dry_run) == (
        "u",
        "s",
        "ingest-facts",
        False,
    )
    assert (batch.run_id, batch.created_at) == (run.run_id, run.created_at)
    assert len(run.run_id) == 32 and run.created_at.endswith(".000Z")
    assert batch.claims == (claim,)
    assert await _label_count() == 2


async def test_no_hook_or_no_claim_means_no_call(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = _Sink()
    claim = _claim(_verdict(), {1: {"id": 5}})
    assert claim is not None
    async with get_memory_sessionmaker()() as session:
        _register(monkeypatch, None)
        await emit_dedup_labels(
            session,
            run=LabelRun.new(),
            user_id="u",
            session_id=None,
            source_path="retro-sweep",
            claims=[claim],
        )
        _register(monkeypatch, sink)
        await emit_dedup_labels(
            session,
            run=LabelRun.new(),
            user_id="u",
            session_id=None,
            source_path="retro-sweep",
            claims=[],
        )
    assert sink.batches == []
    assert await _label_count() == 0


def _caller_label() -> MemoryDedupLabel:
    return MemoryDedupLabel(
        userId="u",
        runId="r",
        createdAt=TS,
        sourcePath="retro-sweep",
        claimHash="caller",
        claimChars=1,
        existingMemoryId=1,
        candidateRank=1,
        candidateCount=1,
        named=False,
        decision="DISTINCT",
        outcome="adjudicated_distinct",
        applied="reported",
        judgeModel="m",
        promptHash="p",
    )


async def test_a_failing_hook_never_raises_and_loses_only_its_own_writes(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, _Sink(fail=True))
    claim = _claim(_verdict(), {1: {"id": 5}})
    assert claim is not None
    async with get_memory_sessionmaker()() as session:
        session.add(_caller_label())
        await emit_dedup_labels(
            session,
            run=LabelRun.new(),
            user_id="u",
            session_id=None,
            source_path="retro-sweep",
            claims=[claim],
        )
        await session.commit()
    assert await _label_count() == 1


async def test_a_duplicate_verdict_at_ingest_reaches_the_hook_as_a_folded_claim(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed([MARIA])
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))

    await _ingest_shared([{"text": PRIYA, "type": "fact"}])

    (batch,) = sink.batches
    assert (batch.source_path, batch.session_id, batch.user_id) == ("ingest-facts", "s-1", USER)
    (claim,) = batch.claims
    assert (claim.applied, claim.incoming_memory_id, claim.text) == ("folded", None, PRIYA)
    assert (claim.decision, claim.raw_decision, claim.gate) == ("DUPLICATE", "DUPLICATE", None)
    assert claim.prompt_hash == ADJUDICATOR_PROMPT_SHA256
    assert claim.judge_model
    assert [c.memory_id for c in claim.candidates] == [1]
    assert await _label_count() == 1
    # The claim comes from another session than the stored fact, so it keeps a restatement.
    assert [row.tier for row in await rows(USER)] == ["semantic", "restated"]


async def test_a_distinct_verdict_stores_the_claim_and_the_hook_sees_its_new_row_id(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed([MARIA])
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    await _ingest_shared([{"text": PRIYA, "type": "fact"}])

    (claim,) = sink.batches[0].claims
    assert (claim.applied, claim.decision) == ("stored", "DISTINCT")
    assert claim.incoming_memory_id == 2
    assert [row.id for row in await rows(USER)] == [1, 2]


async def test_a_correction_marks_the_claim_superseded(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed([MARIA])
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, verdict_per_pair("CORRECTION"))

    await _ingest_shared([{"text": PRIYA, "type": "fact"}])

    (claim,) = sink.batches[0].claims
    assert (claim.applied, claim.decision, claim.incoming_memory_id) == (
        "superseded",
        "CORRECTION",
        2,
    )


async def test_procedures_label_under_their_own_source_path(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed([MARIA])
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    await _ingest_shared([], procedures=[PRIYA])

    assert [b.source_path for b in sink.batches] == ["ingest-procedures"]


async def test_an_ingest_without_a_shared_session_calls_no_hook(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed([MARIA])
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    await seed([PRIYA], event_ts=LATER_TS)

    assert sink.batches == []
    assert len(await rows(USER)) == 2


async def test_a_fail_open_batch_with_no_model_answer_calls_no_hook(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed([MARIA])
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, "not xml at all")

    await _ingest_shared([{"text": PRIYA, "type": "fact"}])

    assert sink.batches == []
    assert len(await rows(USER)) == 2


async def test_a_failing_hook_at_ingest_leaves_the_stored_rows_untouched(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed([MARIA])
    _register(monkeypatch, _Sink(fail=True))
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    await _ingest_shared([{"text": PRIYA, "type": "fact"}])

    assert len(await rows(USER)) == 2
    assert await _label_count() == 0


async def test_a_real_sweep_hands_each_cluster_to_the_hook_in_its_own_write(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings(monkeypatch)
    await seed_two_pairs()
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))

    report = await sweep()

    assert report["merged"] == 2
    assert len(sink.batches) == 2
    assert len({batch.run_id for batch in sink.batches}) == 1
    for batch in sink.batches:
        assert (batch.source_path, batch.dry_run, batch.session_id) == ("retro-sweep", False, None)
        (claim,) = batch.claims
        assert (claim.applied, claim.decision, claim.raw_decision) == (
            "folded",
            "DUPLICATE",
            "DUPLICATE",
        )
        assert claim.incoming_memory_id is not None
    assert await _label_count() == 2


async def test_a_sweep_that_names_no_fold_reports_the_claim(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings(monkeypatch)
    await seed([MARIA, DEPLOY_MAIN])
    await seed([PRIYA, DEPLOY_DEVELOP], event_ts=LATER_TS)
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    await sweep()

    assert {claim.applied for batch in sink.batches for claim in batch.claims} == {"reported"}


async def test_a_dry_run_hands_all_claims_over_once_and_changes_no_memory_row(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings(monkeypatch)
    await seed_two_pairs()
    before = [(row.id, row.isLatest, row.dedupCheckedAt) for row in await rows(USER)]
    sink = _Sink()
    _register(monkeypatch, sink)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))

    await sweep(dry_run=True)

    (batch,) = sink.batches
    assert batch.dry_run is True
    assert [claim.applied for claim in batch.claims] == ["wouldMerge", "wouldMerge"]
    assert [(row.id, row.isLatest, row.dedupCheckedAt) for row in await rows(USER)] == before
    assert await _label_count() == 2


async def test_a_failing_hook_leaves_the_sweep_fold_and_stamp_intact(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings(monkeypatch)
    await seed([MARIA])
    await seed([PRIYA], event_ts=LATER_TS)
    _register(monkeypatch, _Sink(fail=True))
    script(monkeypatch, verdict_per_pair("DUPLICATE"))

    report = await sweep()

    assert (report["merged"], report["retired"]) == (1, 1)
    assert sorted(row.isLatest for row in await rows(USER)) == [False, True]
    assert all(row.dedupCheckedAt is not None for row in await rows(USER))
    assert await _label_count() == 0


async def test_with_no_hook_the_sweep_builds_nothing_and_folds_as_before(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings(monkeypatch)
    await seed([MARIA])
    await seed([PRIYA], event_ts=LATER_TS)
    _register(monkeypatch, None)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))

    report = await sweep()

    assert report["merged"] == 1
    assert await _label_count() == 0
