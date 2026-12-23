from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from memtrunk_memory.shared.settings import get_memory_settings
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.retrieval.agent_recall import NO_AGENT_ROWS
from memtrunk_memory.retrieval.candidate_scorer import FakeCandidateScorer

NOW = "2026-09-30T12:00:00Z"


def rows():
    return [
        {
            "id": i,
            "sessionId": str(i),
            "ts": NOW,
            "role": "user",
            "content": "private",
            "tier": "episodic",
            "score": float(4 - i),
        }
        for i in (1, 2, 3)
    ]


def finalize(items, **kwargs):
    return recall_mod._finalize_recall(
        items, k=3, now=NOW, recency_weight=0, max_per_session=0, question_type=None, **kwargs
    )


def test_scorer_can_promote_within_finalize_input_when_target_exceeds_k():
    candidates = rows() + [dict(rows()[-1], id=4, sessionId="4", score=0.0)]
    result = recall_mod._finalize_recall(
        candidates,
        k=2,
        now=NOW,
        recency_weight=0,
        max_per_session=0,
        question_type=None,
        candidate_scorer=FakeCandidateScorer(),
    )
    assert [row["id"] for row in result] == [4, 3]
    assert {row["id"] for row in result} <= {row["id"] for row in candidates}


def test_scorer_respects_per_session_cap():
    candidates = [dict(row, sessionId="shared" if row["id"] > 1 else "other") for row in rows()]
    result = recall_mod._finalize_recall(
        candidates,
        k=3,
        now=NOW,
        recency_weight=0,
        max_per_session=1,
        question_type=None,
        candidate_scorer=FakeCandidateScorer(),
    )
    assert [row["id"] for row in result] == [3, 1]
    assert len({row["sessionId"] for row in result}) == len(result)


def test_scorer_is_reorder_only_at_default_shape():
    baseline = finalize(rows())
    result = finalize(rows(), candidate_scorer=FakeCandidateScorer())
    assert len(result) == len(baseline) == 3
    assert {row["id"] for row in result} == {row["id"] for row in baseline}


def test_fake_scorer_slot_reorders_after_gates():
    baseline = finalize(rows())
    scored = finalize(rows(), candidate_scorer=FakeCandidateScorer())
    assert [row["id"] for row in scored] == list(reversed([row["id"] for row in baseline]))
    assert {row["id"] for row in scored} == {row["id"] for row in baseline}
    assert {row["id"]: row["score"] for row in scored} == {
        row["id"]: row["score"] for row in baseline
    }


def test_fingerprint_byte_identical_at_default(monkeypatch):
    monkeypatch.setattr(get_memory_settings(), "memory_candidate_scorer_provider", "none")
    baseline = recall_mod.effective_recall_config_fingerprint()
    assert ";scorer=" not in baseline
    monkeypatch.setattr(get_memory_settings(), "memory_candidate_scorer_provider", "fake")
    assert recall_mod.effective_recall_config_fingerprint() == baseline + ";scorer=fake"


@pytest.mark.asyncio
async def test_recall_rows_identical_with_features_out(monkeypatch):
    monkeypatch.setattr(
        recall_mod,
        "_recall_candidates",
        AsyncMock(
            side_effect=lambda *args, **kwargs: [
                dict(row, rerank_score=0.7) for row in deepcopy(rows())
            ]
        ),
    )
    monkeypatch.setattr(recall_mod, "effective_session_vote", lambda: False)
    monkeypatch.setattr(recall_mod, "effective_temporal_k_boost", lambda: 0)
    baseline = await recall_mod.recall(None, user_id="u1", query="hello", now=NOW)
    features = {}
    captured = await recall_mod.recall(
        None, user_id="u1", query="hello", now=NOW, features_out=features
    )
    assert captured == baseline
    assert captured
    assert set(features) == {1, 2, 3}
    assert all("importance" in feature for feature in features.values())


@pytest.mark.asyncio
async def test_scorer_never_revives_suppressed_rows(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(recall_mod, "_recall_candidates", AsyncMock(return_value=rows()))
    monkeypatch.setattr(recall_mod, "effective_session_vote", lambda: False)
    monkeypatch.setattr(recall_mod, "effective_temporal_k_boost", lambda: 0)
    seen = []

    class Scorer(FakeCandidateScorer):
        def score(self, items, features_by_id, *, question_type):
            seen.extend(row["id"] for row in items)
            return super().score(items, features_by_id, question_type=question_type)

    monkeypatch.setattr(recall_mod, "get_candidate_scorer", Scorer)
    result = await recall_mod.recall(
        None,
        user_id="u1",
        query="hello",
        now=NOW,
        suppress_scope=SimpleNamespace(is_suppressed=lambda item_id: item_id == 2),
    )
    assert set(seen) == {1, 3}
    assert {row["id"] for row in result} <= {1, 3}


@pytest.mark.parametrize(
    "scores", [[], [0.0], [float("nan"), 2, 3], [1, float("inf"), 3], [1, 2, -float("inf")]]
)
def test_scorer_cardinality_failure_preserves_default_order(scores):
    class Scorer:
        def score(self, items, features_by_id, *, question_type):
            return scores

    assert finalize(rows(), candidate_scorer=Scorer()) == finalize(rows())


async def run_summary_writer(
    *, captured_rows=None, captured_pool=None, captured_features=None, provider=None
):
    import ast
    import inspect
    from types import SimpleNamespace
    from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
    from memtrunk_memory.injection import recall_injection
    from memtrunk_memory.injection.inblock_dedup_step import InblockDedupResult
    from memtrunk_memory.injection.subagent_recall import NO_SUBAGENT
    from memtrunk_memory.shared.selection import NoSelection, RecallContext

    tree = ast.parse(inspect.getsource(recall_injection))
    persist = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_persist_recall_summary"
    )
    # Execute the production closure body with fixed request state and real persistence.
    namespace = dict(vars(recall_injection))
    captured = rows() if captured_rows is None else captured_rows
    pool = [1, 2, 3] if captured_pool is None else captured_pool
    ctx = RecallContext(
        rows=captured,
        pool_ids=pool,
        features_by_id={} if captured_features is None else captured_features,
        user_id="u1",
        session_id="attr-1",
        query_text="private query",
        raw_query="private query",
        question_type=None,
        request_now=NOW,
        effective_project=None,
        scoped_project=None,
    )
    namespace.update(
        rows=captured,
        pool_ids=pool,
        provider=provider or NoSelection(),
        ctx=ctx,
        plan=None,
        request_now=NOW,
        effective_project=None,
        query_text="private query",
        raw_query="private query",
        question_type=None,
        user_id="u1",
        top_relevance=None,
        outcome="injected",
        refused=False,
        low_confidence_floor=0.5,
        attribution_session_id=None,
        snapshot=None,
        experiment=None,
        inblock=InblockDedupResult(captured, None),
        agent_id=None,
        parent_agent_id=None,
        subagent_recall=NO_SUBAGENT,
        block="private",
        result_ids=[1, 2, 3] if captured_rows is None else [row["id"] for row in captured_rows],
        rendered_ids=[1, 2, 3] if captured_rows is None else [row["id"] for row in captured_rows],
        rendered_chars=[7, 7, 7]
        if captured_rows is None
        else [len(row["content"]) for row in captured_rows],
        get_memory_sessionmaker=get_memory_sessionmaker,
        server_settings=lambda: {},
        effective_recall_config_fingerprint=lambda: "default",
        scope=SimpleNamespace(agent_policy=NO_AGENT_ROWS),
        effective_injection_max_chars=lambda: 8000,
        now_iso=lambda: NOW,
        get_request_id=lambda: None,
        low_confidence_alert=SimpleNamespace(maybe_alert_low_confidence=AsyncMock()),
    )
    exec(
        compile(
            ast.Module(body=[persist], type_ignores=[]), inspect.getfile(recall_injection), "exec"
        ),
        namespace,
    )
    await namespace["_persist_recall_summary"]()
    from sqlalchemy import select
    from memtrunk_memory.shared.models import MemoryInjectionEvent

    async with get_memory_sessionmaker()() as db:
        return (await db.scalars(select(MemoryInjectionEvent))).one()


class SnapshotProvider:
    def __init__(self, snapshot=None, *, error=None):
        self.value, self.error, self.calls = snapshot, error, 0

    def snapshot(self, ctx):
        self.calls += 1
        if self.error:
            raise self.error
        return self.value


@pytest.mark.asyncio
async def test_snapshot_failure_keeps_event(db_engine):
    provider = SnapshotProvider(error=RuntimeError("snapshot unavailable"))
    event = await run_summary_writer(provider=provider)
    assert provider.calls == 1
    assert event.candidateFeatures is None
    assert event.candidateIds == [1, 2, 3]


@pytest.mark.asyncio
async def test_event_stores_the_providers_snapshot(db_engine):
    provider = SnapshotProvider({"v": 1, "cand": {"tier": ["a", "b", "c"]}})
    event = await run_summary_writer(provider=provider)
    assert provider.calls == 1
    assert event.candidateFeatures == {"v": 1, "cand": {"tier": ["a", "b", "c"]}}
    assert event.candidateIds == [1, 2, 3]


@pytest.mark.asyncio
async def test_no_provider_leaves_candidate_features_null(db_engine):
    event = await run_summary_writer()
    assert event.candidateFeatures is None
    assert event.candidateIds == [1, 2, 3]


@pytest.mark.asyncio
async def test_event_row_candidate_features_round_trip(db_engine):
    import json
    from sqlalchemy import select
    from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
    from memtrunk_memory.shared.models import MemoryInjectionEvent
    from memtrunk_memory.repositories.injection_event import record

    snapshot = {"v": 1, "cand": {"tier": ["episodic", "episodic", "knowledge"]}}
    async with get_memory_sessionmaker()() as db:
        await record(
            db,
            ts=NOW,
            correlation_id=None,
            user_id="u1",
            session_id=None,
            agent_id=None,
            parent_agent_id=None,
            project=None,
            outcome="injected",
            top_relevance=None,
            row_count=3,
            injected_chars=0,
            candidate_ids=[1, 2, 3],
            candidate_scores=[],
            candidate_dense_scores=[],
            rendered_ids=[],
            rendered_chars=[],
            pool_ids=[1, 2, 3],
            config_fingerprint=None,
            candidate_features=snapshot,
        )
        await db.commit()
        event = (await db.scalars(select(MemoryInjectionEvent))).one()
        assert event.candidateFeatures == snapshot
        assert "private" not in json.dumps(event.candidateFeatures)
