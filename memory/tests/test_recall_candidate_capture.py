from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.retrieval import recall as recall_mod

NOW = "2026-09-30T12:00:00Z"


def _mem_row(
    *, session_content_id: int, ts: str, user_id: str = "u1", content: str = "hello world"
) -> dict[str, Any]:
    return {
        "sessionContentId": session_content_id,
        "userId": user_id,
        "sessionId": "s1",
        "ts": ts,
        "role": "user",
        "content": content,
        "embedding": None,
        "importance": None,
        "concepts": None,
        "enrichedAt": "2026-07-11T00:00:00.000Z",
    }


@pytest.fixture(autouse=True)
def providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    monkeypatch.setattr(recall_mod, "effective_session_vote", lambda: False)
    monkeypatch.setattr(recall_mod, "effective_temporal_k_boost", lambda: 0)
    yield
    reset_models_for_testing()
    reset_settings_caches()


async def seed(db_session):
    rows = [
        dict(
            _mem_row(session_content_id=i, ts=NOW, content=content),
            project="p",
            sessionId=str(i),
            tier="episodic",
        )
        for i, content in enumerate(("postgres storage", "postgres storage proxy", "storage"), 1)
    ]
    await insert_memories(db_session, rows)
    await db_session.commit()


async def capture(monkeypatch):
    legs = {}
    for name in ("lexical_search", "dense_search", "concept_search"):
        original = getattr(recall_mod, name)

        async def wrapped(*args, _original=original, _name=name, **kwargs):
            hits = await _original(*args, **kwargs)
            legs[_name] = hits
            return hits

        monkeypatch.setattr(recall_mod, name, wrapped)
    features, pool = {}, []
    result = await recall_mod.recall(
        get_memory_sessionmaker(),
        user_id="u1",
        query="postgres storage",
        project="p",
        now=NOW,
        features_out=features,
        pool_out=pool,
        max_per_session=0,
    )
    return result, features, pool, legs


async def test_real_retrieval_capture_identity_and_leg_ranks(db_session, monkeypatch):
    await seed(db_session)
    monkeypatch.setattr(recall_mod, "dense_search", AsyncMock(return_value=[(3, 0.9), (1, 0.7)]))
    monkeypatch.setattr(recall_mod, "concept_search", AsyncMock(return_value=[(2, 1.0), (3, 0.5)]))
    baseline = await recall_mod.recall(
        get_memory_sessionmaker(),
        user_id="u1",
        query="postgres storage",
        project="p",
        now=NOW,
        max_per_session=0,
    )
    result, features, pool, legs = await capture(monkeypatch)
    assert result == baseline
    assert result and pool
    for leg in ("lexical", "dense", "concept"):
        assert legs[f"{leg}_search"]
        for rank, (item_id, score) in enumerate(legs[f"{leg}_search"], 1):
            assert item_id in pool
            assert features[item_id][f"{leg}Rank"] == rank
            if leg != "concept":
                assert features[item_id][f"{leg}Score"] == score
    assert all("fusedScore" in features[item_id] for item_id in pool)


async def test_persist_capture_after_own_session_drop_and_real_joins(db_session, monkeypatch):
    corpus = [
        dict(
            _mem_row(session_content_id=i, ts=NOW, content=content),
            project="p",
            sessionId=sid,
            tier="episodic",
            importance=0.8,
        )
        for i, content, sid in (
            (1, "postgres storage", "own"),
            (2, "postgres storage", "episode"),
            (3, "postgres storage", "episode"),
            (4, "unrelated voted turn", "episode"),
            (5, "unrelated temporal turn", "temporal"),
        )
    ]
    await insert_memories(db_session, corpus)
    await db_session.commit()
    monkeypatch.setattr(recall_mod, "get_embedder", lambda: None)
    monkeypatch.setattr(recall_mod, "effective_session_vote", lambda: True)
    monkeypatch.setattr(recall_mod, "effective_session_vote_min", lambda: 2)
    monkeypatch.setattr(recall_mod, "effective_session_vote_extra", lambda: 10)
    monkeypatch.setattr(recall_mod, "effective_temporal_k_boost", lambda: 10)
    features, pool = {}, []
    result = await recall_mod.recall(
        get_memory_sessionmaker(),
        user_id="u1",
        project="p",
        now=NOW,
        query="postgres storage today",
        max_per_session=0,
        exclude_session_id="own",
        features_out=features,
        pool_out=pool,
    )
    assert result
    assert all(row["sessionId"] != "own" for row in result)
    assert any(row.get("sessionVote") for row in result)
    assert any(row.get("temporalBoost") for row in result)


async def test_dropped_top_candidate_keeps_original_rerank_rank(db_session, monkeypatch):
    await seed(db_session)
    result, features, _, _ = await capture(monkeypatch)
    first = min(features, key=lambda item_id: features[item_id].get("rerankRank", 1000))
    survivor = next(
        item_id for item_id, values in features.items() if values.get("rerankRank") == 2
    )
    filtered_features = {}
    filtered = await recall_mod.recall(
        get_memory_sessionmaker(),
        user_id="u1",
        query="postgres storage",
        project="p",
        now=NOW,
        features_out=filtered_features,
        suppress_scope=SimpleNamespace(is_suppressed=lambda item_id: item_id == first),
        max_per_session=0,
    )
    assert first not in {row["id"] for row in filtered}
    assert survivor in {row["id"] for row in filtered}
    assert filtered_features[survivor]["rerankRank"] == 2
