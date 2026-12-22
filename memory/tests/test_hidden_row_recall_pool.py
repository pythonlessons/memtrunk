"""Hidden rows that match a query better than every live row must not fill the recall pool.

The candidate legs fetch a limited pool before the isLatest gate. A leg that did not skip hidden
rows would fill that pool with them, the gate would drop them, and recall would return fewer live
rows than it could, or none. This probe uses more hidden rows than any pool holds.
"""

from __future__ import annotations

import pytest

from memtrunk_memory.clients.embedder_client import (
    current_embedder_model,
    embed_documents_off_loop,
    get_embedder,
    reset_models_for_testing,
)
from memtrunk_memory.ingestion.summarizer import reset_summarizer_for_testing
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.retrieval.recall import recall
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

USER = "u1"
PROJECT = "/work/pool"
TS = "2026-01-01T10:00:00.000Z"
QUERY = "zorblaxian flumph allocator arena set to 48 megabytes"
LIVE_ROWS = 30
HIDDEN_ROWS = 600


@pytest.fixture(autouse=True)
def _fake_providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    reset_summarizer_for_testing()
    yield
    reset_models_for_testing()
    reset_summarizer_for_testing()
    reset_settings_caches()


async def _rows(texts: list[str], **change) -> list[dict]:
    vectors = await embed_documents_off_loop(get_embedder(), texts, log_prefix="pool-probe")
    return [
        {
            "userId": USER,
            "sessionId": None,
            "ts": TS,
            "role": "fact",
            "tier": "semantic",
            "content": text,
            "embedding": vector,
            "importance": 0.6,
            "concepts": [],
            "enrichedAt": TS,
            "knowledgeType": "fact",
            "confidence": 0.6,
            "isLatest": True,
            "project": PROJECT,
            "sourceIds": [10],
        }
        | change
        for text, vector in zip(texts, vectors, strict=True)
    ]


async def _store(rows: list[dict]) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        ids = await repo.insert_memories(session, rows, current_model=current_embedder_model())
        await session.commit()
    return ids


async def _seed(hidden: int) -> tuple[set[int], set[int]]:
    live = await _store(
        await _rows(
            [f"The zorblaxian flumph allocator arena note number {n}" for n in range(LIVE_ROWS)]
        )
    )
    hidden_ids = await _store(
        await _rows(
            [QUERY + f" hidden copy {n}" for n in range(hidden)],
            isLatest=False,
            originClass="agent",
            sessionKind="subagent",
        )
    )
    return set(live), set(hidden_ids)


@pytest.mark.parametrize("hidden", [50, HIDDEN_ROWS])
async def test_recall_fills_k_with_live_rows_whatever_the_number_of_better_hidden_rows(
    db_engine, hidden
):
    live, hidden_ids = await _seed(hidden)
    pool: list[int] = []
    rows = await recall(
        get_memory_sessionmaker(), user_id=USER, query=QUERY, project=PROJECT, k=10, pool_out=pool
    )
    assert len(rows) == 10
    assert {row["id"] for row in rows} <= live
    assert not hidden_ids & set(pool)


async def test_the_dense_and_lexical_legs_return_no_hidden_row(db_engine):
    _live, hidden_ids = await _seed(HIDDEN_ROWS)
    sm = get_memory_sessionmaker()
    (vector,) = await embed_documents_off_loop(get_embedder(), [QUERY], log_prefix="pool-probe")
    model = current_embedder_model()
    assert model is not None
    dense = await repo.dense_search(
        sm, user_id=USER, query_vector=vector, embedding_model=model, limit=100
    )
    lexical = await repo.lexical_search(sm, user_id=USER, query=QUERY, limit=100)
    assert dense and lexical
    assert not hidden_ids & {memory_id for memory_id, _score in [*dense, *lexical]}


async def test_the_sqlite_like_fallback_skips_hidden_rows(db_engine, monkeypatch):
    monkeypatch.setattr(repo, "FTS5_AVAILABLE", False)
    live, hidden_ids = await _seed(50)
    found = await repo.lexical_search(
        get_memory_sessionmaker(), user_id=USER, query="zorblaxian flumph", limit=100
    )
    assert {memory_id for memory_id, _score in found} == live
