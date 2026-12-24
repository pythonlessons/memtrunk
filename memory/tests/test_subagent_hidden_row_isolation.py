"""A hidden row of the subagent turn-facts stage reaches no reader that shows or counts rows.

The test writes one hidden row and one live row that share a project and a tier, and one closed
row that no stage wrote. It then runs every reader that shows rows to a user or to a prompt. The
hidden row must be absent everywhere, and the closed row of an ordinary retirement must stay
visible wherever it was visible before. The static list of readers is in
test_session_memory_reader_census.py.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select, update

from memtrunk_memory import hooks_cli
from memtrunk_memory.clients.embedder_client import (
    current_embedder_model,
    embed_documents_off_loop,
    get_embedder,
    reset_models_for_testing,
)
from memtrunk_memory.ingestion.summarizer import reset_summarizer_for_testing
from memtrunk_memory.repositories import export, stats
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.retrieval.recall import recall
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

USER = "u1"
PROJECT = "/work/zorblax"
TS = "2026-01-01T10:00:00.000Z"
HIDDEN_TEXT = "The zorblaxian flumph allocator arena is set to 48 megabytes"
LIVE_TEXT = "The quuxfrobnicator deployment runs on the blue cluster"
CLOSED_TEXT = "The old flumph arena was 16 megabytes"
SUPERSEDED_TEXT = "The previous flumph arena was 32 megabytes"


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


async def _row(text: str, **change) -> dict:
    (vector,) = await embed_documents_off_loop(get_embedder(), [text], log_prefix="isolation")
    return {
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
    } | change


@pytest.fixture
async def ids(db_engine) -> dict[str, int]:
    """Row ids by name: ``hidden``, ``live``, ``closed`` and ``superseded``.

    ``superseded`` is a live row of the stage that a later supersession closed.
    """
    rows = [
        await _row(
            HIDDEN_TEXT, isLatest=False, originClass="agent", sessionKind="subagent", sourceIds=[10]
        ),
        await _row(LIVE_TEXT, originClass="agent", sessionKind="subagent"),
        await _row(CLOSED_TEXT, isLatest=False, supersededBy=2),
        await _row(
            SUPERSEDED_TEXT,
            isLatest=False,
            supersededBy=2,
            originClass="agent",
            sessionKind="subagent",
        ),
    ]
    async with get_memory_sessionmaker()() as session:
        written = await repo.insert_memories(session, rows, current_model=current_embedder_model())
        await session.commit()
    return dict(zip(("hidden", "live", "closed", "superseded"), written, strict=True))


async def test_the_clause_separates_the_three_rows(ids):
    async with get_memory_sessionmaker()() as session:
        hidden = set(
            await session.scalars(select(SessionMemory.id).where(repo.subagent_hidden_clause(USER)))
        )
        shown = set(
            await session.scalars(select(SessionMemory.id).where(repo.not_subagent_hidden(USER)))
        )
    assert hidden == {ids["hidden"]}
    assert shown == {ids["live"], ids["closed"], ids["superseded"]}


async def test_recall_never_returns_the_hidden_row_and_its_legs_never_find_it(ids):
    pool: list[int] = []
    rows = await recall(
        get_memory_sessionmaker(), user_id=USER, query=HIDDEN_TEXT, project=PROJECT, pool_out=pool
    )
    assert ids["hidden"] not in pool
    assert ids["hidden"] not in {row["id"] for row in rows}


async def test_the_final_gate_and_the_fact_reads_skip_the_hidden_row(ids):
    sm = get_memory_sessionmaker()
    (vector,) = await embed_documents_off_loop(get_embedder(), [HIDDEN_TEXT], log_prefix="t")
    model = current_embedder_model()
    assert model is not None

    found = await repo.fetch_memories(sm, memory_ids=list(ids.values()), user_id=USER)
    assert set(found) == {ids["live"]}
    assert {row["id"] for row in await repo.get_semantic_facts(sm, user_id=USER)} == {ids["live"]}
    nearest = await repo.nearest_semantic_facts(
        sm, user_id=USER, query_vector=vector, embedding_model=model, limit=10
    )
    assert {row["id"] for row in nearest} == {ids["live"]}
    swept = await repo.unswept_derived_rows(sm, user_id=USER, embedding_model=model)
    assert {row["id"] for row in swept} == {ids["live"]}
    page = await repo.latest_derived_text_page(sm, user_id=USER, after_id=0, limit=10)
    assert {row_id for row_id, _text in page} == {ids["live"]}
    # The known facts are those of one session, so all rows of the fixture join that session.
    async with sm() as session, session.begin():
        await session.execute(update(SessionMemory).values(sessionId="s-iso", sourceIds=[]))
    top = await repo.top_known_facts(
        sm,
        user_id=USER,
        session_id="s-iso",
        project=PROJECT,
        query_vector=vector,
        embedding_model=model,
        limit=10,
    )
    assert [row["content"] for row in top] == [LIVE_TEXT]


async def test_the_overview_counts_and_the_browse_skip_the_hidden_row_and_keep_the_closed_one(ids):
    sm = get_memory_sessionmaker()
    assert await stats.tier_counts(sm, user_id=USER) == {"semantic": 3}
    assert await stats.project_counts(sm, user_id=USER) == {PROJECT: 3}
    assert await stats.knowledge_type_counts(sm, user_id=USER) == {"fact": 3}
    assert await stats.embedding_counts(sm, user_id=USER) == {"embedded": 3, "unembedded": 0}

    browsed = await stats.browse_memories(sm, user_id=USER)
    assert browsed["total"] == 3
    assert {row["id"] for row in browsed["rows"]} == {
        ids["live"],
        ids["closed"],
        ids["superseded"],
    }


async def test_the_owner_export_skips_the_hidden_row_and_keeps_the_closed_one(ids):
    async with get_memory_sessionmaker()() as session:
        count, high_water = await export.owned_extent(session, USER)
        rows, oversized = await export.owned_page(
            session, USER, after=0, high_water=high_water, remaining=10**9
        )
    assert (count, oversized) == (3, False)
    assert {row["id"] for row in rows} == {ids["live"], ids["closed"], ids["superseded"]}


async def test_the_hook_status_count_skips_the_hidden_row(ids):
    assert (await hooks_cli.store_rows(USER))["byTier"] == {"semantic": 3}


async def test_another_user_is_never_affected_by_the_marker(ids):
    async with get_memory_sessionmaker()() as session:
        written = await repo.insert_memories(
            session,
            [
                await _row(
                    HIDDEN_TEXT,
                    userId="u2",
                    isLatest=False,
                    originClass="agent",
                    sessionKind="subagent",
                )
            ],
        )
        await session.commit()
    assert (await stats.tier_counts(get_memory_sessionmaker(), user_id="u2")) == {}
    assert written
