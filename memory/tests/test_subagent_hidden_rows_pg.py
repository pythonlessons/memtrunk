"""Live-PostgreSQL proof of the hidden-row marker, its safe negation and the run ledger insert.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). SQLite tests cannot show how PostgreSQL evaluates
``NOT (marker)`` over a NULL ``originClass``, nor the ``ON CONFLICT`` rowcount of the ledger.
Every test seeds its own rows under a fresh random owner and deletes them afterwards.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select

from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.repositories import subagent_turn_fact_run as ledger
from memtrunk_memory.shared.models import MemoryConcept, SessionMemory, SubagentTurnFactRun
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_migration_revisions_pg import _execute, _migrate, _url

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

TS = "2026-01-01T00:00:00Z"


@pytest.fixture(scope="module")
def migrated_url() -> Iterator[str]:
    name = f"mthidden_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def pg_sessionmaker(monkeypatch, migrated_url):
    monkeypatch.setenv("MEMORY_DATABASE_URL", migrated_url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", migrated_url)
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    yield db_engine.get_memory_sessionmaker()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    get_memory_settings.cache_clear()


@pytest_asyncio.fixture
async def owner(pg_sessionmaker):
    name = f"test-hidden-{uuid.uuid4().hex}"
    yield name
    async with pg_sessionmaker() as session:
        await session.execute(delete(MemoryConcept).where(MemoryConcept.userId == name))
        await session.execute(delete(SessionMemory).where(SessionMemory.userId == name))
        await session.execute(delete(SubagentTurnFactRun).where(SubagentTurnFactRun.userId == name))
        await session.commit()


def _row(owner: str, content: str, **change: Any) -> SessionMemory:
    return SessionMemory(
        **{
            "userId": owner,
            "ts": TS,
            "role": "fact",
            "tier": "semantic",
            "content": content,
            "enrichedAt": TS,
        }
        | change
    )


async def test_the_safe_negation_keeps_a_closed_row_with_null_markers(pg_sessionmaker, owner):
    marker = {"originClass": "agent", "sessionKind": "subagent", "isLatest": False}
    hidden = _row(owner, "hidden", **marker)
    plain_closed = _row(owner, "plain closed", isLatest=False)
    half_marked = _row(owner, "half marked", isLatest=False, originClass="agent")
    live = _row(owner, "live")
    async with pg_sessionmaker() as session:
        session.add_all([hidden, plain_closed, half_marked, live])
        await session.commit()
        shown = set(
            await session.scalars(
                select(SessionMemory.content).where(
                    SessionMemory.userId == owner, repo.not_subagent_hidden(owner)
                )
            )
        )
        naive = set(
            await session.scalars(
                select(SessionMemory.content).where(
                    SessionMemory.userId == owner, ~repo.subagent_hidden_clause(owner)
                )
            )
        )
        marked = set(
            await session.scalars(
                select(SessionMemory.content).where(repo.subagent_hidden_clause(owner))
            )
        )
    assert marked == {"hidden"}
    assert shown == {"plain closed", "half marked", "live"}
    assert naive < shown, "the plain negation drops closed rows with a NULL marker column"


async def test_the_delete_removes_marked_rows_and_their_concepts_only(pg_sessionmaker, owner):
    async with pg_sessionmaker() as session:
        hidden = _row(owner, "hidden", originClass="agent", sessionKind="subagent", isLatest=False)
        live = _row(owner, "live")
        session.add_all([hidden, live])
        await session.flush()
        session.add_all(
            [
                MemoryConcept(memoryId=hidden.id, userId=owner, concept="c"),
                MemoryConcept(memoryId=live.id, userId=owner, concept="c"),
            ]
        )
        await session.commit()
        ids = [hidden.id, live.id]
        assert await repo.delete_subagent_hidden_rows(session, user_id=owner, ids=ids) == 1
        await session.commit()
        assert set(await session.scalars(select(MemoryConcept.memoryId))) >= {live.id}
        assert hidden.id not in set(await session.scalars(select(MemoryConcept.memoryId)))
        assert await repo.existing_assistant_turn_ids(session, user_id=owner, ids=ids) == set()


async def test_the_ledger_insert_reports_a_duplicate_on_postgresql(pg_sessionmaker, owner):
    run = {"userId": owner, "reportId": 910_001, "mode": "shadow", "arm": "shadow", "status": "ok"}
    async with pg_sessionmaker() as session:
        assert await ledger.insert_run(session, run) is True
        assert await ledger.insert_run(session, run) is False
        await session.commit()
        assert await ledger.run_exists(session, owner, 910_001, "shadow")
        assert await ledger.cost_stats(session, owner, "shadow") == (1, 0.0)
        assert await ledger.delete_hidden_runs(session, owner, [910_001]) == 1
        await session.commit()


async def test_the_stage_runs_end_to_end_on_postgresql(pg_sessionmaker, owner, monkeypatch):
    """The fence, the planned dedup reads, the hidden insert and the ledger on a live server."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from memtrunk_memory.clients.embedder_client import reset_models_for_testing
    from memtrunk_memory.ingestion import subagent_turn_facts as stage
    from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
    from memtrunk_memory.shared import knob_store
    from memtrunk_memory.shared.models import MemoryAttemptFence
    from tests.settings_support import reset_settings_caches

    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    consent = "2026-10-01T00:00:00.000Z"
    monkeypatch.setattr(stage.report_repository, "enrollment", AsyncMock(return_value=consent))
    knob_store._cache = {
        "memorySubagentTurnFactsMode": "shadow",
        "memorySubagentTurnFactsUserIds": [owner],
    }
    knob_store._normalized_cache = None
    fact = "The memory service keeps its own database so that its schema history stays separate."
    reply = (
        "<digest><title>t</title><summary>s</summary>"
        f'<fact type="architecture" confidence="0.8">{fact}</fact></digest>'
    )
    async with pg_sessionmaker() as session:
        turn = _row(owner, "An assistant turn about the memory service.", role="assistant")
        turn.tier = "working"
        session.add(turn)
        await session.commit()
        turn_id = turn.id

    async def eligible() -> bool:
        return True

    job = stage.TurnFactsJob(
        user_id=owner,
        project="/w/pg",
        session_id="s",
        agent_id="a",
        report_id=910_002,
        turn_ids=[turn_id],
        ts=TS,
        consent=consent,
        model="claude-haiku-4-5",
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )
    summarizer = SimpleNamespace(complete_single_attempt=AsyncMock(return_value=reply))
    try:
        status = await stage.run_subagent_turn_facts(
            pg_sessionmaker, job, summarizer=summarizer, eligible=eligible, limiter=RateLimiter()
        )
        assert status == "written"
        async with pg_sessionmaker() as session:
            hidden = list(
                await session.scalars(
                    select(SessionMemory).where(
                        SessionMemory.userId == owner, repo.subagent_hidden_clause(owner)
                    )
                )
            )
            assert [(row.content, row.sourceIds) for row in hidden] == [(fact, [910_002])]
            assert await ledger.run_exists(session, owner, 910_002, "shadow")
        again = await stage.run_subagent_turn_facts(
            pg_sessionmaker, job, summarizer=summarizer, eligible=eligible, limiter=RateLimiter()
        )
        assert again == "done"
        summarizer.complete_single_attempt.assert_awaited_once()
    finally:
        knob_store._cache = None
        knob_store._normalized_cache = None
        async with pg_sessionmaker() as session:
            await session.execute(
                delete(MemoryAttemptFence).where(MemoryAttemptFence.userId == owner)
            )
            await session.commit()
