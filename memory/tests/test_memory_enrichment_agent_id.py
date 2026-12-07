"""Enrichment copies the agent id of a capture turn onto its ``session_memory`` row."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.capture_support import insert_capture_turns
from tests.settings_support import reset_settings_caches


@pytest.fixture(autouse=True)
def _fake_providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", "0")
    reset_settings_caches()
    reset_models_for_testing()
    enrichment._reset_batch_state_for_testing()
    yield
    enrichment._reset_batch_state_for_testing()
    reset_models_for_testing()
    reset_settings_caches()


def _turn(content: str, **fields: Any) -> dict[str, Any]:
    return {
        "ts": "2026-01-01T00:00:00.000Z",
        "userId": "u1",
        "sessionId": "s1",
        "role": "user",
        "content": content,
        **fields,
    }


async def _agent_ids(session) -> dict[str, str | None]:
    rows = await session.execute(select(SessionMemory.content, SessionMemory.agentId))
    return {content: agent_id for content, agent_id in rows.all()}


async def test_a_capture_turn_with_an_agent_id_yields_a_row_with_that_agent_id(db_session):
    await insert_capture_turns(db_session, [_turn("from a subagent", agentId="agent-x")])
    await db_session.commit()

    assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 1

    assert await _agent_ids(db_session) == {"from a subagent": "agent-x"}


async def test_a_capture_turn_without_an_agent_id_yields_a_row_with_a_null_agent_id(db_session):
    await insert_capture_turns(db_session, [_turn("from the root")])
    await db_session.commit()

    assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 1

    assert await _agent_ids(db_session) == {"from the root": None}


async def test_one_batch_keeps_each_turn_with_its_own_agent_id(db_session):
    await insert_capture_turns(
        db_session,
        [
            _turn("root", ts="2026-01-01T00:00:00.000Z"),
            _turn("child a", ts="2026-01-01T00:00:01.000Z", agentId="agent-a"),
            _turn("child b", ts="2026-01-01T00:00:02.000Z", agentId="agent-b"),
        ],
    )
    await db_session.commit()

    assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 3

    assert await _agent_ids(db_session) == {
        "root": None,
        "child a": "agent-a",
        "child b": "agent-b",
    }
