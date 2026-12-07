"""Tests for the enrichment-backlog TTL cache (memory/ingestion/enrichment_backlog_cache.py):
hit/miss/expiry behavior, the thundering-herd guard
around concurrent cache misses, reset_for_testing() test-isolation semantics, and
correctness against real seeded data.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch

from sqlalchemy import select

from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.ingestion import enrichment_backlog_cache as cache_mod
from memtrunk_memory.shared.models import MemoryCaptureTurn
from tests.capture_support import insert_capture_turns


def _content_row(*, ts: str, user_id: str = "u1", content: str = "hello") -> dict[str, Any]:
    return {
        "ts": ts,
        "userId": user_id,
        "project": None,
        "sessionId": "s1",
        "role": "user",
        "content": content,
        "toolUses": None,
        "model": None,
        "inputTokens": None,
        "outputTokens": None,
    }


def _mem_row(*, session_content_id: int, ts: str, content: str = "hello") -> dict[str, Any]:
    return {
        "sessionContentId": session_content_id,
        "userId": "u1",
        "sessionId": "s1",
        "project": None,
        "tier": "working",
        "consolidatedAt": None,
        "ts": ts,
        "role": "user",
        "content": content,
        "embedding": None,
        "importance": None,
        "concepts": None,
        "enrichedAt": ts,
    }


async def test_enrichment_backlog_cache_hits_then_expires(db_engine, monkeypatch):
    fake_time = [0.0]
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: fake_time[0])
    spy = AsyncMock(side_effect=[3, 7])
    monkeypatch.setattr(cache_mod, "enrichment_backlog", spy)
    sm = get_memory_sessionmaker()

    assert await cache_mod.get_enrichment_backlog(sm) == 3
    assert await cache_mod.get_enrichment_backlog(sm) == 3  # cache hit, no recompute
    spy.assert_awaited_once()

    fake_time[0] += cache_mod._TTL_SECONDS + 1  # advance past TTL
    assert await cache_mod.get_enrichment_backlog(sm) == 7  # recomputed
    assert spy.await_count == 2


async def test_enrichment_backlog_cache_concurrent_miss_recomputes_once(db_engine):
    call_count = 0

    async def _slow_count(sm: object, **_eligibility: object) -> int:
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.01)
        return 5

    with patch.object(cache_mod, "enrichment_backlog", _slow_count):
        sm = get_memory_sessionmaker()
        results = await asyncio.gather(*(cache_mod.get_enrichment_backlog(sm) for _ in range(8)))

    assert results == [5] * 8
    assert call_count == 1  # thundering herd guarded — recomputed once, not 8x


async def test_enrichment_backlog_cache_reset_for_testing_forces_recompute(db_engine, monkeypatch):
    spy = AsyncMock(side_effect=[1, 2])
    monkeypatch.setattr(cache_mod, "enrichment_backlog", spy)
    sm = get_memory_sessionmaker()

    assert await cache_mod.get_enrichment_backlog(sm) == 1
    cache_mod.reset_for_testing()
    assert await cache_mod.get_enrichment_backlog(sm) == 2  # stale cache cleared, recomputed
    assert spy.await_count == 2


async def test_enrichment_backlog_cache_correct_against_seeded_data(db_session):
    """No mocking here — exercises the real stats.enrichment_backlog anti-join
    through the cache, confirming the cached value matches the underlying data. Each turn holds
    20 characters, the default content floor."""
    await insert_capture_turns(
        db_session,
        [
            _content_row(ts="2026-07-14T00:00:00.000Z", content="a1" * 10),
            _content_row(ts="2026-07-14T00:00:01.000Z", content="a2" * 10),
            _content_row(ts="2026-07-14T00:00:02.000Z", user_id="u2", content="b1" * 10),
        ],
    )
    await db_session.commit()

    enriched_id = (
        await db_session.scalars(
            select(MemoryCaptureTurn.id).where(MemoryCaptureTurn.content == "a1" * 10)
        )
    ).one()
    await insert_memories(
        db_session, [_mem_row(session_content_id=enriched_id, ts="2026-07-14T00:00:00.000Z")]
    )
    await db_session.commit()

    assert await cache_mod.get_enrichment_backlog(get_memory_sessionmaker()) == 2
