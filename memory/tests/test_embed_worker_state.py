"""Tests for the EmbedWorkerState repository — the AIMD
batch-size/throughput row the jobs-role enrichment tick upserts every cycle and
the web-role Memory settings page reads back."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy.exc import IntegrityError, OperationalError

from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import session_memory as session_memory_repo
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.repositories.embed_worker_state import get_state, upsert_state
from tests.capture_support import capture_turn
from tests.settings_support import reset_settings_caches


async def test_get_state_returns_none_when_worker_never_ticked(db_file):
    assert await get_state(get_memory_sessionmaker(), "embedder") is None


async def test_upsert_state_inserts_new_row_with_server_defaults_for_omitted_counters(db_file):
    sm = get_memory_sessionmaker()
    await upsert_state(
        sm,
        "embedder",
        batchSize=32,
        batchCeiling=64,
        updatedAt="2026-07-14T00:00:00.000Z",
    )

    row = await get_state(sm, "embedder")
    assert row is not None
    assert row.workerName == "embedder"
    assert row.batchSize == 32
    assert row.batchCeiling == 64
    assert row.updatedAt == "2026-07-14T00:00:00.000Z"
    # never set this tick -> server_default, not NULL/omitted
    assert row.consecutiveUnavailable == 0
    assert row.cleanStreak == 0
    assert row.lastFailureKind is None
    assert row.lastOkAt is None


async def test_upsert_state_partial_update_preserves_omitted_columns(db_file):
    """A later clean tick that only reports batchSize/cleanStreak/lastOkAt must
    NOT clear the most-recent-failure record — it persists until the NEXT
    failing tick overwrites it (mirrors EmbedderHealth.lastError /
    ConsolidationJob.lastError's persist-until-overwritten convention)."""
    sm = get_memory_sessionmaker()
    await upsert_state(
        sm,
        "embedder",
        batchSize=16,
        batchCeiling=64,
        lastFailureKind="unavailable",
        lastFailureType="ConnectError",
        lastFailureAt="2026-07-14T00:00:00.000Z",
        consecutiveUnavailable=1,
        updatedAt="2026-07-14T00:00:00.000Z",
    )

    await upsert_state(
        sm,
        "embedder",
        batchSize=17,
        cleanStreak=1,
        lastOkAt="2026-07-14T00:05:00.000Z",
        updatedAt="2026-07-14T00:05:00.000Z",
    )

    row = await get_state(sm, "embedder")
    assert row is not None
    assert row.batchSize == 17
    assert row.cleanStreak == 1
    assert row.lastOkAt == "2026-07-14T00:05:00.000Z"
    # untouched by the second (clean) upsert
    assert row.batchCeiling == 64
    assert row.lastFailureKind == "unavailable"
    assert row.lastFailureType == "ConnectError"
    assert row.lastFailureAt == "2026-07-14T00:00:00.000Z"
    assert row.consecutiveUnavailable == 1


async def test_upsert_state_two_workers_do_not_collide(db_file):
    sm = get_memory_sessionmaker()
    await upsert_state(sm, "embedder", batchSize=8, updatedAt="2026-07-14T00:00:00.000Z")
    await upsert_state(sm, "reranker", batchSize=4, updatedAt="2026-07-14T00:00:00.000Z")

    embedder = await get_state(sm, "embedder")
    reranker = await get_state(sm, "reranker")
    assert embedder is not None
    assert reranker is not None
    assert embedder.batchSize == 8
    assert reranker.batchSize == 4


async def _enrich_one_new_turn(index: int) -> int:
    sm = get_memory_sessionmaker()
    async with sm() as session, session.begin():
        session.add(
            capture_turn(
                ts=f"2026-07-01T00:00:{index:02d}.000Z",
                userId="u1",
                sessionId="s1",
                role="user",
                content=f"Turn {index} about the zorblaxian flumph allocator in detail.",
                project="/work/p",
            )
        )
    return await enrichment.enrich_batch(sm)


async def test_enrich_batch_without_embedder_keeps_batch_size(
    db_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_ENRICHMENT_BATCH_SIZE", "8")
    reset_settings_caches()
    for index in range(3):
        assert await _enrich_one_new_turn(index) == 1
    assert await enrichment._current_batch_size(get_memory_sessionmaker()) == 8


async def test_enrich_batch_halves_the_batch_size_after_a_failed_embed_call(
    db_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unavailable(_embedder: Any, texts: list[str], **_kwargs: Any) -> Any:
        return [None] * len(texts), "unavailable", "ConnectError"

    monkeypatch.setenv("MEMORY_ENRICHMENT_BATCH_SIZE", "8")
    monkeypatch.setattr(enrichment, "get_embedder", lambda: object())
    monkeypatch.setattr(enrichment, "embed_documents_classified", unavailable)
    reset_settings_caches()
    assert await _enrich_one_new_turn(0) == 1
    assert await enrichment._current_batch_size(get_memory_sessionmaker()) == 4
    assert await _enrich_one_new_turn(1) == 1
    assert await enrichment._current_batch_size(get_memory_sessionmaker()) == 2


async def test_a_failed_batch_write_logs_one_line_without_the_turn_text(
    db_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def conflict(*_args: Any, **_kwargs: Any) -> list[int]:
        raise IntegrityError(
            "INSERT INTO session_memory", {"content": "secret turn"}, Exception("UNIQUE failed")
        )

    warnings: list[str] = []
    monkeypatch.setattr(session_memory_repo, "insert_memories", conflict)
    monkeypatch.setattr(enrichment.logger, "warn", warnings.append)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    reset_settings_caches()
    assert await _enrich_one_new_turn(0) == 0
    assert len(warnings) == 1
    assert "\n" not in warnings[0] and "secret turn" not in warnings[0]
    assert "UNIQUE failed" in warnings[0]


async def test_a_lost_insert_race_is_not_a_warning(
    db_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def conflict(*_args: Any, **_kwargs: Any) -> list[int]:
        raise IntegrityError(
            "INSERT INTO session_memory",
            {},
            Exception("UNIQUE constraint failed: session_memory.sessionContentId"),
        )

    warnings: list[str] = []
    monkeypatch.setattr(session_memory_repo, "insert_memories", conflict)
    monkeypatch.setattr(enrichment.logger, "warn", warnings.append)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    reset_settings_caches()
    assert await _enrich_one_new_turn(0) == 0
    assert warnings == []


async def test_enrich_batch_without_embedder_still_records_the_failure(
    db_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    reset_settings_caches()
    assert await _enrich_one_new_turn(0) == 1
    assert enrichment._batch_last_failure_kind == "unavailable"
    assert enrichment._batch_consecutive_unavailable == 1


async def test_a_failed_selection_logs_one_line_without_the_turn_text(
    db_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing(*_args: Any, **_kwargs: Any) -> list[Any]:
        raise OperationalError(
            "SELECT 1", {"content": "secret turn"}, Exception("database is locked")
        )

    warnings: list[str] = []
    monkeypatch.setattr(session_memory_repo, "get_unenriched", failing)
    monkeypatch.setattr(enrichment.logger, "warn", warnings.append)
    assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 0
    assert len(warnings) == 1
    assert "\n" not in warnings[0] and "secret turn" not in warnings[0]
