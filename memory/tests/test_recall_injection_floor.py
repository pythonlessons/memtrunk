"""One resolved low-confidence floor drives the abstain gate, the recorded band and the fingerprint."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import Request
from sqlalchemy import select

from memtrunk_memory.injection import recall_injection
from memtrunk_memory.repositories import injection_event, recall_stat, session_memory
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import MemoryRecallStat
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.project_scope import ProjectInjectScope

STORED_FLOOR = 0.6
TOP_RELEVANCE = 0.5


async def _scored_recall(
    monkeypatch: pytest.MonkeyPatch, *, abstain: bool = False
) -> tuple[AsyncMock, str | None]:
    """Run one recall whose top relevance is 0.5 at a stored floor of 0.6."""
    m = recall_injection
    scope = m._RecallScope(
        "/repo", "/repo", ProjectInjectScope(frozenset(), frozenset()), "u", False, None, {}
    )
    knob_store._cache = {
        "memoryLowConfidenceFloor": STORED_FLOOR,
        "memoryAbstainEnabled": abstain,
    }
    knob_store._normalized_cache = None
    event = AsyncMock(return_value=1)
    rows: list[dict[str, Any]] = [{"id": 1, "tier": "episodic", "rerankScore": 0.0}]
    monkeypatch.setattr(m, "memory_injection_enabled", lambda: True)
    monkeypatch.setattr(m, "_memory_opt_in", lambda request: True)
    monkeypatch.setattr(m, "_project_memory_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(m, "_recall_scope", AsyncMock(return_value=scope))
    monkeypatch.setattr(m, "_ledger_context", lambda **kwargs: None)
    monkeypatch.setattr(m, "loop_reading_enabled", lambda: False)
    monkeypatch.setattr(m, "mechanism_note_armed", lambda: False)
    monkeypatch.setattr(m, "recall", AsyncMock(return_value=rows))
    monkeypatch.setattr(m, "effective_recall_config_fingerprint", lambda: "test")
    monkeypatch.setattr(m, "effective_injection_max_chars", lambda: 1000)
    monkeypatch.setattr(
        m,
        "build_recalled_memory_block_with_ids",
        lambda rows, now, query=None, pack_order=False: SimpleNamespace(
            text="recalled", rendered_ids=[1], rendered_chars=[4]
        ),
    )
    monkeypatch.setattr(injection_event, "record", event)
    monkeypatch.setattr(session_memory, "record_access", AsyncMock())
    monkeypatch.setattr(m.low_confidence_alert, "maybe_alert_low_confidence", AsyncMock())
    try:
        block = await m._build_recalled_memory(
            Request({"type": "http"}),
            lambda: "remember work",
            "u",
            "/repo",
            session_id="s",
            attribution_session_id="s",
        )
        await m.drain_pending_writes()
    finally:
        m._reset_state()
    return event, block


async def test_the_resolved_floor_reaches_the_recorded_summary_and_the_fingerprint(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = AsyncMock()
    monkeypatch.setattr(recall_stat, "record_summary", summary)
    event, _ = await _scored_recall(monkeypatch)
    assert summary.await_args.kwargs["low_confidence_floor"] == STORED_FLOOR
    assert event.await_args.kwargs["config_fingerprint"].endswith(f"floor={STORED_FLOOR}")


async def test_a_recall_below_the_stored_floor_records_the_low_band(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _scored_recall(monkeypatch)
    async with get_memory_sessionmaker()() as session:
        bands = await session.scalars(
            select(MemoryRecallStat.key).where(MemoryRecallStat.metric == "confidence")
        )
        assert list(bands) == ["low"]


@pytest.mark.parametrize(("abstain", "injected"), [(True, False), (False, True)])
async def test_the_same_floor_decides_the_abstain_gate(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch, abstain: bool, injected: bool
) -> None:
    _, block = await _scored_recall(monkeypatch, abstain=abstain)
    assert bool(block) is injected
