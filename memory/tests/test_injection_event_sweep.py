"""The injection-event sweep runs the recall-query prune, then the event prune, and nothing else.
A fault in the first step is logged and never skips the second."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from memtrunk_memory import service_workers
from memtrunk_memory.repositories import injection_event
from memtrunk_memory.shared import knob_store


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    async def prune_recall_queries(keep: Any = None) -> None:
        calls.append("recall_queries")

    async def delete_old(*_args: Any, **_kwargs: Any) -> int:
        calls.append("events")
        return 0

    monkeypatch.setattr(knob_store, "reload", AsyncMock())
    # A loaded cache with no stored keys: the event prune skips while the cache is cold.
    monkeypatch.setattr(knob_store, "_cache", {})
    monkeypatch.setattr(service_workers, "_prune_recall_queries", prune_recall_queries)
    monkeypatch.setattr(injection_event, "delete_old", delete_old)
    return calls


async def test_the_sweep_prunes_recall_queries_then_events(
    db_engine: Any, steps: list[str]
) -> None:
    await service_workers._sweep_injection_events()

    assert steps == ["recall_queries", "events"]


async def test_a_recall_query_fault_never_skips_the_event_prune(
    db_engine: Any, steps: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service_workers, "_prune_recall_queries", AsyncMock(side_effect=RuntimeError("boom"))
    )

    await service_workers._sweep_injection_events()

    assert steps == ["events"]
