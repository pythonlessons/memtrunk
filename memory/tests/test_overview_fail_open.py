"""Each facet of the Memory overview fails open on its own.

A facet whose query raises, or runs past the statement timeout, reads ``None`` and sets
``degraded``. Every other facet still holds its value, so one slow count no longer blanks the page.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock

import pytest

from memtrunk_memory.admin import reads
from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.shared import knob_store

_BODY = {"deepEnabledProjects": [], "deepDisabledProjects": []}
_ACTOR = MemoryActor(
    user_id="admin-1",
    role="master_admin",
    auth_enabled=True,
    can_read_all=True,
    is_master_admin=True,
    read_only=False,
    impersonating=False,
)

# patched name in the reads module -> the response fields that become null with it
_FACETS = {
    "recall_health_aggregate": ("memoryHealth",),
    "stats_tier_counts": ("tiers",),
    "stats_knowledge_type_counts": ("knowledgeTypes",),
    "stats_project_counts": ("projects",),
    "stats_count_knowledge_docs": ("knowledgeDocs",),
    "stats_graph_counts": ("graph",),
    "stats_awaiting_embedding_by_project": ("awaitingEmbedding",),
    "stats_awaiting_consolidation_by_project": (
        "awaitingConsolidation",
        "awaitingConsolidationEligible",
        "awaitingConsolidationGated",
    ),
    "get_enrichment_backlog": ("enrichmentBacklog",),
    "_embed_metrics_view": ("embedMetrics",),
    "_label_health_view": ("outcomeLabels",),
}
_ALL_FIELDS = {field for fields in _FACETS.values() for field in fields}


@pytest.fixture(autouse=True)
def _plain_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(knob_store, "knob_snapshot", dict)


async def _overview() -> dict[str, Any]:
    return (await memory_admin_call("reads.overview", _ACTOR, body=_BODY)).body


async def test_a_healthy_overview_has_every_facet_and_is_not_degraded(db_engine) -> None:
    body = await _overview()

    assert body["degraded"] is False
    assert all(body[field] is not None for field in _ALL_FIELDS)


@pytest.mark.parametrize("failing", sorted(_FACETS))
async def test_a_failing_facet_is_null_and_leaves_the_other_facets_intact(
    db_engine, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    healthy = await _overview()
    monkeypatch.setattr(reads, failing, AsyncMock(side_effect=RuntimeError("statement timeout")))

    body = await _overview()

    assert body["degraded"] is True
    for field in _ALL_FIELDS:
        if field in _FACETS[failing]:
            assert body[field] is None, field
        else:
            assert body[field] == healthy[field], field


async def test_every_facet_failing_still_returns_a_degraded_overview(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _FACETS:
        monkeypatch.setattr(reads, name, AsyncMock(side_effect=RuntimeError("down")))

    body = await _overview()

    assert body["degraded"] is True
    assert {field: body[field] for field in _ALL_FIELDS} == dict.fromkeys(_ALL_FIELDS)
    assert body["settingsGates"] and "pipeline" in body


async def test_a_failing_facet_logs_its_label_and_exception_type_but_never_the_message(
    db_engine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        reads, "stats_tier_counts", AsyncMock(side_effect=ValueError("password=hunter2"))
    )

    with caplog.at_level(logging.WARNING):
        await _overview()

    assert "[MemoryOverview] tier counts failed: ValueError" in caplog.text
    assert "hunter2" not in caplog.text


async def test_the_overview_does_not_swallow_a_cancellation(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reads, "stats_graph_counts", AsyncMock(side_effect=asyncio.CancelledError))

    with pytest.raises(asyncio.CancelledError):
        await _overview()


async def test_a_failed_shared_session_read_runs_inside_a_savepoint(db_session) -> None:
    entered: list[bool] = []
    begin_nested = db_session.begin_nested

    def spy():  # noqa: ANN202
        entered.append(True)
        return begin_nested()

    db_session.begin_nested = spy  # type: ignore[method-assign]

    async def fails() -> int:
        raise RuntimeError("boom")

    async def works() -> int:
        return 7

    assert await reads._fail_open("a", fails, nested_in=db_session) is None
    assert await reads._fail_open("b", works, nested_in=db_session) == 7
    assert await reads._fail_open("c", works) == 7
    assert entered == [True, True]
