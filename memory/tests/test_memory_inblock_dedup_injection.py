"""The recall injection drops near-duplicate rows of one block, records them and tells the hook."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import Request
from sqlalchemy import select

from memtrunk_memory.injection import inblock_dedup_step, recall_injection
from memtrunk_memory.repositories import injection_event, session_memory
from memtrunk_memory.shared import extensions, knob_store
from memtrunk_memory.shared.extensions import InblockDropEvidence, MemoryExtension
from memtrunk_memory.shared.models import MemoryInjectionEvent
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from memtrunk_memory.shared.selection import Finalized

VECTORS = {1: [1.0, 0.0], 2: [1.0, 0.0], 3: [0.0, 1.0], 4: [0.0, 1.0]}


def _rows() -> list[dict[str, Any]]:
    return [
        {"id": i, "content": f"memory {i}", "tier": "semantic", "rerankScore": 0.0}
        for i in (1, 2, 3, 4)
    ]


class _Run(SimpleNamespace):
    event: AsyncMock
    access: AsyncMock
    rendered_rows: list[list[int]]
    block: str | None
    persist_query: AsyncMock


async def _recall(
    monkeypatch: pytest.MonkeyPatch,
    *,
    threshold: float | None,
    abstain: bool = False,
    hook: Any = None,
    vectors: Any = VECTORS,
    store_event: bool = False,
    capture_query: bool = False,
    selection: Any = None,
) -> _Run:
    m = recall_injection
    scope = m._RecallScope(
        "/repo", "/repo", ProjectInjectScope(frozenset(), frozenset()), "u", False, None, {}
    )
    knob_store._cache = {
        "memoryAbstainEnabled": abstain,
        "memoryLowConfidenceFloor": 0.6,
        **({} if threshold is None else {"memoryInblockDedupThreshold": threshold}),
    }
    knob_store._normalized_cache = None
    event, access = AsyncMock(return_value=7), AsyncMock()
    rendered_rows: list[list[int]] = []

    def render(
        rows: list[dict[str, Any]], now: str, query: str | None = None, pack_order: bool = False
    ) -> SimpleNamespace:
        rendered_rows.append([row["id"] for row in rows])
        return SimpleNamespace(text="recalled", rendered_ids=rendered_rows[-1], rendered_chars=[1])

    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(
        extensions,
        "_registered",
        [MemoryExtension(inblock_dropped=hook, selection=selection)],
    )
    persist_query = AsyncMock()
    monkeypatch.setattr(m, "capture_requested", lambda *args, **kwargs: capture_query)
    monkeypatch.setattr(m, "_persist_recall_query", persist_query)
    monkeypatch.setattr(m, "memory_injection_enabled", lambda: True)
    monkeypatch.setattr(m, "_memory_opt_in", lambda request: True)
    monkeypatch.setattr(m, "_project_memory_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(m, "_recall_scope", AsyncMock(return_value=scope))
    monkeypatch.setattr(m, "_ledger_context", lambda **kwargs: None)
    monkeypatch.setattr(m, "loop_reading_enabled", lambda: False)
    monkeypatch.setattr(m, "mechanism_note_armed", lambda: False)
    monkeypatch.setattr(m, "recall", AsyncMock(return_value=_rows()))
    monkeypatch.setattr(m, "effective_injection_max_chars", lambda: 1000)
    monkeypatch.setattr(m, "build_recalled_memory_block_with_ids", render)
    if not store_event:
        monkeypatch.setattr(injection_event, "record", event)
    monkeypatch.setattr(session_memory, "record_access", access)
    monkeypatch.setattr(m.low_confidence_alert, "maybe_alert_low_confidence", AsyncMock())
    fetch = (
        AsyncMock(side_effect=vectors)
        if isinstance(vectors, Exception)
        else AsyncMock(return_value=vectors)
    )
    monkeypatch.setattr(inblock_dedup_step, "fetch_owner_vectors", fetch)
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
    return _Run(
        event=event,
        access=access,
        rendered_rows=rendered_rows,
        block=block,
        persist_query=persist_query,
    )


async def test_a_block_with_near_duplicates_renders_one_of_each_cluster(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await _recall(monkeypatch, threshold=0.9)
    assert run.rendered_rows == [[1, 3]]
    assert run.block is not None


async def test_the_dropped_rows_are_recorded_on_the_event_and_not_counted_as_accessed(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await _recall(monkeypatch, threshold=0.9)
    assert run.event.await_args.kwargs["inblock_dedup"] == {
        "v": 1,
        "t": 0.9,
        "dropped": [[2, 1, 1.0], [4, 3, 1.0]],
        "droppedContentChars": 2 * len("memory 2"),
        "vectorsMissing": 0,
    }
    assert ";inblockDedup=0.9" in run.event.await_args.kwargs["config_fingerprint"]
    assert run.access.await_args.kwargs["memory_ids"] == [1, 3]


async def test_the_hook_receives_the_dropped_rows_with_the_event_id(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook = AsyncMock()
    await _recall(monkeypatch, threshold=0.9, hook=hook)
    hook.assert_awaited_once()
    (evidence,) = hook.await_args.args
    assert isinstance(evidence, InblockDropEvidence)
    assert (evidence.event_id, evidence.user_id, evidence.session_id, evidence.threshold) == (
        7,
        "u",
        "s",
        0.9,
    )
    assert [(d.row["id"], d.row["content"], d.kept_id, d.cosine) for d in evidence.drops] == [
        (2, "memory 2", 1, 1.0),
        (4, "memory 4", 3, 1.0),
    ]


async def test_a_raising_hook_does_not_break_the_recall(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook = AsyncMock(side_effect=RuntimeError("hook down"))
    run = await _recall(monkeypatch, threshold=0.9, hook=hook, store_event=True, capture_query=True)
    hook.assert_awaited_once()
    assert run.block is not None
    async with get_memory_sessionmaker()() as session:
        stored = (await session.scalars(select(MemoryInjectionEvent))).one()
    assert stored.inblockDedup is not None
    run.persist_query.assert_awaited_once()
    assert run.persist_query.await_args.args[1] == stored.id


async def test_the_hook_is_not_called_when_nothing_was_dropped(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook = AsyncMock()
    distinct = {1: [1.0, 0.0], 2: [0.0, 1.0], 3: [-1.0, 0.0], 4: [0.0, -1.0]}
    run = await _recall(monkeypatch, threshold=0.9, hook=hook, vectors=distinct)
    hook.assert_not_awaited()
    assert run.rendered_rows == [[1, 2, 3, 4]]
    assert run.event.await_args.kwargs["inblock_dedup"]["dropped"] == []


async def test_a_skipped_step_keeps_every_row_records_the_reason_and_skips_the_hook(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook = AsyncMock()
    run = await _recall(monkeypatch, threshold=0.9, hook=hook, vectors=RuntimeError("down"))
    hook.assert_not_awaited()
    assert run.rendered_rows == [[1, 2, 3, 4]]
    assert run.event.await_args.kwargs["inblock_dedup"] == {
        "v": 1,
        "t": 0.9,
        "skipped": "vector_fetch_failed",
    }


async def test_with_the_threshold_off_the_block_event_and_fingerprint_are_untouched(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook = AsyncMock()
    run = await _recall(monkeypatch, threshold=None, hook=hook)
    assert run.rendered_rows == [[1, 2, 3, 4]]
    assert run.event.await_args.kwargs["inblock_dedup"] is None
    assert "inblockDedup" not in run.event.await_args.kwargs["config_fingerprint"]
    hook.assert_not_awaited()
    assert run.access.await_args.kwargs["memory_ids"] == [1, 2, 3, 4]


async def test_an_abstained_recall_runs_no_drop(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = await _recall(monkeypatch, threshold=0.9, abstain=True)
    assert run.rendered_rows == []
    assert run.event.await_args.kwargs["inblock_dedup"] is None


async def test_the_event_row_stores_the_record_in_its_inblock_dedup_column(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    hook = AsyncMock()
    await _recall(monkeypatch, threshold=0.9, hook=hook, store_event=True)
    async with get_memory_sessionmaker()() as session:
        stored = (await session.scalars(select(MemoryInjectionEvent))).one()
    assert stored.inblockDedup is not None
    assert stored.inblockDedup["dropped"] == [[2, 1, 1.0], [4, 3, 1.0]]
    assert stored.renderedIds == [1, 3]
    assert hook.await_args.args[0].event_id == stored.id


async def test_the_hook_runs_after_the_event_commit(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any] | None] = []

    async def hook(evidence: InblockDropEvidence) -> None:
        async with get_memory_sessionmaker()() as other:
            stored = await other.get(MemoryInjectionEvent, evidence.event_id)
        seen.append(None if stored is None else stored.inblockDedup)

    await _recall(monkeypatch, threshold=0.9, hook=hook, store_event=True)
    assert len(seen) == 1
    assert seen[0] is not None
    assert seen[0]["dropped"] == [[2, 1, 1.0], [4, 3, 1.0]]


class _FoldingSelection:
    """A provider whose selection is a plain object, not a dataclass."""

    async def plan(self, user_id: str, session_id: str) -> None:
        return None

    async def select(self, ctx: Any, plan: Any) -> SimpleNamespace:
        return SimpleNamespace(rows=ctx.rows, experiment=None, snapshot=None)

    def finalize(self, ctx: Any, selection: Any, rendered: Any) -> Finalized:
        return Finalized()

    def snapshot(self, ctx: Any) -> dict[str, Any]:
        return {}

    async def score_control(self, experiment: Any, ctx: Any, plan: Any, snapshot: Any) -> None:
        return None


@pytest.mark.parametrize(
    "threshold, vectors",
    [
        (None, VECTORS),
        (0.9, {1: [1.0, 0.0], 2: [0.0, 1.0], 3: [-1.0, 0.0], 4: [0.0, -1.0]}),
    ],
    ids=["step-off", "nothing-dropped"],
)
async def test_a_selection_is_left_alone_when_the_step_drops_nothing(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch, threshold: float | None, vectors: Any
) -> None:
    run = await _recall(
        monkeypatch, threshold=threshold, vectors=vectors, selection=_FoldingSelection()
    )
    assert run.rendered_rows == [[1, 2, 3, 4]]
    assert run.block is not None
