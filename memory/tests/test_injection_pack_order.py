"""The `pack_order` argument of the recalled-memory block builder.

By default each section lists its rows by timestamp. With `pack_order` the section lists its rows in
the order the packer took them. The section grouping, the budget and the returned ids stay the same.
"""

from __future__ import annotations

import re
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import Request

from memtrunk_memory.injection import injection, recall_injection
from memtrunk_memory.repositories import injection_event, session_memory
from memtrunk_memory.shared import extensions, knob_store
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from memtrunk_memory.shared.selection import Finalized, Selection

NOW = "2026-07-10T10:00:00.000Z"


def _row(row_id: int, minute: int, *, tier: str = "episodic", content: str = "") -> dict[str, Any]:
    return {
        "id": row_id,
        "tier": tier,
        "role": "user",
        "ts": f"2026-07-10T09:{minute:02d}:00.000Z",
        "content": content or f"row {row_id} body",
    }


def _order(text: str | None) -> list[int]:
    return [int(i) for i in re.findall(r"^\[[^\]]*\] [^:]*: row (\d+) ", text or "", re.M)]


def test_pack_order_lists_a_section_in_the_order_the_packer_took_the_rows():
    rows = [_row(1, 5), _row(2, 1), _row(3, 3)]
    by_time = injection.build_recalled_memory_block_with_ids(rows)
    by_pack = injection.build_recalled_memory_block_with_ids(rows, pack_order=True)
    assert _order(by_time.text) == [2, 3, 1]
    assert _order(by_pack.text) == [1, 2, 3]
    assert by_time.rendered_ids == by_pack.rendered_ids == [1, 2, 3]
    assert by_time.rendered_chars == by_pack.rendered_chars


def test_the_default_block_is_byte_identical_to_the_explicit_false():
    rows = [_row(1, 5), _row(2, 1), _row(3, 3)]
    assert injection.build_recalled_memory_block_with_ids(
        rows
    ) == injection.build_recalled_memory_block_with_ids(rows, pack_order=False)


def test_the_wrapper_without_the_argument_still_sorts_by_time():
    rows = [_row(1, 5), _row(2, 1), _row(3, 3)]
    assert _order(injection.build_recalled_memory_block(rows)) == [2, 3, 1]


def test_pack_order_keeps_more_than_ten_rows_in_numeric_order():
    rows = [_row(i, 59 - i) for i in range(1, 13)]
    assert _order(injection.build_recalled_memory_block_with_ids(rows).text) == list(
        range(12, 0, -1)
    )
    assert _order(
        injection.build_recalled_memory_block_with_ids(rows, pack_order=True).text
    ) == list(range(1, 13))


def test_rows_with_equal_timestamps_keep_the_pack_order():
    rows = [_row(3, 7), _row(1, 7), _row(2, 7)]
    for flag in (False, True):
        text = injection.build_recalled_memory_block_with_ids(rows, pack_order=flag).text
        assert _order(text) == [3, 1, 2]


def test_the_sections_stay_grouped_and_the_knowledge_section_stays_first():
    rows = [
        _row(1, 5),
        _row(2, 1, content="row 2 " + "y" * 50),
        _row(3, 3, tier="knowledge"),
        _row(4, 2, tier="knowledge"),
    ]
    text = injection.build_recalled_memory_block_with_ids(rows, pack_order=True).text
    assert text.index(injection._KNOWLEDGE_LABEL) < text.index(injection._CONVERSATION_LABEL)
    assert _order(text) == [3, 4, 1, 2]
    by_time = injection.build_recalled_memory_block_with_ids(rows).text
    assert _order(by_time) == [4, 3, 2, 1]


def test_pack_order_leaves_the_header_and_the_date_anchor_alone():
    rows = [_row(1, 5), _row(2, 1)]
    plain = injection.build_recalled_memory_block_with_ids(rows, now=NOW).text
    packed = injection.build_recalled_memory_block_with_ids(rows, now=NOW, pack_order=True).text
    assert plain is not None and packed is not None
    assert packed.splitlines()[:3] == plain.splitlines()[:3]
    assert f"The current date is {NOW}." in packed


@pytest.mark.parametrize("flag", [False, True])
def test_an_empty_input_renders_nothing_in_either_order(flag):
    rendered = injection.build_recalled_memory_block_with_ids([], pack_order=flag)
    assert (rendered.text, rendered.rendered_ids, rendered.rendered_chars) == (None, [], [])


@pytest.mark.parametrize("flag", [False, True])
def test_a_budget_below_one_row_prefix_renders_nothing_in_either_order(monkeypatch, flag):
    monkeypatch.setattr(injection, "effective_injection_max_chars", lambda: 10)
    rows = [_row(1, 1), _row(2, 2)]
    rendered = injection.build_recalled_memory_block_with_ids(rows, pack_order=flag)
    assert (rendered.text, rendered.rendered_ids, rendered.rendered_chars) == (None, [], [])


class _Provider:
    """A selection provider whose experiment annotation is the test input."""

    def __init__(self, experiment: dict[str, Any] | None) -> None:
        self.experiment = experiment

    async def plan(self, user_id: str, session_id: str) -> None:
        return None

    async def select(self, ctx: Any, plan: Any) -> Selection:
        return Selection(rows=ctx.rows, experiment=self.experiment)

    def finalize(self, ctx: Any, selection: Any, rendered: Any) -> Finalized:
        return Finalized()

    def snapshot(self, ctx: Any) -> dict[str, Any]:
        return {}

    async def score_control(self, experiment: Any, ctx: Any, plan: Any, snapshot: Any) -> None:
        return None


async def _recall_block(
    monkeypatch: pytest.MonkeyPatch,
    experiment: dict[str, Any] | None,
    *,
    agent_id: str | None = None,
    recall_mode: str | None = None,
) -> str:
    m = recall_injection
    scope = m._RecallScope(
        "/repo", "/repo", ProjectInjectScope(frozenset(), frozenset()), "u", False, None, {}
    )
    knob_store._cache = {
        "memoryAbstainEnabled": False,
        "memoryLowConfidenceFloor": 0.6,
        **({"memorySubagentRecallMode": recall_mode} if recall_mode else {}),
    }
    knob_store._normalized_cache = None
    rows = [{**_row(i, minute), "rerankScore": 0.0} for i, minute in ((1, 5), (2, 1), (3, 3))]
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(
        extensions, "_registered", [MemoryExtension(selection=_Provider(experiment))]
    )
    monkeypatch.setattr(m, "capture_requested", lambda *args, **kwargs: False)
    monkeypatch.setattr(m, "memory_injection_enabled", lambda: True)
    monkeypatch.setattr(m, "_memory_opt_in", lambda request: True)
    monkeypatch.setattr(m, "_project_memory_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(m, "_recall_scope", AsyncMock(return_value=scope))
    monkeypatch.setattr(m, "_ledger_context", lambda **kwargs: None)
    monkeypatch.setattr(m, "loop_reading_enabled", lambda: False)
    monkeypatch.setattr(m, "mechanism_note_armed", lambda: False)
    monkeypatch.setattr(m, "recall", AsyncMock(return_value=rows))
    monkeypatch.setattr(m, "effective_injection_max_chars", lambda: 4000)
    monkeypatch.setattr(injection, "effective_injection_max_chars", lambda: 4000)
    monkeypatch.setattr(injection_event, "record", AsyncMock(return_value=7))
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
            agent_id=agent_id,
        )
        await m.drain_pending_writes()
    finally:
        m._reset_state()
    assert block is not None and block.block is not None
    return block.block


@pytest.mark.parametrize(
    "experiment, expected",
    [
        ({"packOrder": True}, [1, 2, 3]),
        ({"packOrder": False}, [2, 3, 1]),
        ({"packOrder": "yes"}, [2, 3, 1]),
        ({"packOrder": 1}, [2, 3, 1]),
        ({}, [2, 3, 1]),
        ({"arm": "b", "mode": "x"}, [2, 3, 1]),
        (None, [2, 3, 1]),
    ],
    ids=["true", "false", "string", "int", "no-key", "other-keys-only", "no-experiment"],
)
async def test_the_recall_render_follows_pack_order_only_for_a_true_pack_order_key(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch, experiment: Any, expected: list[int]
) -> None:
    assert _order(await _recall_block(monkeypatch, experiment)) == expected


async def test_an_own_recall_child_renders_in_pack_order_when_the_gate_result_asks_for_it(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    block = await _recall_block(
        monkeypatch, {"packOrder": True}, agent_id="agent-child", recall_mode="own"
    )
    assert _order(block) == [1, 2, 3]
    assert injection_event.record.call_args.kwargs["recall_origin"] == "own"


async def test_negative_control_an_own_child_renders_by_time_when_the_render_drops_pack_order(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    render = injection.build_recalled_memory_block_with_ids
    monkeypatch.setattr(
        recall_injection,
        "build_recalled_memory_block_with_ids",
        lambda rows, **kw: render(rows, **{k: v for k, v in kw.items() if k != "pack_order"}),
    )
    block = await _recall_block(
        monkeypatch, {"packOrder": True}, agent_id="agent-child", recall_mode="own"
    )
    assert _order(block) == [2, 3, 1]
