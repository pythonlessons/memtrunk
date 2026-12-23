"""The packer mode, the density order and the places that use them.

The pure order is tested on hand-made rows. The local selection is tested with the stand-in
artifact of ``tests/selection_stub.py``. The MCP path is tested with a double for the gate.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from memtrunk_memory import hooks_cli
from memtrunk_memory.admin.settings_view import memory_settings_view, setting_status
from memtrunk_memory.injection import injection
from memtrunk_memory.injection import local_selection as ls
from memtrunk_memory.injection import recall_injection as ri
from memtrunk_memory.injection.pack_density import (
    charged_chars,
    density_order,
    effective_packer_mode,
    render_prefix,
    row_ceilings,
)
from memtrunk_memory.retrieval.agent_recall import NO_AGENT_ROWS
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared import selection_artifact as art
from memtrunk_memory.shared.knob_registry import KNOBS
from memtrunk_memory.shared.settings import MemorySettings
from tests.selection_stub import needs_numpy
from tests.settings_support import reset_settings_caches
from tests.test_local_selection import _context, _install, _knob, _QUERY, _STORED, _vector

NOW = "2026-07-10T10:00:00.000Z"
BUDGET = 400
TS = "2026-07-10T09:00:00.000Z"
PREFIX_CHARS = len(f"[{TS}] user: ")


def _row(
    row_id: int, content: str, *, role: str = "user", tier: str = "episodic"
) -> dict[str, Any]:
    return {"id": row_id, "tier": tier, "role": role, "ts": TS, "content": content}


def _ids(rows: list[dict[str, Any]]) -> list[int]:
    return [row["id"] for row in rows]


def _order(text: str | None) -> list[int]:
    return [int(i) for i in re.findall(r"^\[[^\]]*\] [^:]*: row (\d+)", text or "", re.M)]


def _store(value: Any) -> None:
    knob_store._cache = {} if value is None else {"memoryPackerMode": value}
    knob_store._normalized_cache = None


@pytest.fixture
def armed(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The embedder name and the stored vectors that the provider reads, with a call log."""
    calls: list[dict[str, Any]] = []

    async def fetch(_sessionmaker: Any, *, user_id: str, ids: list[int]) -> dict[int, list[float]]:
        calls.append({"user_id": user_id, "ids": ids})
        return {i: _STORED.get(i, _vector(10 + i)) for i in ids}

    monkeypatch.setattr(ls, "current_embedder_model", lambda: art.ENCODER_NAME)
    monkeypatch.setattr(ls, "fetch_owner_vectors", fetch)
    monkeypatch.setattr(ls, "get_memory_sessionmaker", lambda: None)
    return calls


@pytest.fixture(autouse=True)
def clean_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMORY_PACKER_MODE", raising=False)
    reset_settings_caches()
    knob_store.reset_for_testing()


def test_the_mode_is_density_with_no_env_and_no_stored_value() -> None:
    assert effective_packer_mode() == "density"
    assert MemorySettings(_env_file=None).memory_packer_mode == "density"


def test_an_env_value_sets_the_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_PACKER_MODE", "score")
    reset_settings_caches()
    assert effective_packer_mode() == "score"


def test_a_blank_env_value_is_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_PACKER_MODE", "")
    reset_settings_caches()
    assert effective_packer_mode() == "density"


def test_an_unknown_env_value_is_an_error() -> None:
    with pytest.raises(ValidationError, match="memory_packer_mode"):
        MemorySettings(_env_file=None, memory_packer_mode="best")


@pytest.mark.parametrize("stored", ["score", "density"])
def test_a_stored_value_wins_over_the_env_value(
    stored: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_PACKER_MODE", "score" if stored == "density" else "density")
    reset_settings_caches()
    _store(stored)
    assert effective_packer_mode() == stored


@pytest.mark.parametrize("stored", ["best", "DENSITY", 7, True])
def test_an_invalid_stored_value_falls_back_to_the_env_default(
    stored: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_PACKER_MODE", "score")
    reset_settings_caches()
    _store(stored)
    assert effective_packer_mode() == "score"
    monkeypatch.delenv("MEMORY_PACKER_MODE")
    reset_settings_caches()
    assert effective_packer_mode() == "density"


def test_the_knob_is_registered_with_a_null_default() -> None:
    knob = next(knob for knob in KNOBS if knob.key == "memoryPackerMode")
    assert (knob.settings_attr, knob.kind) == ("memory_packer_mode", "str")
    assert knob_store.MEMORY_KNOB_DEFAULTS["memoryPackerMode"] is None


def test_the_settings_view_reports_the_mode_and_whether_it_is_inherited() -> None:
    assert setting_status({})["memoryPackerMode"] == {"effective": "density", "inherited": True}
    pinned = setting_status({"memoryPackerMode": "score"})["memoryPackerMode"]
    assert pinned["inherited"] is False
    assert memory_settings_view({})["memoryPackerMode"] == "density"
    _store("score")
    assert memory_settings_view({"memoryPackerMode": "score"})["memoryPackerMode"] == "score"
    assert memory_settings_view({"memoryPackerMode": "ab"})["memoryPackerMode"] == "ab"


def test_render_prefix_is_the_timestamp_and_the_speaker() -> None:
    assert render_prefix(_row(1, "x")) == f"[{TS}] user: "
    assert render_prefix({"knowledgeType": "decision", "role": "doc", "ts": TS}) == (
        f"[{TS}] decision: "
    )
    assert render_prefix({}) == "[] : "


def test_the_ceilings_are_a_quarter_of_the_budget_and_that_quarter_lowered_by_the_row_cap() -> None:
    assert row_ceilings(400, 0) == (100, 100)
    assert row_ceilings(400, 30) == (100, 30)
    assert row_ceilings(400, 500) == (100, 100)
    assert row_ceilings(2, 0) == (1, 1)


def test_charged_chars_are_the_prefix_and_the_content_up_to_the_ceiling() -> None:
    assert charged_chars("[t] user: ", "abc", 100) == 10 + 3
    assert charged_chars("[t] user: ", "a" * 500, 100) == 10 + 100


def test_the_order_puts_the_most_probability_per_charged_character_first() -> None:
    rows = [_row(1, "a" * 80), _row(2, "a" * 10), _row(3, "a" * 40)]
    probabilities = {1: 0.9, 2: 0.6, 3: 0.8}
    assert _ids(density_order(rows, probabilities, budget=BUDGET, row_cap=0)) == [2, 3, 1]
    by_score = sorted(rows, key=lambda row: -probabilities[row["id"]])
    assert _ids(by_score) == [1, 3, 2]


def test_the_value_divides_the_probability_by_the_prefix_and_the_content() -> None:
    short, long = _row(1, "a" * 10), _row(2, "a" * 60)
    probabilities = {1: 0.5, 2: 0.9}
    assert 0.5 / (PREFIX_CHARS + 10) > 0.9 / (PREFIX_CHARS + 60)
    assert _ids(density_order([long, short], probabilities, budget=BUDGET, row_cap=0)) == [1, 2]


def test_the_prefix_counts_in_the_cost() -> None:
    small, large = _row(1, "a" * 10), _row(2, "a" * 40)
    probabilities = {1: 0.3, 2: 0.9}
    assert 0.3 / 10 > 0.9 / 40
    assert 0.3 / (PREFIX_CHARS + 10) < 0.9 / (PREFIX_CHARS + 40)
    assert _ids(density_order([small, large], probabilities, budget=BUDGET, row_cap=0)) == [2, 1]


def test_a_longer_speaker_tag_costs_more() -> None:
    plain = _row(1, "a" * 20)
    typed = {**_row(2, "a" * 20), "knowledgeType": "architecture-decision-record"}
    probabilities = {1: 0.8, 2: 0.8}
    assert _ids(density_order([typed, plain], probabilities, budget=BUDGET, row_cap=0)) == [1, 2]


def test_rows_with_the_same_value_keep_the_input_order() -> None:
    rows = [_row(5, "same text"), _row(3, "same text"), _row(9, "same text"), _row(1, "same text")]
    probabilities = {5: 0.7, 3: 0.7, 9: 0.7, 1: 0.7}
    assert _ids(density_order(rows, probabilities, budget=BUDGET, row_cap=0)) == [5, 3, 9, 1]
    assert _ids(density_order(rows[::-1], probabilities, budget=BUDGET, row_cap=0)) == [1, 9, 3, 5]


def test_the_ceiling_caps_the_charged_content() -> None:
    long = _row(1, "a" * 900)
    longer = _row(2, "a" * 5000)
    probabilities = {1: 0.7, 2: 0.9}
    assert _ids(density_order([long, longer], probabilities, budget=BUDGET, row_cap=0)) == [2, 1]


def test_the_row_cap_lowers_the_ceiling_of_a_captured_turn_only() -> None:
    turn = _row(1, "a" * 90)
    doc = _row(2, "a" * 90, role="doc", tier="knowledge")
    probabilities = {1: 0.5, 2: 0.5}
    assert _ids(density_order([doc, turn], probabilities, budget=BUDGET, row_cap=20)) == [1, 2]
    assert _ids(density_order([doc, turn], probabilities, budget=BUDGET, row_cap=0)) == [2, 1]


def test_the_order_does_not_change_its_input() -> None:
    rows = [_row(1, "a" * 80), _row(2, "a" * 10)]
    before = list(rows)
    density_order(rows, {1: 0.9, 2: 0.6}, budget=BUDGET, row_cap=0)
    assert rows == before


def test_the_order_of_no_rows_is_empty() -> None:
    assert density_order([], {}, budget=BUDGET, row_cap=0) == []


def test_the_pack_loop_charges_the_same_characters_as_the_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(injection, "effective_injection_max_chars", lambda: 4000)
    short, long = _row(1, "word " * 4), _row(2, "word " * 400)
    quarter, _capped = row_ceilings(4000, 0)
    entries = injection._pack_rows_for_render([short, long])
    for entry, content in zip(entries, ("word " * 4, "word " * 400), strict=True):
        content = " ".join(content.split())
        assert len(entry.line) <= charged_chars(render_prefix(entry.row), content, quarter)
    assert len(entries[0].line) == charged_chars(render_prefix(short), "word " * 4, quarter) - 1


def test_the_pack_loop_still_stops_at_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(injection, "effective_injection_max_chars", lambda: 400)
    rows = [_row(i, "w" * 90) for i in range(1, 9)]
    entries = injection._pack_rows_for_render(rows)
    assert 1 <= len(entries) < len(rows)
    assert sum(len(entry.line) + 1 for entry in entries) <= 400


def test_the_block_follows_the_order_of_the_rows_with_pack_order() -> None:
    later = {**_row(1, "row 1 body"), "ts": "2026-07-10T09:05:00.000Z"}
    earlier = {**_row(2, "row 2 body"), "ts": "2026-07-10T09:01:00.000Z"}
    assert _order(hooks_cli.render_injection_block([later, earlier], now=NOW, max_chars=None)) == [
        2,
        1,
    ]
    packed = hooks_cli.render_injection_block(
        [later, earlier], now=NOW, max_chars=None, pack_order=True
    )
    assert _order(packed) == [1, 2]
    unpacked = hooks_cli.render_injection_block(
        [later, earlier], now=NOW, max_chars=None, pack_order=False
    )
    assert unpacked == hooks_cli.render_injection_block([later, earlier], now=NOW, max_chars=None)


def _long_and_short() -> list[dict[str, Any]]:
    return [
        {**_row(i, f"row {i} " + "word " * size), "ts": f"2026-07-10T09:{i:02d}:00.000Z"}
        for i, size in ((1, 60), (2, 5), (3, 30))
    ]


async def _select(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mode: str | None, rows: int = 6
) -> Any:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    if mode is not None:
        monkeypatch.setenv("MEMORY_PACKER_MODE", mode)
        reset_settings_caches()
    provider = ls.local_selection_provider()
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    ctx = _context(rows)
    for number, row in enumerate(ctx.rows):
        row["content"] = f"row {row['id']} " + "word " * (5 + 40 * (number % 3))
    return ctx, await provider.select(ctx, plan)


@needs_numpy
@pytest.mark.parametrize("mode", [None, "density"])
async def test_density_mode_orders_the_kept_rows_by_density_and_sets_pack_order(
    mode: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    ctx, selection = await _select(tmp_path, monkeypatch, mode=mode)
    assert selection.pack_order is True
    expected = density_order(
        [
            ctx.rows[i]
            for i in sorted(range(6), key=lambda i: (-selection.scores[ctx.rows[i]["id"]], i))
        ],
        selection.scores,
        budget=injection.effective_injection_max_chars(),
        row_cap=injection.effective_injection_max_row_chars(),
    )
    assert _ids(selection.rows) == _ids(expected)
    by_score = sorted(
        (row for row in ctx.rows), key=lambda row: (-selection.scores[row["id"]], row["id"])
    )
    assert set(_ids(selection.rows)) == set(_ids(by_score))
    assert _ids(selection.rows) != _ids(by_score)


@needs_numpy
async def test_score_mode_keeps_the_order_of_the_gate_and_does_not_set_pack_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    ctx, selection = await _select(tmp_path, monkeypatch, mode="score")
    assert selection.pack_order is False
    assert _ids(selection.rows) == sorted(_ids(ctx.rows), key=lambda i: (-selection.scores[i], i))


@needs_numpy
async def test_a_stored_score_beats_the_env_density_for_the_local_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    _store("score")
    _ctx, selection = await _select(tmp_path, monkeypatch, mode="density")
    assert selection.pack_order is False


@needs_numpy
async def test_the_local_provider_sets_no_experiment_in_either_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    for mode in ("density", "score"):
        ls.reset_for_testing()
        _ctx, selection = await _select(tmp_path, monkeypatch, mode=mode)
        assert selection.experiment is None


@needs_numpy
async def test_fill_rows_follow_the_density_ordered_kept_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    provider = ls.local_selection_provider()
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    ctx = _context(6)
    scores = (await provider.select(ctx, plan)).scores
    ordered = sorted(scores.values())
    threshold = (ordered[2] + ordered[3]) / 2
    ls.reset_for_testing()
    _install(tmp_path, monkeypatch, threshold=threshold)
    monkeypatch.setenv("MEMORY_SELECTION_KEEP_FLOOR", "5")
    reset_settings_caches()
    for number, row in enumerate(ctx.rows):
        row["content"] = f"row {row['id']} " + "word " * (5 + 40 * (number % 3))
    provider = ls.local_selection_provider()
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    selection = await provider.select(ctx, plan)
    kept = [i for i, p in scores.items() if p >= threshold]
    assert 0 < len(kept) < 5
    assert selection.pack_order is True and len(selection.rows) == 5
    assert set(_ids(selection.rows[: len(kept)])) == set(kept)
    fill = [i for i in _ids(ctx.rows) if i not in kept]
    assert _ids(selection.rows[len(kept) :]) == fill[: 5 - len(kept)]


@needs_numpy
async def test_a_gate_that_keeps_nothing_still_delivers_nothing_in_density_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.9999)
    _knob(monkeypatch, "on")
    provider = ls.local_selection_provider()
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    selection = await provider.select(_context(), plan)
    assert selection.rows == [] and len(selection.scores) == 3


def _rendered(rows: list[dict[str, Any]], *, pack_order: bool) -> str:
    return hooks_cli.render_injection_block(rows, now=NOW, max_chars=None, pack_order=pack_order)


@needs_numpy
async def test_the_rendered_block_differs_between_density_and_score_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(injection, "effective_injection_max_chars", lambda: 24000)
    ctx, dense = await _select(tmp_path, monkeypatch, mode="density")
    ls.reset_for_testing()
    _ctx, scored = await _select(tmp_path, monkeypatch, mode="score")
    assert dense.pack_order and not scored.pack_order
    dense_block = _rendered(dense.rows, pack_order=dense.pack_order)
    score_block = _rendered(scored.rows, pack_order=scored.pack_order)
    assert dense_block != score_block
    assert _order(dense_block) == _ids(dense.rows)


async def test_the_recall_render_takes_the_pack_order_of_the_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    real = injection.build_recalled_memory_block_with_ids

    def spy(rows: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return real(rows, **kwargs)

    monkeypatch.setattr(ri, "build_recalled_memory_block_with_ids", spy)
    rows = _long_and_short()

    async def no_dedup(selected: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(rows=selected, drops=[])

    monkeypatch.setattr(ri, "apply_inblock_dedup", no_dedup)
    provider = SimpleNamespace(
        finalize=lambda *_args: SimpleNamespace(gate_empty=False, access_ids=None)
    )
    outcome = SimpleNamespace(
        rows=rows,
        pool_ids=[],
        candidate_features_by_id={},
        abstain=False,
        provider=provider,
        plan=None,
    )

    async def selected(*_args: Any) -> Any:
        return ri.Selection(rows=[rows[2], rows[0], rows[1]], pack_order=True)

    monkeypatch.setattr(ri, "_select_rows", selected)
    monkeypatch.setattr(ri, "_recall_context", lambda *_args, **_kwargs: None)
    scope = SimpleNamespace(scoped_user_id="u")
    result = await ri._select_and_render_block(
        outcome=outcome,
        scope=scope,
        user_id="u",
        attribution_session_id="s",
        query_text="q",
        raw_query="q",
        question_type=None,
        request_now=NOW,
    )
    assert seen[-1]["pack_order"] is True
    assert _order(result.block) == [3, 1, 2]


class _GateProvider:
    def __init__(self, selection: ri.Selection) -> None:
        self._selection = selection

    async def plan(self, user_id: str, session_id: str) -> Any:
        return SimpleNamespace(recall_overrides=lambda: {"pool_k": 150}, query_vector=[0.1])

    async def select(self, ctx: Any, plan: Any) -> ri.Selection:
        return self._selection


async def _gate(monkeypatch: pytest.MonkeyPatch, selection: ri.Selection) -> Any:
    async def recalled(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return _long_and_short()

    monkeypatch.setattr(ri, "_recall_in_scope", recalled)
    monkeypatch.setattr(ri, "_recall_context", lambda *_args, **_kwargs: None)
    return await ri._mcp_gate(
        _GateProvider(selection),  # type: ignore[arg-type]
        SimpleNamespace(),  # type: ignore[arg-type]
        user_id="u",
        query="q",
        query_text="q",
        question_type=None,
        request_now=NOW,
        session_id="s",
    )


@pytest.mark.parametrize("pack_order", [True, False])
async def test_the_mcp_gate_returns_the_pack_order_and_reports_it(
    pack_order: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _long_and_short()
    kept, ordered, field = await _gate(monkeypatch, ri.Selection(rows=rows, pack_order=pack_order))
    assert kept == rows
    assert ordered is pack_order
    assert field["packOrder"] is pack_order and field["applied"] is True


async def test_a_gate_that_does_not_answer_reports_no_pack_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Refusing(_GateProvider):
        async def select(self, ctx: Any, plan: Any) -> None:
            return None

    async def recalled(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(ri, "_recall_in_scope", recalled)
    monkeypatch.setattr(ri, "_recall_context", lambda *_args, **_kwargs: None)
    kept, ordered, field = await ri._mcp_gate(
        _Refusing(ri.Selection(rows=[])),  # type: ignore[arg-type]
        SimpleNamespace(),  # type: ignore[arg-type]
        user_id="u",
        query="q",
        query_text="q",
        question_type=None,
        request_now=NOW,
        session_id="s",
    )
    assert (kept, ordered, field["packOrder"], field["applied"]) == (None, False, False, False)


@pytest.mark.parametrize(("k", "expected"), [(None, [3, 1, 2]), (2, [3, 1])])
async def test_the_mcp_call_renders_in_pack_order_and_k_keeps_the_top_of_it(
    k: int | None, expected: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _long_and_short()
    gated = [rows[2], rows[0], rows[1]]
    persisted: list[dict[str, Any]] = []

    async def gate(*_args: Any, **_kwargs: Any) -> Any:
        return gated, True, {"applied": True, "pool": 3, "kept": 3, "packOrder": True}

    async def local() -> Any:
        return object()

    async def open_principal(*_args: Any, **_kwargs: Any) -> Any:
        return object()

    async def enabled(*_args: Any, **_kwargs: Any) -> bool:
        return True

    async def scope(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(effective_project=None, agent_policy=NO_AGENT_ROWS, scoped_user_id="u")

    async def persist(**kwargs: Any) -> None:
        persisted.append(kwargs)

    monkeypatch.setattr(ri, "_mcp_gate", gate)
    monkeypatch.setattr(ri, "_mcp_local_provider", local)
    monkeypatch.setattr(ri, "open_principal", open_principal)
    monkeypatch.setattr(ri, "_project_memory_enabled", enabled)
    monkeypatch.setattr(ri, "_recall_scope", scope)
    monkeypatch.setattr(ri, "_persist_mcp_recall", persist)
    monkeypatch.setattr(ri, "now_iso", lambda: NOW)
    result = await ri.execute_mcp_recall(user_id="u", query="how does it work", k=k)
    await ri.drain_pending_writes()
    assert [item["id"] for item in result["items"]] == expected
    assert _order(result["formatted"]) == expected
    assert result["selection"]["packOrder"] is True
    assert persisted[0]["rendered_ids"] == expected


async def test_the_mcp_call_without_a_gate_keeps_time_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _long_and_short()[::-1]

    async def none() -> None:
        return None

    async def open_principal(*_args: Any, **_kwargs: Any) -> Any:
        return object()

    async def enabled(*_args: Any, **_kwargs: Any) -> bool:
        return True

    async def scope(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(effective_project=None, agent_policy=NO_AGENT_ROWS, scoped_user_id="u")

    async def recalled(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return rows

    async def persist(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(ri, "_mcp_local_provider", none)
    monkeypatch.setattr(ri, "open_principal", open_principal)
    monkeypatch.setattr(ri, "_project_memory_enabled", enabled)
    monkeypatch.setattr(ri, "_recall_scope", scope)
    monkeypatch.setattr(ri, "_recall_in_scope", recalled)
    monkeypatch.setattr(ri, "_persist_mcp_recall", persist)
    monkeypatch.setattr(ri, "now_iso", lambda: NOW)
    result = await ri.execute_mcp_recall(user_id="u", query="how does it work")
    await ri.drain_pending_writes()
    assert _order(result["formatted"]) == [1, 2, 3]
    assert "selection" not in result
