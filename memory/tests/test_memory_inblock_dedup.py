"""The in-block near-duplicate drop: the pure step, its threshold setting and the vector step."""

from __future__ import annotations

import asyncio
import math
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from memtrunk_memory.admin.settings_view import memory_settings_view
from memtrunk_memory.injection import inblock_dedup_step as step
from memtrunk_memory.retrieval import recall
from memtrunk_memory.retrieval.inblock_dedup import drop_near_duplicates
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.runtime_config import inblock_dedup_threshold

KEY = "memoryInblockDedupThreshold"


def _rows(*ids: int) -> list[dict[str, Any]]:
    return [{"id": row_id, "content": f"row {row_id}", "tier": "semantic"} for row_id in ids]


def _ids(rows: list[dict[str, Any]]) -> list[int]:
    return [row["id"] for row in rows]


def _set_threshold(value: object) -> None:
    knob_store._cache = {} if value is None else {KEY: value}
    knob_store._normalized_cache = None


def test_an_exact_duplicate_is_dropped_and_names_the_kept_row() -> None:
    kept, dropped = drop_near_duplicates(_rows(1, 2), {1: [1.0, 0.0], 2: [1.0, 0.0]}, threshold=0.9)
    assert _ids(kept) == [1]
    assert dropped == [(2, 1, 1.0)]


def test_the_rows_keep_their_order_and_the_first_of_a_cluster_wins() -> None:
    vectors = {1: [1.0, 0.0], 2: [0.0, 1.0], 3: [1.0, 0.01], 4: [0.0, 1.0]}
    kept, dropped = drop_near_duplicates(_rows(1, 2, 3, 4), vectors, threshold=0.99)
    assert _ids(kept) == [1, 2]
    assert [(drop[0], drop[1]) for drop in dropped] == [(3, 1), (4, 2)]


def test_the_closest_kept_row_is_named_when_several_match() -> None:
    vectors = {1: [1.0, 0.0], 2: [0.0, 1.0], 3: [0.6, 0.8]}
    kept, dropped = drop_near_duplicates(_rows(1, 2, 3), vectors, threshold=0.7)
    assert _ids(kept) == [1, 2]
    assert dropped == [(3, 2, 0.8)]


def test_a_tie_between_kept_rows_names_the_first() -> None:
    vectors = {1: [1.0, 0.0], 2: [0.0, 1.0], 3: [1.0, 1.0]}
    _, dropped = drop_near_duplicates(_rows(1, 2, 3), vectors, threshold=0.7)
    assert [(drop[0], drop[1]) for drop in dropped] == [(3, 1)]


def test_a_cosine_at_the_threshold_drops_and_one_below_keeps() -> None:
    vectors = {1: [3.0, 4.0], 2: [4.0, 3.0]}
    assert drop_near_duplicates(_rows(1, 2), vectors, threshold=0.96)[1] == [(2, 1, 0.96)]
    assert _ids(drop_near_duplicates(_rows(1, 2), vectors, threshold=0.961)[0]) == [1, 2]


def test_a_threshold_of_one_still_drops_identical_vectors() -> None:
    vector = [0.1] * 384
    kept, dropped = drop_near_duplicates(_rows(1, 2), {1: vector, 2: list(vector)}, threshold=1.0)
    assert (_ids(kept), [drop[:2] for drop in dropped]) == ([1], [(2, 1)])


def test_a_scaled_copy_counts_as_a_duplicate() -> None:
    kept, dropped = drop_near_duplicates(
        _rows(1, 2), {1: [1.0, 2.0], 2: [3.0, 6.0]}, threshold=0.99
    )
    assert (_ids(kept), len(dropped)) == ([1], 1)


@pytest.mark.parametrize(
    "bad", [None, [0.0, 0.0], [math.nan, 1.0], [math.inf, 1.0], [1.0, 0.0, 0.0]], ids=str
)
def test_a_row_without_a_usable_vector_is_kept_and_never_blocks_a_later_row(
    bad: list[float] | None,
) -> None:
    vectors: dict[int, list[float]] = {1: [1.0, 0.0], 3: [1.0, 0.0]}
    if bad is not None:
        vectors[2] = bad
    kept, dropped = drop_near_duplicates(_rows(1, 2, 3), vectors, threshold=0.9)
    assert _ids(kept) == [1, 2]
    assert dropped == [(3, 1, 1.0)]


def test_a_vector_of_another_length_never_matches() -> None:
    kept, dropped = drop_near_duplicates(
        _rows(1, 2), {1: [1.0, 0.0], 2: [1.0, 0.0, 0.0]}, threshold=0.9
    )
    assert (_ids(kept), dropped) == ([1, 2], [])


@pytest.mark.parametrize("rows", [[], _rows(1)])
def test_an_empty_or_one_row_block_comes_back_unchanged(rows: list[dict[str, Any]]) -> None:
    kept, dropped = drop_near_duplicates(rows, {1: [1.0, 0.0]}, threshold=0.9)
    assert (kept, dropped) == (rows, [])


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (None, 0.0),
        (0.0, 0.0),
        (0.8, 0.8),
        (0.95, 0.95),
        (1, 1.0),
        (1.0, 1.0),
        (0.79, 0.0),
        (0.5, 0.0),
        (1.01, 0.0),
        (-0.9, 0.0),
        (math.nan, 0.0),
        (math.inf, 0.0),
        ("0.9", 0.0),
        (True, 0.0),
        ([0.9], 0.0),
    ],
    ids=repr,
)
def test_the_threshold_reads_off_unless_it_is_a_number_in_range(
    stored: object, expected: float
) -> None:
    _set_threshold(stored)
    assert inblock_dedup_threshold() == expected


def test_the_config_fingerprint_names_the_threshold_only_when_the_step_is_on() -> None:
    _set_threshold(None)
    off = recall.effective_recall_config_fingerprint()
    assert "inblockDedup" not in off
    _set_threshold(0.92)
    assert recall.effective_recall_config_fingerprint() == f"{off};inblockDedup=0.92"


def test_the_inblock_tail_comes_before_the_recency_weight_tail() -> None:
    knob_store._cache = {KEY: 0.92, "memoryRecencyWeight": 0.3}
    knob_store._normalized_cache = None
    assert recall.effective_recall_config_fingerprint().endswith(
        ";inblockDedup=0.92;recencyWeight=0.3"
    )


def _vectors_stub(monkeypatch: pytest.MonkeyPatch, result: Any) -> AsyncMock:
    stub = (
        AsyncMock(side_effect=result)
        if isinstance(result, Exception)
        else AsyncMock(return_value=result)
    )
    monkeypatch.setattr(step, "fetch_owner_vectors", stub)
    return stub


async def _apply(rows: list[dict[str, Any]]) -> step.InblockDedupResult:
    return await step.apply_inblock_dedup(rows, get_sessionmaker=lambda: None, user_id="u")


async def test_the_step_is_a_no_op_with_no_lookup_while_the_threshold_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _vectors_stub(monkeypatch, {})
    _set_threshold(None)
    rows = _rows(1, 2)
    result = await _apply(rows)
    assert (result.rows, result.record, result.drops) == (rows, None, ())
    stub.assert_not_awaited()


async def test_the_step_makes_no_lookup_for_a_block_of_fewer_than_two_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _vectors_stub(monkeypatch, {})
    _set_threshold(0.9)
    result = await _apply(_rows(1))
    assert result.record is None
    stub.assert_not_awaited()


async def test_the_step_drops_the_duplicate_and_leaves_a_content_free_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _vectors_stub(monkeypatch, {1: [1.0, 0.0], 2: [1.0, 0.0], 3: [0.0, 1.0]})
    _set_threshold(0.9)
    rows = _rows(1, 2, 3, 4)
    result = await _apply(rows)
    assert _ids(result.rows) == [1, 3, 4]
    assert result.record == {
        "v": 1,
        "t": 0.9,
        "dropped": [[2, 1, 1.0]],
        "droppedContentChars": len("row 2"),
        "vectorsMissing": 1,
    }
    assert [(drop.row["id"], drop.kept_id, drop.cosine) for drop in result.drops] == [(2, 1, 1.0)]
    assert "row 2" not in str(result.record)


async def test_the_step_keeps_every_row_when_nothing_is_a_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _vectors_stub(monkeypatch, {1: [1.0, 0.0], 2: [0.0, 1.0]})
    _set_threshold(0.9)
    result = await _apply(_rows(1, 2))
    assert _ids(result.rows) == [1, 2]
    assert result.record is not None and result.record["dropped"] == []
    assert result.drops == ()


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (RuntimeError("db down"), "vector_fetch_failed"),
        (TimeoutError(), "vector_fetch_timeout"),
    ],
)
async def test_a_failed_lookup_keeps_every_row_and_records_the_reason(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, reason: str
) -> None:
    _vectors_stub(monkeypatch, failure)
    _set_threshold(0.9)
    rows = _rows(1, 2)
    result = await _apply(rows)
    assert result.rows == rows
    assert result.record == {"v": 1, "t": 0.9, "skipped": reason}


async def test_a_slow_lookup_is_cut_off_at_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    async def never(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(60)

    monkeypatch.setattr(step, "fetch_owner_vectors", never)
    monkeypatch.setattr(step, "INBLOCK_VECTOR_TIMEOUT_S", 0.01)
    _set_threshold(0.9)
    result = await _apply(_rows(1, 2))
    assert result.record == {"v": 1, "t": 0.9, "skipped": "vector_fetch_timeout"}


async def test_an_unknown_embedder_model_keeps_every_row_and_counts_the_missing_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _vectors_stub(monkeypatch, None)
    _set_threshold(0.9)
    rows = _rows(1, 2)
    result = await _apply(rows)
    assert result.rows == rows
    assert result.record is not None
    assert (result.record["dropped"], result.record["vectorsMissing"]) == ([], 2)


async def test_a_fault_inside_the_drop_keeps_every_row_and_records_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _vectors_stub(monkeypatch, {1: [1.0], 2: [1.0]})
    monkeypatch.setattr(step, "drop_near_duplicates", MagicMock(side_effect=ValueError("x")))
    _set_threshold(0.9)
    rows = _rows(1, 2)
    result = await _apply(rows)
    assert result.rows == rows
    assert result.record == {"v": 1, "t": 0.9, "skipped": "dedup_failed"}


@pytest.mark.parametrize(("stored", "shown"), [(None, 0.0), (0.93, 0.93), (0.5, 0.0), ("x", 0.0)])
def test_the_settings_view_shows_the_threshold_the_injection_uses(
    stored: object, shown: float
) -> None:
    _set_threshold(stored)
    assert memory_settings_view({KEY: stored})[KEY] == shown
