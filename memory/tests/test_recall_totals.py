"""The monotonic recall totals: counting rules and the snapshot fields.

The ring buffers of ``recall_metrics`` cap at 100 recalls and 50 misses. The totals have no cap, so
a rate (misses over recalls) stays honest after the rings wrap.
"""

from __future__ import annotations

import pytest

from memtrunk_memory.observability import recall_metrics, recall_totals
from memtrunk_memory.shared.request_context import bind_no_persist, reset_no_persist

TOTALS_KEYS = {"totalRecalls", "totalProbableMisses", "totalsSince"}


@pytest.fixture(autouse=True)
def _clean():
    recall_metrics.reset_for_testing()
    yield
    recall_metrics.reset_for_testing()


def _recall(user_id: str = "u1", project: str | None = "p") -> None:
    recall_metrics.record_recall(
        user_id=user_id, duration_ms=5.0, rows=1, injected_chars=10, project=project
    )


def _note(query: str, ids: list[int], *, user_id: str = "u1", project: str | None = "p") -> bool:
    return recall_metrics.note_recall_for_miss_detection(
        user_id=user_id, project=project, query=query, result_ids=ids
    )


def _totals(user_id: str = "u1") -> tuple[int, int]:
    snap = recall_metrics.recall_metrics_snapshot(user_id=user_id)
    return snap["totalRecalls"], snap["totalProbableMisses"]


def test_a_tenant_with_nothing_recorded_gets_zero_totals_and_no_start_time() -> None:
    snap = recall_metrics.recall_metrics_snapshot(user_id="ghost")
    assert (snap["totalRecalls"], snap["totalProbableMisses"], snap["totalsSince"]) == (0, 0, None)


def test_the_snapshot_keeps_every_earlier_field_and_adds_the_totals() -> None:
    snap = recall_metrics.recall_metrics_snapshot(user_id="u1")
    assert TOTALS_KEYS <= snap.keys()
    assert {"count", "p50Ms", "probableMisses", "recent", "emptyRecallLatches"} <= snap.keys()
    assert snap["probableMisses"].keys() == {"count", "byProject", "recent"}


def test_every_recall_counts_once() -> None:
    for _ in range(3):
        _recall()
    assert _totals() == (3, 0)


def test_a_rephrased_query_with_disjoint_results_counts_as_one_miss() -> None:
    _recall()
    _note("where is the cache", [1, 2])
    _recall()
    assert _note("how do I clear the cache", [3, 4]) is True
    assert _totals() == (2, 1)


@pytest.mark.parametrize(
    ("second_query", "second_ids"),
    [
        pytest.param("where is the cache", [3], id="same-query"),
        pytest.param("how do I clear the cache", [2, 9], id="overlapping-results"),
    ],
)
def test_a_repeat_or_an_overlap_is_not_a_miss(second_query: str, second_ids: list[int]) -> None:
    _note("where is the cache", [1, 2])
    assert _note(second_query, second_ids) is False
    assert _totals()[1] == 0


def test_a_gap_over_the_window_is_not_a_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([100.0, 100.0 + recall_metrics._MISS_WINDOW_S + 1])
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    _note("first question", [1])
    assert _note("a different question", [2]) is False
    assert _totals()[1] == 0


def test_the_totals_outlive_the_rings() -> None:
    for _ in range(recall_metrics._MAX_SAMPLES + 25):
        _recall()
    snap = recall_metrics.recall_metrics_snapshot(user_id="u1")
    assert snap["count"] == recall_metrics._MAX_SAMPLES
    assert snap["totalRecalls"] == recall_metrics._MAX_SAMPLES + 25


def test_the_miss_total_outlives_the_miss_ring() -> None:
    for turn in range(recall_metrics._MAX_MISSES + 10):
        _note(f"query number {turn}", [turn])
    snap = recall_metrics.recall_metrics_snapshot(user_id="u1")
    assert snap["probableMisses"]["count"] == recall_metrics._MAX_MISSES
    assert snap["totalProbableMisses"] == recall_metrics._MAX_MISSES + 9


def test_totals_never_cross_tenants() -> None:
    _recall("u1")
    _recall("u1")
    _recall("u2")
    assert _totals("u1") == (2, 0)
    assert _totals("u2") == (1, 0)


def test_a_read_creates_no_tenant_slot() -> None:
    recall_metrics.recall_metrics_snapshot(user_id="ghost")
    assert "ghost" not in recall_totals._pending


def test_since_is_the_time_of_the_first_count_and_does_not_move() -> None:
    _recall()
    first = recall_metrics.recall_metrics_snapshot(user_id="u1")["totalsSince"]
    _recall()
    assert first is not None
    assert recall_metrics.recall_metrics_snapshot(user_id="u1")["totalsSince"] == first


def test_a_no_persist_request_counts_nothing() -> None:
    token = bind_no_persist(enabled=True)
    try:
        _recall()
        _note("first question", [1])
        _note("a different question", [2])
    finally:
        reset_no_persist(token)
    assert _totals() == (0, 0)


def test_a_failing_count_does_not_raise_into_the_recall_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("count failed")

    monkeypatch.setattr(recall_totals, "count_recall", boom)
    _recall()
    assert _totals() == (0, 0)
