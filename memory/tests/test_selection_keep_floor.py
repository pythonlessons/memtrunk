"""The keep floor of the local selection: ``MEMORY_SELECTION_KEEP_FLOOR``.

With 0, the default, the provider delivers the rows that the gate kept. With a floor of N, a gate
that kept one row or more and fewer than N rows gets the rows that it dropped, in recall order, up
to N rows. A gate that kept no row stays empty. Every row below is synthetic.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from time import monotonic
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from memtrunk_memory import hooks_cli
from memtrunk_memory.injection import injection
from memtrunk_memory.injection import local_selection as ls
from memtrunk_memory.shared.selection import RecallContext
from memtrunk_memory.shared.selection_artifact import ENCODER_NAME
from memtrunk_memory.shared.settings import MemorySettings
from tests.settings_support import reset_settings_caches

ENV_NAME = "MEMORY_SELECTION_KEEP_FLOOR"


def _rows(count: int) -> list[dict[str, Any]]:
    return [{"id": 100 + n, "content": f"row {n}"} for n in range(count)]


def _ids(rows: list[dict[str, Any]]) -> list[int]:
    return [row["id"] for row in rows]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(ENV_NAME, raising=False)
    reset_settings_caches()
    yield
    reset_settings_caches()


class TestFill:
    def test_a_short_selection_is_filled_with_the_dropped_rows_in_pool_order(self) -> None:
        pool = _rows(10)
        kept = [pool[7], pool[2]]
        filled = ls.fill_to_floor(kept, pool, 5)
        assert _ids(filled) == [107, 102, 100, 101, 103]

    def test_the_kept_rows_keep_their_order_and_come_first(self) -> None:
        pool = _rows(6)
        kept = [pool[4], pool[1], pool[3]]
        assert _ids(ls.fill_to_floor(kept, pool, 6)[:3]) == _ids(kept)

    def test_the_fill_count_is_the_floor_minus_the_kept_rows(self) -> None:
        pool = _rows(40)
        for floor in range(2, 40):
            assert len(ls.fill_to_floor([pool[5]], pool, floor)) == floor

    def test_a_selection_at_or_above_the_floor_does_not_change(self) -> None:
        pool = _rows(10)
        kept = [pool[3], pool[1], pool[8]]
        for floor in (1, 2, 3):
            assert ls.fill_to_floor(kept, pool, floor) is kept

    def test_a_selection_with_no_row_stays_empty(self) -> None:
        assert ls.fill_to_floor([], _rows(10), 5) == []

    def test_a_floor_of_zero_adds_no_row(self) -> None:
        pool = _rows(5)
        assert ls.fill_to_floor([pool[2]], pool, 0) == [pool[2]]

    def test_a_floor_above_the_pool_returns_every_row_once(self) -> None:
        pool = _rows(6)
        filled = ls.fill_to_floor([pool[4], pool[0]], pool, 50)
        assert sorted(_ids(filled)) == _ids(pool) and len(set(_ids(filled))) == 6
        assert _ids(filled) == [104, 100, 101, 102, 103, 105]

    def test_no_row_appears_twice(self) -> None:
        pool = _rows(30)
        kept = [pool[i] for i in (29, 0, 15)]
        filled = ls.fill_to_floor(kept, pool, 25)
        assert len(filled) == 25 == len(set(_ids(filled)))

    def test_the_inputs_do_not_change(self) -> None:
        pool = _rows(8)
        kept = [pool[6]]
        before = ([dict(r) for r in pool], [dict(r) for r in kept])
        ls.fill_to_floor(kept, pool, 5)
        assert ([dict(r) for r in pool], [dict(r) for r in kept]) == before

    def test_one_kept_row_is_enough_to_fill(self) -> None:
        pool = _rows(4)
        assert _ids(ls.fill_to_floor([pool[3]], pool, 3)) == [103, 100, 101]


class TestSetting:
    def test_the_default_is_zero(self) -> None:
        assert MemorySettings().memory_selection_keep_floor == 0
        assert injection.effective_selection_keep_floor() == 0

    def test_the_environment_sets_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_NAME, "30")
        reset_settings_caches()
        assert injection.effective_selection_keep_floor() == 30

    def test_a_blank_value_counts_as_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_NAME, "")
        reset_settings_caches()
        assert injection.effective_selection_keep_floor() == 0

    def test_a_negative_value_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_NAME, "-1")
        with pytest.raises(ValidationError):
            MemorySettings()


def _context(rows: list[dict[str, Any]]) -> RecallContext:
    return RecallContext(
        rows=rows,
        pool_ids=_ids(rows),
        features_by_id={},
        user_id="owner",
        session_id="s",
        query_text="q",
        raw_query="q",
        question_type=None,
        request_now="2026-10-01T00:00:00.000Z",
        effective_project=None,
        scoped_project=None,
    )


@pytest.fixture
def select(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Run ``LocalSelectionProvider.select`` with scores that the test names, so no model loads."""

    async def fetch(_sessionmaker: Any, *, user_id: str, ids: list[int]) -> dict[int, list[float]]:
        return {i: [0.0] for i in ids}

    monkeypatch.setattr(ls, "current_embedder_model", lambda: ENCODER_NAME)
    monkeypatch.setattr(ls, "fetch_owner_vectors", fetch)
    monkeypatch.setattr(ls, "get_memory_sessionmaker", lambda: None)
    monkeypatch.setattr(ls, "candidate_meta", lambda *a, **k: None)
    monkeypatch.setattr(ls, "extra_columns", lambda *a, **k: None)

    async def run(scores: list[float], *, threshold: float = 0.5) -> Any:
        monkeypatch.setattr(ls, "selection_scores", lambda *a, **k: scores)
        provider = ls.LocalSelectionProvider(SimpleNamespace(threshold=threshold))  # type: ignore[arg-type]
        plan = ls.LocalSelectionPlan(started=monotonic(), query_vector=[0.1])
        selection = await provider.select(_context(_rows(len(scores))), plan)
        assert selection is not None
        return provider, selection

    return run


def _floor(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    monkeypatch.setenv(ENV_NAME, str(value))
    reset_settings_caches()


SCORES = [0.1, 0.9, 0.2, 0.7, 0.3, 0.1, 0.8, 0.2]


class TestProvider:
    async def test_with_no_floor_the_rows_are_the_rows_that_the_gate_kept_best_first(
        self, select: Callable[..., Any]
    ) -> None:
        _, selection = await select(SCORES)
        assert _ids(selection.rows) == [101, 106, 103]

    async def test_a_floor_fills_the_rest_in_pool_order_after_the_kept_rows(
        self, select: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _floor(monkeypatch, 6)
        _, selection = await select(SCORES)
        assert _ids(selection.rows) == [101, 106, 103, 100, 102, 104]

    async def test_the_local_engine_rule_adds_no_floor(self, select: Callable[..., Any]) -> None:
        hooks_cli.use_local_engine_recall_defaults()
        assert injection.effective_selection_keep_floor() == 0
        _, selection = await select(SCORES)
        assert _ids(selection.rows) == [101, 106, 103]

    async def test_a_floor_set_in_the_environment_still_fills_on_the_local_engine_path(
        self, select: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _floor(monkeypatch, 6)
        hooks_cli.use_local_engine_recall_defaults()
        assert injection.effective_selection_keep_floor() == 6
        _, selection = await select(SCORES)
        assert _ids(selection.rows) == [101, 106, 103, 100, 102, 104]

    async def test_the_scores_and_the_empty_flag_do_not_change(
        self, select: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, plain = await select(SCORES)
        _floor(monkeypatch, 6)
        provider, floored = await select(SCORES)
        assert floored.scores == plain.scores and len(floored.scores) == len(SCORES)
        rendered = SimpleNamespace(text="b", rendered_ids=[101, 106], rendered_chars=[1, 1])
        finalized = provider.finalize(_context(_rows(8)), floored, rendered)
        assert finalized.gate_empty is False and finalized.access_ids == [101, 106]

    async def test_a_gate_that_keeps_nothing_stays_empty_with_a_floor(
        self, select: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _floor(monkeypatch, 25)
        provider, selection = await select([0.1, 0.2, 0.3])
        assert selection.rows == [] and len(selection.scores) == 3
        rendered = SimpleNamespace(text=None, rendered_ids=[], rendered_chars=[])
        assert provider.finalize(_context(_rows(3)), selection, rendered).gate_empty is True

    async def test_a_floor_larger_than_the_pool_delivers_the_whole_pool(
        self, select: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _floor(monkeypatch, 500)
        _, selection = await select(SCORES)
        assert sorted(_ids(selection.rows)) == [100 + n for n in range(8)]

    async def test_a_gate_that_keeps_the_floor_or_more_does_not_change(
        self, select: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _floor(monkeypatch, 3)
        _, selection = await select(SCORES)
        assert _ids(selection.rows) == [101, 106, 103]
