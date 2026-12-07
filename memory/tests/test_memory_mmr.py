"""Tests for the MMR diversity re-selection lever:
`memory/retrieval/mmr.py`'s pure `mmr_select` algorithm, its off-by-default gating inside
`memory/retrieval/recall.py`'s `recall()`, and the two Settings defaults involved
(`memory_temporal_filter`'s flip to on, `memory_mmr_lambda`'s new
inert-by-default lever).

Every test forces embedder/reranker provider="fake" (never touches real
fastembed/ONNX) via the same _isolate_memory_module_state autouse-fixture
pattern as the other memory tests.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.settings import MemorySettings
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.retrieval.mmr import mmr_select
from memtrunk_memory.retrieval.recall import recall


@pytest.fixture(autouse=True)
def _isolate_memory_module_state(monkeypatch):
    """Force provider=fake for embedder/reranker (never touch real fastembed) and
    reset the lazy singletons before and after every test in this module — mirrors
    the same-named fixture in the other recall tests."""
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    yield
    reset_models_for_testing()
    reset_settings_caches()


# --- mmr_select (pure algorithm) --------------------------------------------------


class TestMmrSelect:
    def test_lambda_zero_is_a_no_op(self):
        rows = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.5}, {"id": 3, "score": 0.1}]
        assert mmr_select(rows, {}, lam=0.0, k=2) == rows

    def test_lambda_one_degenerates_to_plain_score_order_top_k(self):
        """lam=1.0 must ignore embeddings entirely and return exactly the
        incoming best-first score order sliced to k -- even when embeddings
        would otherwise argue for a completely different (diversity-driven)
        pick."""
        rows = [
            {"id": 1, "score": 0.9},
            {"id": 2, "score": 0.7},
            {"id": 3, "score": 0.5},
        ]
        embeds = {1: [1.0, 0.0], 2: [1.0, 0.0], 3: [0.0, 1.0]}
        result = mmr_select(rows, embeds, lam=1.0, k=2)
        assert [r["id"] for r in result] == [1, 2]

    def test_mid_lambda_demotes_a_near_duplicate_of_an_already_selected_row(self):
        rows = [
            {"id": 1, "score": 1.0},
            {"id": 2, "score": 0.95},  # near-duplicate embedding of id 1
            {"id": 3, "score": 0.6},  # lower score, embedding orthogonal to id 1
        ]
        embeds = {1: [1.0, 0.0], 2: [0.99, 0.01], 3: [0.0, 1.0]}
        result = mmr_select(rows, embeds, lam=0.5, k=2)
        assert [r["id"] for r in result] == [1, 3]

    def test_row_with_no_stored_embedding_is_still_selectable_on_relevance_alone(self):
        """A row absent from embeddings_by_id contributes 0.0 similarity in
        both directions (per _cosine's contract) -- it must still be
        selectable purely on its Sim1 (score) term, not silently excluded."""
        rows = [
            {"id": 1, "score": 1.0},
            {"id": 2, "score": 0.9},  # no embedding on file
            {"id": 3, "score": 0.1},
        ]
        embeds = {1: [1.0, 0.0], 3: [0.0, 1.0]}
        result = mmr_select(rows, embeds, lam=0.5, k=2)
        assert [r["id"] for r in result] == [1, 2]

    def test_len_rows_within_or_equal_to_k_is_unchanged(self):
        rows = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.5}]
        assert mmr_select(rows, {}, lam=0.8, k=5) == rows
        assert mmr_select(rows, {}, lam=0.8, k=2) == rows

    def test_lambda_above_one_clamps_to_one(self):
        rows = [{"id": 1, "score": 0.9}, {"id": 2, "score": 0.7}, {"id": 3, "score": 0.5}]
        embeds = {1: [1.0, 0.0], 2: [1.0, 0.0], 3: [0.0, 1.0]}
        assert mmr_select(rows, embeds, lam=2.5, k=2) == mmr_select(rows, embeds, lam=1.0, k=2)

    def test_ties_break_on_earlier_pipeline_order(self):
        """Equal scores (and, with no embeddings, equal zero redundancy) must
        resolve to the earlier row in incoming pipeline order -- max()'s
        first-encountered-max semantics plus `remaining` staying in ascending
        index order guarantee this without an explicit secondary sort key."""
        rows = [{"id": 1, "score": 0.5}, {"id": 2, "score": 0.5}, {"id": 3, "score": 0.5}]
        result = mmr_select(rows, {}, lam=0.5, k=2)
        assert [r["id"] for r in result] == [1, 2]

    def test_zero_score_range_pool_does_not_raise_and_diversifies_by_redundancy_alone(self):
        """All rows sharing the same incoming score (e.g. a plain lexical
        fallback with no dense scores) is a legitimate degenerate pool --
        _min_max_normalize's hi==lo guard means this must not raise, and
        selection falls back to pure redundancy avoidance."""
        rows = [{"id": 1, "score": 0.42}, {"id": 2, "score": 0.42}, {"id": 3, "score": 0.42}]
        embeds = {1: [1.0, 0.0], 2: [1.0, 0.0], 3: [0.0, 1.0]}
        result = mmr_select(rows, embeds, lam=0.5, k=2)
        assert [r["id"] for r in result] == [1, 3]


# --- recall() MMR gating -----------------------------------


class TestMmrGatingInRecall:
    async def test_fetch_embeddings_never_called_when_lever_is_off(self, db_session, monkeypatch):
        """MEMORY_MMR_LAMBDA unset (default 0.0): recall()'s gate must skip the
        embeddings fetch entirely -- the off-path costs exactly one float
        comparison. Monkeypatches fetch_embeddings_by_ids to blow up the test
        loudly if it's ever invoked, so a future regression that widens the
        gate can't pass silently."""
        monkeypatch.delenv("MEMORY_MMR_LAMBDA", raising=False)
        reset_settings_caches()

        async def _boom(*args: Any, **kwargs: Any) -> dict[Any, list[float]]:
            raise AssertionError("fetch_embeddings_by_ids must not be called when lever is off")

        monkeypatch.setattr(recall_mod, "fetch_embeddings_by_ids", _boom)

        assert await recall(get_memory_sessionmaker(), user_id="u1", query="postgres storage") == []


# --- Settings defaults (temporal filter flip + MMR lever) ---------------


class TestSettingsDefaults:
    def test_temporal_filter_default_is_now_on(self, monkeypatch):
        monkeypatch.delenv("MEMORY_TEMPORAL_FILTER", raising=False)
        assert MemorySettings().memory_temporal_filter is True

    def test_mmr_lambda_default_is_off(self, monkeypatch):
        monkeypatch.delenv("MEMORY_MMR_LAMBDA", raising=False)
        assert MemorySettings().memory_mmr_lambda == 0.0
