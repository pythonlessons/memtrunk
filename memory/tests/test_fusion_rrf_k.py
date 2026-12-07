"""The constant of the reciprocal rank fusion: its setting, its fingerprint tail and its effect.

The settings class keeps 60, so the HTTP service ranks as it did before. The local engine rule
(``tests/test_local_recall_defaults.py``) raises it to 10.
"""

from __future__ import annotations

import random
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from memtrunk_memory.retrieval import recall
from memtrunk_memory.retrieval.fusion import reciprocal_rank_fusion
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.settings import MemorySettings, get_memory_settings
from tests.settings_support import reset_settings_caches

Ranked = list[list[tuple[int, float]]]


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMORY_FUSION_RRF_K", raising=False)
    reset_settings_caches()


def _fingerprint(k: int | None = None) -> str:
    if k is not None:
        get_memory_settings().memory_fusion_rrf_k = k
    return recall.effective_recall_config_fingerprint()


def test_the_setting_class_default_is_the_value_the_fusion_always_had() -> None:
    assert MemorySettings(_env_file=None).memory_fusion_rrf_k == 60
    assert reciprocal_rank_fusion.__kwdefaults__["k"] == 60


def test_the_env_name_sets_the_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "25")
    assert MemorySettings(_env_file=None).memory_fusion_rrf_k == 25


def test_the_fingerprint_is_byte_identical_at_sixty_and_names_any_other_constant() -> None:
    baseline = _fingerprint()
    assert "rrfK" not in baseline
    assert _fingerprint(60) == baseline
    assert _fingerprint(10) == f"{baseline};rrfK=10"
    assert _fingerprint(200) == f"{baseline};rrfK=200"


def test_the_fusion_tail_keeps_the_pinned_order_of_the_other_tails() -> None:
    knob_store._cache = {"memoryInblockDedupThreshold": 0.92, "memoryRecencyWeight": 0.3}
    knob_store._normalized_cache = None
    at_default = _fingerprint()
    assert at_default.endswith(";inblockDedup=0.92;recencyWeight=0.3")
    changed = _fingerprint(10)
    assert changed.endswith(";inblockDedup=0.92;rrfK=10;recencyWeight=0.3")
    assert changed.replace(";rrfK=10", "") == at_default


def _lists_where_the_constant_matters() -> Ranked:
    """Item 100 leads the first list only. Item 200 sits at rank 20 of both lists."""
    first = [(100, 1.0)] + [(n, 1.0) for n in range(1, 19)] + [(200, 1.0)]
    second = [(n, 1.0) for n in range(101, 119)] + [(1, 1.0), (200, 1.0)]
    return [first, second]


def _reference(lists: Ranked, k: int) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, (item_id, _score) in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def test_the_default_constant_gives_the_result_of_the_formula_with_sixty() -> None:
    lists = _lists_where_the_constant_matters()
    assert reciprocal_rank_fusion(lists) == _reference(lists, 60)
    assert reciprocal_rank_fusion(lists, k=60) == reciprocal_rank_fusion(lists)


def test_a_smaller_constant_gives_the_head_of_one_list_more_weight() -> None:
    lists = _lists_where_the_constant_matters()
    order_at_sixty = [item_id for item_id, _score in reciprocal_rank_fusion(lists, k=60)]
    order_at_ten = [item_id for item_id, _score in reciprocal_rank_fusion(lists, k=10)]
    assert order_at_sixty.index(200) < order_at_sixty.index(100)
    assert order_at_ten.index(100) < order_at_ten.index(200)
    assert order_at_sixty != order_at_ten


@pytest.mark.parametrize("seed", range(5))
def test_the_fused_order_at_sixty_equals_the_formula_for_random_lists(seed: int) -> None:
    rng = random.Random(seed)
    lists: Ranked = [
        [(item_id, 0.0) for item_id in rng.sample(range(60), rng.randint(0, 40))] for _ in range(3)
    ]
    assert reciprocal_rank_fusion(lists, k=60) == _reference(lists, 60)


async def test_the_main_recall_passes_the_setting_to_the_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def spy(ranked_lists: Ranked, *, k: int, weights: list[float] | None = None) -> Any:
        captured["k"] = k
        return []

    monkeypatch.setattr(recall, "reciprocal_rank_fusion", spy)
    get_memory_settings().memory_fusion_rrf_k = 10
    await _run_recall(monkeypatch)
    assert captured["k"] == 10
    get_memory_settings().memory_fusion_rrf_k = 60
    await _run_recall(monkeypatch)
    assert captured["k"] == 60


async def _run_recall(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall, "get_embedder", lambda: MagicMock(embed_query=lambda _t: [0.1] * 8))
    monkeypatch.setattr(recall, "current_embedder_model", lambda: "m")
    for name in ("dense_search", "concept_search", "lexical_search"):
        monkeypatch.setattr(recall, name, AsyncMock(return_value=[]))
    monkeypatch.setattr(recall, "fetch_memories", AsyncMock(return_value={}))
    monkeypatch.setattr(recall, "rerank_rows", lambda _q, rows, _r, chunk_text_by_id=None: rows)
    monkeypatch.setattr(recall, "parse_time_window", lambda _q, *, now: None)
    await recall.recall(MagicMock(), user_id="u1", query="what happened", now="2026-07-28T10:00Z")
