"""Tests for the RRF-fusion-score relevance fallback in apply_time_aware.

Closes a ranking defect: with no reranker configured, every row's
rerank_score was absent, so ranking collapsed to recency alone -- the RRF
fusion order never reached the final ranking. See
memtrunk_memory/retrieval/time_aware.py::apply_time_aware.
"""

from __future__ import annotations

import math

import pytest

from memtrunk_memory.retrieval.time_aware import apply_time_aware

_HOUR = 3600.0
_DAY = 86400.0


def _min_max(values: list[float]) -> list[float]:
    """Mirrors (unchanged) time_aware._min_max_normalize -- duplicated so test
    expectations aren't computed by calling the code under test."""
    if not values:
        return []
    lo, hi = min(values), max(values)
    return [0.0] * len(values) if hi == lo else [(v - lo) / (hi - lo) for v in values]


def _expected_scores(
    relevance: list[float], ages_seconds: list[float], recency_weight: float
) -> list[float]:
    base = _min_max(relevance)
    recencies = [1.0 - age_norm for age_norm in _min_max(ages_seconds)]
    return [b + recency_weight * r for b, r in zip(base, recencies)]


def test_fully_reranked_list_matches_old_formula_exactly():
    """Property 3 (no-op): every row has rerank_score, so the result must be
    byte-identical to the pre-fix formula -- min_max(rerank_score) + weight*recency."""
    rows = [
        {"id": 1, "rerank_score": 10.0, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 2, "rerank_score": 5.0, "ts": "2026-07-05T00:00:00.000Z"},
        {"id": 3, "rerank_score": 0.0, "ts": "2026-07-10T00:00:00.000Z"},
    ]
    ages = [10 * 86400.0, 6 * 86400.0, 1 * 86400.0]
    expected = dict(zip([1, 2, 3], _expected_scores([10.0, 5.0, 0.0], ages, 0.1)))

    result = apply_time_aware(rows, now="2026-07-11T00:00:00.000Z", recency_weight=0.1)

    assert [row["id"] for row in result] == [1, 2, 3]
    for row in result:
        assert row["score"] == pytest.approx(expected[row["id"]])


def test_all_zero_rerank_scores_still_take_rerank_branch():
    """Property 2: a legitimate all-0.0 cross-encoder output must not read as
    'absent'. A truthy `any(x for x in scores)` check would wrongly pick the
    fallback branch here since every value is falsy despite being present --
    fallback-by-"score" would order [2, 3, 1]; the correct rerank branch (all
    relevance equal at 0.0) leaves the stable incoming order [1, 2, 3] untouched."""
    rows = [
        {"id": 1, "rerank_score": 0.0, "score": 1.0, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 2, "rerank_score": 0.0, "score": 100.0, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 3, "rerank_score": 0.0, "score": 50.0, "ts": "2026-07-01T00:00:00.000Z"},
    ]

    result = apply_time_aware(rows, now="2026-07-11T00:00:00.000Z", recency_weight=0.0)

    assert [row["id"] for row in result] == [1, 2, 3]
    assert [row["score"] for row in result] == [0.0, 0.0, 0.0]


def test_rerank_score_wins_over_plumbed_score_when_both_present():
    """Property 1: rows carrying both keys use rerank_score, never a blend of the
    two scales. By rerank_score: 3 > 2 > 1. By the (disagreeing) plumbed score:
    1 > 3 > 2. The rerank order must win."""
    rows = [
        {"id": 1, "rerank_score": 1.0, "score": 100.0, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 2, "rerank_score": 5.0, "score": 1.0, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 3, "rerank_score": 10.0, "score": 50.0, "ts": "2026-07-01T00:00:00.000Z"},
    ]

    result = apply_time_aware(rows, now="2026-07-11T00:00:00.000Z", recency_weight=0.0)

    assert [row["id"] for row in result] == [3, 2, 1]


def test_mixed_rerank_presence_defaults_missing_to_zero():
    """Some rows reranked, some not (e.g. dropped by a reranker top_n cutoff) --
    the ones without a rerank_score contribute 0.0, exactly as before this fix,
    and a stray plumbed "score" on a rerank-less row is ignored (one scale only)."""
    rows = [
        {"id": 1, "rerank_score": 8.0, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 2, "score": 999.0, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 3, "rerank_score": 2.0, "ts": "2026-07-01T00:00:00.000Z"},
    ]

    result = apply_time_aware(rows, now="2026-07-11T00:00:00.000Z", recency_weight=0.0)

    assert [row["id"] for row in result] == [1, 3, 2]
    scores = {row["id"]: row["score"] for row in result}
    assert scores[1] == pytest.approx(1.0)
    assert scores[3] == pytest.approx(0.25)
    assert scores[2] == pytest.approx(0.0)


def test_fused_score_reaches_ranking_when_no_reranker_ran():
    """The fix: no row has a rerank_score anywhere (no
    reranker configured), so relevance falls back to the RRF fusion "score". Row
    1 has the higher fused score but is older; row 2 is more recent but fused
    lower. Pre-fix, relevance was always 0.0 here (no rerank_score anywhere), so
    recency alone decided and row 2 (more recent) ranked first -- the RRF order
    never reached the ranking. Fixed, the fused order reaches the ranking and
    row 1 wins despite being older."""
    rows = [
        {"id": 1, "score": 10.0, "ts": "2026-06-01T00:00:00.000Z"},
        {"id": 2, "score": 1.0, "ts": "2026-07-10T00:00:00.000Z"},
    ]

    result = apply_time_aware(rows, now="2026-07-11T00:00:00.000Z", recency_weight=0.1)

    assert result[0]["id"] == 1


def test_eval_replay_rows_without_any_score_key_rank_by_recency_only():
    """The eval sweep harness replays _finalize_recall against cached
    candidate output that predates the "score" key -- rows with neither
    rerank_score nor score must still rank by recency alone, unchanged."""
    rows = [
        {"id": 1, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 2, "ts": "2026-07-05T00:00:00.000Z"},
        {"id": 3, "ts": "2026-07-10T00:00:00.000Z"},
    ]
    ages = [10 * 86400.0, 6 * 86400.0, 1 * 86400.0]
    expected = dict(zip([1, 2, 3], _expected_scores([0.0, 0.0, 0.0], ages, 0.1)))

    result = apply_time_aware(rows, now="2026-07-11T00:00:00.000Z", recency_weight=0.1)

    assert [row["id"] for row in result] == [3, 2, 1]
    for row in result:
        assert row["score"] == pytest.approx(expected[row["id"]])


def test_now_none_preserves_order_with_rerank_scores():
    rows = [
        {"id": 1, "rerank_score": 5.0},
        {"id": 2, "rerank_score": 1.0},
        {"id": 3, "rerank_score": 10.0},
    ]

    result = apply_time_aware(rows, now=None, recency_weight=0.1)

    assert [row["id"] for row in result] == [1, 2, 3]
    expected = dict(zip([1, 2, 3], _min_max([5.0, 1.0, 10.0])))
    for row in result:
        assert row["score"] == pytest.approx(expected[row["id"]])


def test_now_none_preserves_order_with_fused_scores_only():
    rows = [
        {"id": 1, "score": 5.0},
        {"id": 2, "score": 1.0},
        {"id": 3, "score": 10.0},
    ]

    result = apply_time_aware(rows, now=None, recency_weight=0.1)

    assert [row["id"] for row in result] == [1, 2, 3]
    expected = dict(zip([1, 2, 3], _min_max([5.0, 1.0, 10.0])))
    for row in result:
        assert row["score"] == pytest.approx(expected[row["id"]])


# --- half-life recency FORM (memoryRecencyHalfLifeHours) ---------------------------
#
# half_life_hours selects WHICH function computes the recency term, not how strongly it is
# weighted. 0.0 (the shipped default) keeps the relative min-max form; a positive value
# switches to absolute exp(-ln2*dt/t_half) decay from each row's own age.


_NOW = "2026-07-11T00:00:00.000Z"


def _uniform_age_rows(days_old: int) -> list[dict[str, object]]:
    """Three rows of the SAME age, carrying no relevance key at all — so every row's final
    score IS its recency term at recency_weight=1.0, with nothing else mixed in."""
    ts = f"2026-07-{11 - days_old:02d}T00:00:00.000Z"
    return [{"id": i, "ts": ts} for i in (1, 2, 3)]


def test_half_life_zero_is_byte_identical_to_the_relative_form():
    """The regression bar for the whole feature: at the shipped 0.0 default every score
    must equal what the pre-half-life relative min-max formula produced, and passing 0.0
    explicitly must equal omitting the argument entirely."""
    rows = [
        {"id": 1, "rerank_score": 10.0, "ts": "2026-07-01T00:00:00.000Z"},
        {"id": 2, "rerank_score": 5.0, "ts": "2026-07-05T00:00:00.000Z"},
        {"id": 3, "rerank_score": 0.0, "ts": "2026-07-10T00:00:00.000Z"},
    ]
    ages = [10 * _DAY, 6 * _DAY, 1 * _DAY]
    expected = dict(zip([1, 2, 3], _expected_scores([10.0, 5.0, 0.0], ages, 0.1)))

    explicit = apply_time_aware(rows, now=_NOW, recency_weight=0.1, half_life_hours=0.0)
    defaulted = apply_time_aware(rows, now=_NOW, recency_weight=0.1)

    assert [row["id"] for row in explicit] == [1, 2, 3]
    for row in explicit:
        assert row["score"] == pytest.approx(expected[row["id"]])
    assert [r["score"] for r in explicit] == [r["score"] for r in defaulted]


def test_a_uniformly_old_batch_scores_uniformly_low_under_the_absolute_form():
    """The discrimination the relative form structurally cannot express: it always spends
    the full [0, 1] range on whatever set it is handed, so a year-old set still hands every
    row a full 1.0. Absolute decay reports the set as stale instead."""
    rows = _uniform_age_rows(days_old=8)

    absolute = apply_time_aware(rows, now=_NOW, recency_weight=1.0, half_life_hours=24.0)
    relative = apply_time_aware(rows, now=_NOW, recency_weight=1.0, half_life_hours=0.0)

    assert all(row["score"] < 0.01 for row in absolute), "8 half-lives must decay to ~0"
    assert all(row["score"] == pytest.approx(1.0) for row in relative), (
        "the relative form scores a uniform-age set 1.0 whatever its absolute age — the "
        "behaviour the half-life form exists to replace"
    )


def test_a_uniformly_fresh_batch_scores_uniformly_high_under_the_absolute_form():
    rows = _uniform_age_rows(days_old=0)

    absolute = apply_time_aware(rows, now=_NOW, recency_weight=1.0, half_life_hours=24.0)

    assert all(row["score"] == pytest.approx(1.0) for row in absolute)


def test_the_absolute_form_decays_by_exactly_one_half_per_half_life():
    """Names the formula, not just its shape: a row exactly one half-life old scores 0.5,
    two half-lives 0.25 — the property that makes the knob's unit ('hours') meaningful."""
    rows = [
        {"id": "now", "ts": _NOW},
        {"id": "one", "ts": "2026-07-10T00:00:00.000Z"},
        {"id": "two", "ts": "2026-07-09T00:00:00.000Z"},
    ]

    result = apply_time_aware(rows, now=_NOW, recency_weight=1.0, half_life_hours=24.0)

    scores = {row["id"]: row["score"] for row in result}
    assert scores["now"] == pytest.approx(1.0)
    assert scores["one"] == pytest.approx(0.5)
    assert scores["two"] == pytest.approx(0.25)


def test_the_absolute_form_matches_the_closed_form_for_mixed_ages():
    rows = [
        {"id": 1, "ts": "2026-07-10T00:00:00.000Z"},
        {"id": 2, "ts": "2026-07-08T12:00:00.000Z"},
        {"id": 3, "ts": "2026-06-11T00:00:00.000Z"},
    ]
    ages = [1 * _DAY, 2.5 * _DAY, 30 * _DAY]
    half_life = 72.0
    expected = {
        i: math.exp(-math.log(2.0) * age / (half_life * _HOUR)) for i, age in zip([1, 2, 3], ages)
    }

    result = apply_time_aware(rows, now=_NOW, recency_weight=1.0, half_life_hours=half_life)

    for row in result:
        assert row["score"] == pytest.approx(expected[row["id"]])


@pytest.mark.parametrize("half_life_hours", [0.0, 24.0])
def test_temporal_reasoning_still_zeroes_the_weight_under_both_forms(half_life_hours):
    """The question-type override sits on the WEIGHT, upstream of the form branch, so it
    must keep holding identically once a second form exists — otherwise switching the form
    silently re-arms the prior for exactly the questions it was zeroed for."""
    rows = [
        {"id": "old_relevant", "ts": "2020-01-01T00:00:00.000Z", "rerank_score": 5.0},
        {"id": "fresh_irrelevant", "ts": "2026-07-10T00:00:00.000Z", "rerank_score": 1.0},
    ]

    result = apply_time_aware(
        rows,
        now=_NOW,
        recency_weight=10.0,  # would otherwise swamp rerank_score entirely
        question_type="temporal-reasoning",
        half_life_hours=half_life_hours,
    )

    assert result[0]["id"] == "old_relevant"
    assert [row["score"] for row in result] == [1.0, 0.0], "relevance alone, no recency term"


@pytest.mark.parametrize("half_life_hours", [0.0, 24.0])
def test_now_none_still_skips_recency_entirely_under_both_forms(half_life_hours):
    """With no *now* there is no age to decay, so neither form may contribute a term —
    including the absolute one, whose exp(0)=1.0 at zero age would otherwise be a
    tempting default to add to every row."""
    rows = [
        {"id": 1, "rerank_score": 5.0},
        {"id": 2, "rerank_score": 1.0},
        {"id": 3, "rerank_score": 10.0},
    ]

    result = apply_time_aware(rows, now=None, recency_weight=1.0, half_life_hours=half_life_hours)

    assert [row["id"] for row in result] == [1, 2, 3]
    expected = dict(zip([1, 2, 3], _min_max([5.0, 1.0, 10.0])))
    for row in result:
        assert row["score"] == pytest.approx(expected[row["id"]])


def test_a_future_dated_row_is_clamped_to_full_freshness_not_amplified():
    """A negative age (clock skew between the capturing client and *now*) would make the
    exponent positive and hand that row an unbounded score — the term must stay in [0, 1]."""
    rows = [{"id": "future", "ts": "2026-07-12T00:00:00.000Z"}]

    result = apply_time_aware(rows, now=_NOW, recency_weight=1.0, half_life_hours=24.0)

    assert result[0]["score"] == pytest.approx(1.0)


def test_a_single_row_scores_full_freshness_under_relative_but_decays_under_absolute():
    """The single-row case is where the two forms diverge most starkly: min-max normalizing
    one age yields 0.0, so the relative form calls any lone row maximally fresh however old
    it is, while the absolute form reports its real age."""
    rows = [{"id": 1, "ts": "2026-06-11T00:00:00.000Z"}]  # 30 days old

    relative = apply_time_aware(rows, now=_NOW, recency_weight=1.0, half_life_hours=0.0)
    absolute = apply_time_aware(rows, now=_NOW, recency_weight=1.0, half_life_hours=24.0)

    assert relative[0]["score"] == pytest.approx(1.0)
    assert absolute[0]["score"] < 0.01


def test_the_absolute_form_can_reorder_against_the_relative_one():
    """Not merely a rescale: with relevance in play the two forms rank the same rows
    differently, which is what makes memoryRecencyWeight's calibration non-transferable.

    Both rows are ANCIENT relative to a 24h half-life, differing only in which is slightly
    less so. The relative form spends its full [0, 1] range on that gap regardless — it
    calls the 20-day row maximally fresh and lets a weak-but-'fresher' row outrank a
    relevant one. The absolute form scores both ~0, so relevance decides, which is the
    correct reading of two month-old rows under a one-day half-life.
    """
    rows = [
        {"id": "old_relevant", "rerank_score": 1.0, "ts": "2026-06-11T00:00:00.000Z"},
        {"id": "less_old_weak", "rerank_score": 0.0, "ts": "2026-06-21T00:00:00.000Z"},
    ]

    relative = apply_time_aware(rows, now=_NOW, recency_weight=2.0, half_life_hours=0.0)
    absolute = apply_time_aware(rows, now=_NOW, recency_weight=2.0, half_life_hours=24.0)

    assert relative[0]["id"] == "less_old_weak"
    assert absolute[0]["id"] == "old_relevant"
