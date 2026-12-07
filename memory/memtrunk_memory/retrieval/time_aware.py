"""Type-aware recency rescoring over reranked candidates.

Runs after ``rerank.rerank_rows`` in ``memory/retrieval/recall.py``'s pipeline.
Pure, no I/O.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

_LN2 = math.log(2.0)


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _min_max_normalize(values: list[float]) -> list[float]:
    """Min-max normalize to [0, 1]; a constant (or empty) list normalizes to all 0.0."""
    if not values:
        return []
    lo, hi = min(values), max(values)
    return [0.0] * len(values) if hi == lo else [(v - lo) / (hi - lo) for v in values]


def _recency_terms(ages_seconds: list[float], half_life_hours: float) -> list[float]:
    """Per-row recency term in [0, 1] under whichever FORM *half_life_hours* selects.

    ``<= 0.0`` (the shipped default) is the RELATIVE form: each age min-max normalized
    against every other age in the same returned set, inverted — the freshest row always
    scores 1.0 and the oldest always 0.0, whatever the absolute ages are. A constant-age
    (or single-row) set normalizes to all-0.0 age, so every row scores 1.0.

    ``> 0.0`` is the ABSOLUTE form: ``exp(-ln2 * dt / t_half)`` from each row's OWN age, so
    a uniformly-old set scores uniformly near 0 and a uniformly-fresh one uniformly near 1
    — the discrimination the relative form structurally cannot express, since it always
    spends the full [0, 1] range on whatever set it is handed. The two forms put the term
    on different scales, so ``memoryRecencyWeight``'s calibration does NOT carry across the
    switch; retune the pair together.
    """
    if half_life_hours <= 0.0:
        return [1.0 - age_norm for age_norm in _min_max_normalize(ages_seconds)]
    decay = _LN2 / (half_life_hours * 3600.0)
    return [math.exp(-decay * max(age, 0.0)) for age in ages_seconds]


def _access_strength(row: dict[str, Any], now_dt: datetime) -> float:
    """Bounded [0, 1] retrieval-strength from the row's access history
    (the open-source agentmemory project's sigma term): half recency-of-last-access
    (1/days-since, so a just-used memory scores ~1), half capped frequency
    (log-scaled access count). Rows never accessed score 0."""
    count = int(row.get("accessCount") or 0)
    last = row.get("lastAccessedAt")
    if count <= 0 or not last:
        return 0.0
    try:
        days = max((now_dt - _parse_iso(last)).total_seconds() / 86400.0, 0.0)
    except ValueError:
        return 0.0
    recency_of_access = 1.0 / max(1.0, days)
    frequency = min(1.0, math.log1p(count) / math.log1p(20))
    return 0.5 * recency_of_access + 0.5 * frequency


def apply_time_aware(
    rows: list[dict[str, Any]],
    *,
    now: str | None,
    recency_weight: float,
    question_type: str | None = None,
    access_weight: float = 0.0,
    half_life_hours: float = 0.0,
) -> list[dict[str, Any]]:
    """Blend a relevance term with a type-aware recency prior; return best-first.

    ``score = min_max_normalize(relevance) + effective_recency_weight * recency``,
    where ``recency`` is each row's ``ts`` age-relative-to-*now*, in whichever FORM
    *half_life_hours* selects (``_recency_terms``): 0.0, the default, keeps the relative
    min-max form this has always used (freshest row in the set -> 1.0, oldest -> 0.0;
    older is always lower); a positive value switches to absolute half-life decay from
    each row's own age. *relevance* is single-scale across the whole list: when
    any row carries a non-null ``rerank_score``, every row's relevance is its
    ``rerank_score`` (0.0 where absent) -- unchanged from the cross-encoder path. When
    no row has one (rerank stage skipped, e.g. no reranker configured), relevance
    falls back to each row's incoming fused ``score`` (0.0 where absent), so the RRF
    fusion order still reaches the ranking instead of collapsing to recency alone.

    Per LongMemEval-S findings, a
    blanket recency prior HELPS knowledge-update-style questions but HURTS
    temporal-reasoning ones (the answer often hinges on an OLDER turn) — so
    *recency_weight* is forced to 0 whenever *question_type* is exactly
    ``"temporal-reasoning"``; every other value (including None) uses the configured
    weight unchanged.

    ``now=None`` skips recency entirely (nothing to compare ``ts`` against): rows
    keep their incoming order, and ``score`` is just each row's normalized
    relevance term (normalization is a monotonic transform, so it cannot itself
    change the order rows arrived in).
    """
    if not rows:
        return []

    rerank_scores = [row.get("rerank_score") for row in rows]
    if any(score is not None for score in rerank_scores):
        relevance = [float(score) if score is not None else 0.0 for score in rerank_scores]
    else:
        relevance = [float(row.get("score") or 0.0) for row in rows]
    base = _min_max_normalize(relevance)
    scored = [{**row, "score": b} for row, b in zip(rows, base)]
    if now is None:
        return scored

    effective_weight = 0.0 if question_type == "temporal-reasoning" else recency_weight
    now_dt = _parse_iso(now)
    ages = [(now_dt - _parse_iso(row["ts"])).total_seconds() for row in rows]
    recencies = _recency_terms(ages, half_life_hours)

    for row, recency in zip(scored, recencies):
        row["score"] += effective_weight * recency
        if access_weight > 0.0:
            row["score"] += access_weight * _access_strength(row, now_dt)

    scored.sort(key=lambda row: row["score"], reverse=True)
    return scored
