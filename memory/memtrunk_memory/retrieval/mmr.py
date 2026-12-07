"""Maximal Marginal Relevance (MMR) diversity re-selection over the
pipeline's already-ranked candidate rows.

Applied (optionally, gated on ``memory_mmr_lambda > 0``) inside
``memory/retrieval/recall.py``'s ``_finalize_recall``, between the per-session
diversity cap and the top-k slice. Pure, no I/O, no settings reads -- the
caller decides whether to invoke this at all and supplies every input.

Lever honesty: at that hook the rerank slice is
``max(memory_rerank_top_n, memory_recall_k)`` rows wide (150 by default,
because ``memory_rerank_top_n`` is a floor and not a cap), and the
per-session cap can shrink it further. ``k`` defaults to
``memory_recall_k`` (150) -- so ``len(rows) <= k`` is true on a default
call, and the no-op guard below fires before any reordering happens. MMR
reorders only when ``k`` is below the number of rows. That happens when a
caller sends a smaller ``k``, or when ``memory_rerank_top_n`` is above
``memory_recall_k``.
Measured on the LoCoMo full-1540 e2e track at lam 0.3/0.5/0.7: output
byte-identical to lam=0 (the shipped default). The lever itself is
correct and tested; it is just structurally inert on a default call at
this call site. Making it bite there would mean re-hooking one stage
upstream, over the fused candidate list, which can hold more rows than
this trimmed final pool -- not attempted here.
"""

from __future__ import annotations

import math
from typing import Any


def _min_max_normalize(values: list[float]) -> list[float]:
    """Min-max normalize to [0, 1]; a constant (or empty) list normalizes to all 0.0."""
    if not values:
        return []
    lo, hi = min(values), max(values)
    return [0.0] * len(values) if hi == lo else [(v - lo) / (hi - lo) for v in values]


def _cosine(a: list[float] | None, b: list[float] | None) -> float:
    """Cosine similarity; 0.0 if either vector is missing/empty/zero-norm."""
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def mmr_select(
    rows: list[dict[str, Any]],
    embeddings_by_id: dict[Any, list[float]],
    *,
    lam: float,
    k: int,
) -> list[dict[str, Any]]:
    """Greedily re-select up to *k* of *rows* trading relevance for diversity.

    Sim1 (relevance) is each row's incoming pipeline ``score``, min-max
    normalized over the whole pool -- NOT a fresh query-doc cosine -- so
    ``lam=1.0`` degenerates to the incoming (already best-first) order
    exactly. Sim2 (redundancy) is cosine similarity between rows' stored
    embeddings, looked up in *embeddings_by_id* by ``row["id"]``; a row
    missing an embedding contributes 0.0 similarity in both directions
    (still selectable purely on relevance).

    Each remaining slot picks the row maximizing ``lam * Sim1(d) - (1 - lam)
    * max(Sim2(d, s) for s in selected)`` (the first pick is just the
    highest Sim1). Ties break on earlier pipeline order -- ``max()`` keeps
    the first-encountered maximum and candidates are always scanned in
    incoming order, so this falls out for free.

    No-ops (returns *rows* unchanged, no reorder) when ``lam <= 0`` or
    ``len(rows) <= k``. ``lam > 1`` clamps to 1.0.
    """
    if lam <= 0 or len(rows) <= k:
        return rows
    lam = min(lam, 1.0)

    sim1 = _min_max_normalize([float(row.get("score", 0.0)) for row in rows])
    embeds = [embeddings_by_id.get(row["id"]) for row in rows]

    def _mmr_score(i: int, selected: list[int]) -> float:
        redundancy = max((_cosine(embeds[i], embeds[j]) for j in selected), default=0.0)
        return lam * sim1[i] - (1 - lam) * redundancy

    remaining = list(range(len(rows)))
    selected: list[int] = []
    while remaining and len(selected) < k:
        best = max(remaining, key=lambda i: _mmr_score(i, selected))
        selected.append(best)
        remaining.remove(best)

    return [rows[i] for i in selected]


__all__ = ["mmr_select"]
