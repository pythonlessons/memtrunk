"""Set-level complementarity selection over the pipeline's ranked candidates.

Sits at the same hook as ``mmr.mmr_select`` (``recall.py``'s ``_finalize_recall``,
between the per-session cap and the top-k slice) and answers the same question —
"which SET of rows, not which best rows individually" — but it is not a
reparameterised MMR. Three deliberate differences, each a response to something
measured about this pipeline:

1. **It runs even when the pool fits inside k.** ``mmr_select`` short-circuits on
   ``len(rows) <= k`` and returns the pool untouched, which at this hook is
   essentially always true: the pool arrives capped at
   ``max(memory_rerank_top_n, memory_recall_k)`` = 150 while ``k`` is
   ``memory_recall_k`` = 150 (the former default was 15, and the eval's deep-k retrieval
   track used 50). That guard is
   why MMR measured byte-identical at every lambda. Its premise — that a selection
   which cannot change the SET cannot matter — does not hold here: ORDER is the
   output. ``recall_all@5`` scores the top 5 of a result (15 rows at the former default),
   and the injection block packs rows best-first into a char budget, so promoting
   distinct evidence from rank 9 to rank 4 changes both even though the set is identical.

2. **Relevance is the pipeline's RANK, not its score.** By the time rows reach this
   hook ``score`` has already been min-max normalised twice — once in
   ``time_aware.apply_time_aware`` (which pins the pool's worst rerank row at exactly
   0.0) and again inside ``mmr_select``. So MMR's relevance term annihilates the
   bottom of the pool by construction and stretches whatever spread the pool happens
   to have, which means one lambda means different things on different queries. The
   monotone transform preserved through all of that is the ORDER, so relevance here
   is ``1 / (1 + rank)``: scale-free, never zero, and identical whether or not the
   reranker ran.

3. **Redundancy discounts relevance multiplicatively**, ``rel × (1 - beta × sim)``,
   rather than being subtracted from it. A row 95% redundant with something already
   selected keeps 5% of ITS OWN relevance (at ``beta`` 1.0) whatever the pool's score
   spread is; an additive penalty is a fixed quantity subtracted from a rescaled
   quantity, so its bite depends on that spread.

Together those give ``beta`` a closed-form meaning an operator can reason about:
harmonic relevance makes rank *i* worth ``1/(1+i)``, so the row at rank 1 is demoted
below rank 2 exactly when ``beta × sim > 1/3``, below rank 5 when ``beta × sim >
2/3``. beta=0.5 therefore needs cosine > 0.67 to reorder the head, beta=0.9 needs
> 0.37. beta=0 is the exact identity, and a pool whose rows are mutually dissimilar
is returned in its incoming order for ANY beta (relevance alone is strictly
decreasing in rank) — the operator is buying reordering of redundant heads only.

Pure, no I/O, no settings reads — the caller supplies every input, as with mmr.py.
Cost is O(n×k) dot products of dim 384 plus n normalisations; at the former default pool
size (n <= 15) that was ~1 ms, against the 100-300 ms cross-encoder immediately
upstream. The shipped pool is now 150 rows and the cost was not measured again.
"""

from __future__ import annotations

import math
from typing import Any


def _unit(vector: list[float] | None) -> list[float] | None:
    """*vector* scaled to length 1, or None when it is missing/empty/zero-norm.

    Normalising once up front turns every pairwise cosine below into a plain dot
    product — the greedy loop compares each remaining row against each new pick, so
    the norms would otherwise be recomputed O(n×k) times instead of O(n).
    """
    if not vector:
        return None
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else None


def _similarity(a: list[float] | None, b: list[float] | None) -> float:
    """Cosine between two PRE-NORMALISED vectors, rectified at 0.

    A missing vector scores 0.0 — unprovable redundancy is treated as none, so a row
    the embedder never reached is neither demoted nor able to demote others.
    Rectifying keeps a negative cosine from becoming a redundancy BONUS
    (``1 - beta × -0.2`` > 1 would score an anti-correlated row above its own
    relevance, inventing rank out of nothing).
    """
    if a is None or b is None:
        return 0.0
    return max(0.0, sum(x * y for x, y in zip(a, b)))


def select_complementary(
    rows: list[dict[str, Any]],
    embeddings_by_id: dict[Any, list[float]],
    *,
    beta: float,
    k: int,
) -> list[dict[str, Any]]:
    """Greedily re-select up to *k* of *rows* to maximise EVIDENCE COVERAGE.

    *rows* arrive best-first from the pipeline; *embeddings_by_id* maps ``row["id"]``
    to that row's stored vector (ids absent from it are handled, see ``_similarity``).

    Each slot takes the row maximising ``(1 / (1 + rank)) × (1 - beta × redundancy)``,
    where ``redundancy`` is the row's greatest similarity to anything already
    selected (0.0 for the first pick, so rank 0 is always chosen first and the
    top-1 anchor cannot move). Ties break toward the earlier pipeline rank —
    ``max()`` keeps the first-encountered maximum and candidates are scanned in
    incoming order.

    Returns *rows* unchanged when ``beta <= 0`` or fewer than 2 rows are given.
    ``beta > 1`` clamps to 1.0, where a perfect duplicate's value drops to exactly 0.
    Unlike ``mmr.mmr_select`` there is NO ``len(rows) <= k`` short-circuit: the
    reordering is the point (see the module docstring).
    """
    if beta <= 0.0 or len(rows) < 2:
        return rows
    beta = min(beta, 1.0)

    vectors = [_unit(embeddings_by_id.get(row["id"])) for row in rows]
    relevance = [1.0 / (1.0 + rank) for rank in range(len(rows))]
    redundancy = [0.0] * len(rows)

    remaining = list(range(len(rows)))
    selected: list[int] = []
    while remaining and len(selected) < k:
        best = max(remaining, key=lambda i: relevance[i] * (1.0 - beta * redundancy[i]))
        selected.append(best)
        remaining.remove(best)
        for i in remaining:
            redundancy[i] = max(redundancy[i], _similarity(vectors[i], vectors[best]))

    return [rows[i] for i in selected]


__all__ = ["select_complementary"]
