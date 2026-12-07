"""Reciprocal Rank Fusion over N ranked lists.

Pure function, no I/O — combines the lexical/dense/concept-graph rankings from
``memory/repositories/session_memory.py`` into a single best-first ranking, consumed by
``memory/retrieval/recall.py`` before the cross-encoder rerank stage
(``memory/retrieval/rerank.py``).
"""

from __future__ import annotations


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse *ranked_lists* (each already best-first ``(id, score)`` pairs) into one
    best-first ``(id, fused_score)`` ranking via Reciprocal Rank Fusion.

    Uses each list's 1-based RANK POSITION, not its raw score — the standard RRF
    convention (Cormack et al. 2009) that lets lists on incomparable scales (BM25,
    cosine similarity, shared-concept counts) combine fairly:
    ``fused_score(id) = sum(w_i / (k + rank_i(id)) for every list i containing id)``.
    An id missing from a list contributes 0 for that list. Ties are broken by
    insertion order (Python's stable sort over dict-insertion order — first list,
    then rank within that list), so output is deterministic for identical input.

    *weights* optionally weights each list's contribution — a tunable
    stream mix in the style of the open-source agentmemory project. None (the
    default) means every list weighs 1.0, which is byte-identical to the earlier
    unweighted behavior.
    A weights list shorter than *ranked_lists* pads with 1.0; extra entries are
    ignored. Weights are used as-is (no normalization) — RRF ordering only
    depends on their ratios.
    """
    scores: dict[int, float] = {}
    for list_index, ranked in enumerate(ranked_lists):
        weight = 1.0
        if weights is not None and list_index < len(weights):
            weight = weights[list_index]
        if weight == 0.0:
            continue
        for rank, (item_id, _score) in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
