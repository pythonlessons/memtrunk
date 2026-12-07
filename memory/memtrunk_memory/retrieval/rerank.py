"""Cross-encoder reranking over the fused candidate set.

Sits after ``fusion.reciprocal_rank_fusion`` and before ``time_aware.apply_time_aware``
in ``memory/retrieval/recall.py``'s pipeline.
"""

from __future__ import annotations

import re
from typing import Any

from ..clients.embedder_client import Reranker
from ..shared.runtime_config import bool_setting, get_settings, int_setting, optional_int_setting

# Terminates on ./!/? followed by whitespace-or-end. Deliberately simple -- no
# abbreviation handling (an "e.g." or "Mr." splits early) and no NLP dependency;
# good enough for a scoring-only truncation and never raises or returns empty.
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


def _first_sentence(text: str) -> str:
    """First sentence of *text* (terminator included), or the whole string if no
    terminator is found."""
    return text[: match.start() + 1] if (match := _SENTENCE_END_RE.search(text)) else text


def effective_rerank_max_chars() -> int:
    """Effective per-pair document cap: admin server setting first, env fallback.

    ``lo=0`` is load-bearing — the clamp binds the env default too, and
    ``MEMORY_RERANK_MAX_CHARS=0`` means "no cap", so a floor of 1 would truncate
    every document to a single character on such a deployment. ``hi`` is the
    observed longest ``session_memory`` row, so a deliberate env choice is never
    silently re-truncated. A stored 0 means "inherit the deployment default"
    (the resolver's ``replace`` policy is ``admin or env_default``).
    """
    return int_setting(
        "memoryRerankMaxChars",
        env_default=get_settings().memory_rerank_max_chars,
        lo=0,
        hi=65536,
    )


def effective_rerank_summary_max_chars() -> int:
    """Effective scoring-only cap for ``role="summary"`` rows; 0 = no summary cap.

    ``optional_int_setting``, not ``int_setting``: 0 turns the cap off AND is the shipped
    env default, so under ``admin or env_default`` an operator who stored 0 to switch the
    cap back off would be indistinguishable from one who never touched it. ``hi`` matches
    ``effective_rerank_max_chars``' — the all-rows cap this layers on top of.
    """
    return optional_int_setting(
        "memoryRerankSummaryMaxChars",
        env_default=get_settings().memory_rerank_summary_max_chars,
        lo=0,
        hi=65536,
    )


def effective_rerank_summary_first_sentence() -> bool:
    """Whether a ``role="summary"`` row is scored on its lead sentence alone.

    ``bool_setting``'s strict-identity read already gives a stored ``False`` its own
    meaning, so no ``optional`` twin is needed the way the char cap above needs one.
    """
    return bool_setting(
        "memoryRerankSummaryFirstSentence",
        default=get_settings().memory_rerank_summary_first_sentence,
    )


def effective_rerank_chunk_aware() -> bool:
    """Whether a chunk-won row is scored on its own chunk text instead of its parent.

    Lives here rather than beside the pool knobs in recall.py even though recall.py is
    what reads it: the effect is entirely inside ``rerank_rows``' ``_doc_text``, which is
    what makes this knob — unlike ``effective_rerank_top_n`` — genuinely inert while
    ``get_reranker()`` returns None (the chunk map is still built and passed; nothing
    reads it).
    """
    return bool_setting("memoryRerankChunkAware", default=get_settings().memory_rerank_chunk_aware)


def rerank_rows(
    query: str,
    rows: list[dict[str, Any]],
    reranker: Reranker | None,
    *,
    text_key: str = "content",
    chunk_text_by_id: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Reorder *rows* best-first by cross-encoder relevance to *query*.

    Identity passthrough (rows returned UNCHANGED, same order, no new key) when
    *reranker* is None or *rows* is empty — the rerank stage is optional and fails
    open. Otherwise each row is copied with a ``rerank_score`` key added (fastembed's
    raw, unnormalized cross-encoder logit — can be negative; higher is better) and
    the copies are sorted best-first, so ``time_aware.apply_time_aware`` can later
    min-max normalize ``rerank_score`` downstream.

    *chunk_text_by_id* (rerank chunk awareness, gated by
    ``memory_rerank_chunk_aware`` — default None/off) optionally scores a row on
    its winning chunk's own text instead of its (``memory_rerank_max_chars``-
    truncated) parent content: a long memory whose matching passage sits past
    the truncation cap in its parent but inside its chunk is still visible to
    the cross-encoder. Scoring-only — the returned row's own *text_key* value
    (the full parent) is never touched, so the leak-free guarantee (the
    injected/returned memory is always the full parent) holds unchanged.

    Digest rows (``role == "summary"``) additionally get a SCORING-only cost cut:
    measured, summary rows are a small share of a recall pool by row count but most of
    its rerank char volume (a digest is far longer than a fact), and cross-encoder
    cost is ~linear in tokens/pair, so trimming only the summary side cuts rerank
    volume substantially. Precedence for a ``role == "summary"`` row, applied to whatever
    text the chunk_text_by_id override above already resolved: first
    ``memory_rerank_summary_first_sentence`` (if on), then
    ``memory_rerank_summary_max_chars`` (if > 0), then the all-rows
    ``memory_rerank_max_chars`` cap. Non-summary rows are completely unaffected by
    either summary knob. Both default off, so this is byte-identical to
    pre-existing behavior until set — digests stay fully retrievable and fully
    injected either way; only what the cross-encoder scores them on changes.
    """
    if reranker is None or not rows:
        return rows

    # Optionally cap document length per pair — quadratic attention
    # over ~1KB snippets dominates CPU rerank cost, and the snippet lead carries
    # most of the relevance signal. Admin-tunable (Memory page) with env fallback;
    # 0 still means no cap on the env side (the previous behavior).
    max_chars = effective_rerank_max_chars()
    summary_max_chars = effective_rerank_summary_max_chars()
    summary_first_sentence = effective_rerank_summary_first_sentence()

    def _doc_text(row: dict[str, Any]) -> str:
        text = row[text_key]
        if chunk_text_by_id is not None:
            override = chunk_text_by_id.get(row["id"])
            if override is not None:
                text = override
        if row.get("role") == "summary":
            if summary_first_sentence:
                text = _first_sentence(text)
            if summary_max_chars > 0:
                text = text[:summary_max_chars]
        return text[:max_chars] if max_chars > 0 else text

    docs = [_doc_text(row) for row in rows]
    scores = reranker.rerank(query, docs)
    scored = [{**row, "rerank_score": float(score)} for row, score in zip(rows, scores)]
    scored.sort(key=lambda row: row["rerank_score"], reverse=True)
    return scored
