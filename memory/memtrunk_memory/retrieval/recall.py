"""Hybrid recall() orchestrator.

lexical + dense + concept-graph search -> Reciprocal Rank Fusion -> cross-encoder
rerank -> type-aware time rescoring -> per-session diversity cap -> top-k.

Ownership-scoped: every repository call passes user_id; an id belonging to another
user (or that doesn't exist) is simply absent from the result — no cross-user
existence oracle, mirroring ``get_session_messages``.

Fully fail-open: an empty/whitespace query, a missing embedder/reranker, or any
repository/DB error all degrade to an empty list rather than raising — recall is
best-effort retrieval, never a hard dependency of whatever calls it.

recall() itself is unconditional — it does NOT check memoryInjectionEnabled or
user.memoryEnabled; that gating belongs to the caller (the injection path,
and the optional debug route).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Collection, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

# Absolute on purpose: relatively importing the top-level metrics module from inside a
# memory/ subpackage can silently resolve to a memory-local `metrics`.
from ..shared.platform import metrics

from ..shared.models import MEMORY_TIERS
from ..repositories.session_memory import (
    concept_search,
    dense_search,
    dense_search_chunks,
    fetch_age_excluded_ids,
    fetch_embeddings_by_ids,
    fetch_in_window,
    fetch_memories,
    fetch_session_turns,
    lexical_search,
)
from ..shared.platform.logs import logger
from ..clients.embedder_client import (
    current_embedder_model,
    effective_reranker_provider,
    get_embedder,
    get_reranker,
)

# `metrics` above is the Prometheus module; this is the tenant-keyed in-process
# ring buffer — distinct bound names so neither shadows the other.
from ..observability import recall_metrics as memory_metrics
from ..shared import recall_timing
from ..shared._recall_executor import run_on_recall_executor
from ..shared.chunking import chunking_enabled
from ..shared.project_scope import ProjectInjectScope
from ..shared.recall_suppression import (
    RecallSuppressionScope,
    effective_recall_suppress_min_neutral,
)
from ..shared.row_class import classify_row
from ..shared.runtime_config import (
    bool_setting,
    get_settings,
    inblock_dedup_threshold,
    int_setting,
    optional_float_setting,
    optional_int_setting,
    recall_exclude_digested_raw_days,
    recall_exclude_subagent_working_days,
)
from ..shared.settings import MemorySettings
from .candidate_scorer import (
    CandidateScorer,
    effective_candidate_scorer_provider,
    get_candidate_scorer,
)
from .complementarity import select_complementary
from .fusion import reciprocal_rank_fusion
from .mmr import mmr_select
from .query_construction import is_multi_hop_shaped
from .rerank import effective_rerank_chunk_aware, rerank_rows
from .temporal import parse_time_window
from .time_aware import apply_time_aware

# How many top ids (from the union of lexical + dense results) seed the
# concept-graph expansion — not a tunable setting, just an internal fan-out cap.
_CONCEPT_SEED_COUNT = 5

# How old an own-session row must be before the self-exclusion drop's fallback may
# re-admit it. The drop exists so a session never recalls back content it captured SECONDS
# earlier and can still read in its own context window; past this age that turn has been
# compacted out of the window and is no longer something the session can already see.
# 1800 s is `memory_consolidation_idle_sec`'s own default (config.py) — the point at which
# the rest of the subsystem already treats a session's working turns as a closed,
# compressible episode — so both agree on when "it just said that" stops being true.
# A fixed safety constant rather than an admin knob: it only ever narrows a fallback that
# fires when the alternative is returning nothing at all.
_SELF_EXCLUSION_FALLBACK_AGE_SECONDS = 1800.0
_SUBAGENT_SESSION_KIND = "subagent"
# Row keys recall() reads for the fallback and never returns: the admin recall route serializes
# the returned rows as they are.
_INTERNAL_ROW_KEYS = frozenset({"agentId", "sessionKind"})


def effective_recall_k() -> int:
    """Effective top-k: admin server setting first, env fallback. A stored 0 inherits.

    Read at BOTH sites k governs — the candidate-pool width in ``_recall_candidates``
    and the final slice in ``_finalize_recall`` — because resolving only one leaves the
    knob half-live: a raised k that never widens the pool has nothing to slice.
    ``hi`` is 200, above the shipped default of 150.
    """
    return int_setting("memoryRecallK", env_default=get_settings().memory_recall_k, lo=1, hi=200)


_DEFAULT_RECENCY_WEIGHT: float = MemorySettings.model_fields["memory_recency_weight"].default
_DEFAULT_FUSION_RRF_K: int = MemorySettings.model_fields["memory_fusion_rrf_k"].default


def effective_recall_config_fingerprint() -> str:
    """Retrieval-owned fragment of the memory-injection-quality instrument's
    per-event ``configFingerprint``: recall k and the reranker's EFFECTIVE
    resolution. ``recall_injection.py`` (memory/injection/) cannot read
    ``effective_reranker_provider()`` itself — resolving it touches
    ``clients.embedder_client``, an edge the subpackage dependency graph grants
    retrieval but not injection — so retrieval answers the question and injection
    appends only the fields it owns (injection char budget, abstain flag/floor).
    ``effective_reranker_provider()`` (never the raw, possibly tri-state-null
    ``memoryRerankerEnabled`` setting) is deliberate: a typical deployment stores that key
    null, where only the effective resolution is a meaningful provider name.

    The recency HALF-LIFE is always carried: it selects the FORM of the recency term, so two
    events with different half-lives were scored by different functions and must not compare
    as one config.

    The age/class exclusion days are appended as ``;excl=sw<N>,dr<M>`` only when either is
    non-zero, for the same reason: they change WHICH ROWS ENTER the pool. Both at 0 (the
    default) leaves the fingerprint byte-identical to a build without the knobs.

    ``;inblockDedup=<t>`` follows them and appears only when the near-duplicate drop is on
    (threshold above 0).

    ``;rrfK=<k>`` follows it and appears only when the fusion constant differs from its declared
    default. The constant sets how the three streams mix, so two events with different constants
    ranked differently. It comes before the recency weight so that tail stays last.

    ``;recencyWeight=<w>`` closes the string and appears only when the effective recency
    weight differs from its declared default. The weight scales the term that the half-life
    selects, so two events with different weights were ranked differently. Appending it only
    off the default keeps every stored default fingerprint unchanged.
    """
    fingerprint = (
        f"k={effective_recall_k()};reranker={effective_reranker_provider()}"
        f";recencyHalfLifeHours={effective_recency_half_life_hours()}"
        f";suppressMinNeutral={effective_recall_suppress_min_neutral()}"
        f";rowClassRawWeight={effective_row_class_raw_weight()}"
        f";rowClassDocWeight={effective_row_class_doc_weight()}"
    ) + (
        f";scorer={provider}"
        if (provider := effective_candidate_scorer_provider()) != "none"
        else ""
    )
    sw_days, dr_days = recall_exclude_subagent_working_days(), recall_exclude_digested_raw_days()
    fingerprint += f";excl=sw{sw_days},dr{dr_days}" if sw_days or dr_days else ""
    if (dedup := inblock_dedup_threshold()) > 0:
        fingerprint += f";inblockDedup={dedup}"
    if (rrf_k := get_settings().memory_fusion_rrf_k) != _DEFAULT_FUSION_RRF_K:
        fingerprint += f";rrfK={rrf_k}"
    return fingerprint + (
        f";recencyWeight={weight}"
        if (weight := effective_recency_weight()) != _DEFAULT_RECENCY_WEIGHT
        else ""
    )


def effective_rerank_top_n() -> int:
    """Effective rerank-pool floor: admin server setting first, env fallback.

    Keeps its FULL legal ``[1, 500]``, deliberately. The knob does nothing whenever it sits
    at or below ``effective_recall_k()`` — ``_recall_candidates`` takes their ``max()`` — but
    that region is a function of ANOTHER admin-settable knob spanning [1, 200], so no static
    ``hi`` can describe it; narrowing this one against today's recall depth would encode a
    neighbour's value in a bound and start rejecting configurations that work the moment the
    neighbour moves. ``settings_view.setting_status`` reports the inertness per request
    instead, naming both values.

    NOT reranker-dependent, unlike the three scoring knobs in rerank.py: ``target_n`` also
    decides ``pool_n``, the over-fetch depth and the ``rows[:target_n]`` cut, all of which
    run with ``get_reranker()`` returning None.
    """
    return int_setting(
        "memoryRerankTopN", env_default=get_settings().memory_rerank_top_n, lo=1, hi=500
    )


def effective_max_per_session() -> int:
    """Effective per-session diversity cap; 0 = no cap, admin first, env fallback.

    ``optional_int_setting``, not ``int_setting``: 0 is a meaningful value here and the
    "replace" policy (``admin or env_default``) would read it as "inherit the env
    default". ``lo=0`` for the same reason the tri-state resolver exists.

    Storing 0 does NOT mean "no cap on every query": ``recall()`` swaps in
    ``memory_multihop_max_per_session`` INSTEAD of this value for multi-hop-shaped
    queries, and that swap has no "only tighten" guard, so a multi-hop query still
    gets capped where this setting says none. Pre-existing (env
    ``MEMORY_MAX_PER_SESSION=0`` reached the same branch) but newly reachable from
    the UI now that 0 is storable.
    """
    return optional_int_setting(
        "memoryMaxPerSession", env_default=get_settings().memory_max_per_session, lo=0, hi=200
    )


def effective_recall_candidates() -> int:
    """Effective per-stream candidate pool width; admin server setting first, env fallback.

    ``int_setting``, not the optional twin: a pool of 0 retrieves nothing from any of the
    three streams, so it has no meaning of its own and the boundary rejects it (ge=1).
    ``hi`` is generous because the clamp binds the env default too — a deliberately deep
    eval-time ``MEMORY_RECALL_CANDIDATES`` must not be silently narrowed.
    """
    return int_setting(
        "memoryRecallCandidates", env_default=get_settings().memory_recall_candidates, lo=1, hi=500
    )


def effective_recall_overfetch() -> int:
    """Effective over-fetch multiplier on the fused-id slice; admin first, env fallback.

    1 = no over-fetch (the original fetch depth). A stored 0 inherits the env default
    rather than meaning anything — fetching zero ids empties the rerank pool — which is
    why the boundary carries ge=1 like the env field's own ``Field(ge=1)``.
    """
    return int_setting(
        "memoryRecallOverfetch", env_default=get_settings().memory_recall_overfetch, lo=1, hi=20
    )


def effective_recency_weight() -> float:
    """Effective recency-prior weight blended into the final score; 0.0 = no prior.

    ``optional_float_setting``: 0.0 is a real setting here (rank on relevance alone, the
    behaviour ``classify_question_type`` already forces for temporal-reasoning questions),
    and ``float_setting``'s ``admin or env_default`` would read a stored 0.0 back as
    "unset". ``lo=0.0`` for the same reason.
    """
    return optional_float_setting(
        "memoryRecencyWeight", env_default=get_settings().memory_recency_weight, lo=0.0, hi=1.0
    )


def effective_recency_half_life_hours() -> float:
    """Effective recency half-life in hours; 0.0 = the relative min-max form (the default).

    Selects WHICH function computes the recency term (``time_aware._recency_terms``), not
    how strongly it is weighted — that stays ``effective_recency_weight()``. A positive
    value switches to absolute ``exp(-ln2 * dt / t_half)`` decay, which scores a uniformly
    old set uniformly low where the relative form would still hand its freshest row a full
    1.0. The two forms put the term on different scales, so the weight needs re-sweeping
    alongside any move off 0.0.

    ``optional_float_setting``: 0.0 is a real setting (it IS the relative form) and also
    the shipped default, so ``float_setting``'s ``admin or env_default`` would make an
    operator's deliberate switch back indistinguishable from never having set it.
    ``hi`` is one year, past which the decay is flat over any real corpus.
    """
    return optional_float_setting(
        "memoryRecencyHalfLifeHours",
        env_default=get_settings().memory_recency_half_life_hours,
        lo=0.0,
        hi=8760.0,
    )


def effective_row_class_raw_weight() -> float:
    return optional_float_setting(
        "memoryRowClassRawWeight",
        env_default=get_settings().memory_row_class_raw_weight,
        lo=0.0,
        hi=1.0,
    )


def effective_row_class_doc_weight() -> float:
    return optional_float_setting(
        "memoryRowClassDocWeight",
        env_default=get_settings().memory_row_class_doc_weight,
        lo=1.0,
        hi=3.0,
    )


def effective_access_weight() -> float:
    """Effective access-reinforcement weight blended into the final score; 0.0 = off.

    ``optional_float_setting``: 0.0 turns the whole term off (the ``if access_weight > 0.0``
    guard at its call site below never adds anything), and ``float_setting``'s
    ``admin or env_default`` would read a stored 0.0 back as "unset". ``lo=0.0`` for the
    same reason; ``hi=1.0`` because ``_access_strength()`` (time_aware.py) is itself
    bounded [0, 1], so this weight can never usefully exceed 1.0.
    """
    return optional_float_setting(
        "memoryAccessWeight", env_default=get_settings().memory_access_weight, lo=0.0, hi=1.0
    )


def effective_complementarity_beta() -> float:
    """Effective set-coverage re-selection strength; 0.0 = off (and the env default).

    ``optional_float_setting`` is load-bearing twice over: 0.0 means the selector does not
    run at all, AND it is the shipped default — under ``admin or env_default`` an operator
    who deliberately stored 0.0 to turn the lever back off would be indistinguishable from
    one who never touched it, so the row could never be switched off from the UI.
    """
    return optional_float_setting(
        "memoryComplementarityBeta",
        env_default=get_settings().memory_complementarity_beta,
        lo=0.0,
        hi=1.0,
    )


def effective_mmr_lambda() -> float:
    """Effective MMR re-selection strength; 0.0 = off (and the env default).

    ``optional_float_setting`` for the same reason as the beta above: 0.0 is both the
    shipped default and the real "MMR off" value an operator must be able to store.
    """
    return optional_float_setting(
        "memoryMmrLambda", env_default=get_settings().memory_mmr_lambda, lo=0.0, hi=1.0
    )


def effective_multihop_max_per_session() -> int:
    """Effective per-session cap swapped in for multi-hop-shaped queries; 0 = off.

    ``optional_int_setting`` for the same pair of reasons as the beta above: 0 means "no
    swap, every query keeps ``effective_max_per_session()``" and is also the env default.
    """
    return optional_int_setting(
        "memoryMultihopMaxPerSession",
        env_default=get_settings().memory_multihop_max_per_session,
        lo=0,
        hi=200,
    )


def effective_session_vote() -> bool:
    """Whether the session-vote join runs at all; admin first, env fallback.

    ``bool_setting`` already has the tri-state reading a stored gate needs — a stored
    ``False`` is a real False and only an absent/null/unreadable row defers to *default*
    — so the bool row needs no ``optional`` twin the way the int knobs do.
    """
    return bool_setting("memorySessionVote", default=get_settings().memory_session_vote)


def effective_session_vote_min() -> int:
    """Votes a session needs in the vote window to qualify for expansion.

    ``hi=5`` is the widest the 5-row fan-out window can supply, NOT the widest useful
    value at every fan-out: 4 and 5 qualify nothing while ``effective_session_vote_sessions()``
    is 1, because that narrows the window to 3 rows. That pairing is rejected at the
    boundary by ``MemorySettingsUpdate``'s cross-field validator rather than by a flatter
    ``hi`` here, which would also have blocked the two values that DO work at fan-out 2.
    """
    return int_setting(
        "memorySessionVoteMin", env_default=get_settings().memory_session_vote_min, lo=1, hi=5
    )


def effective_session_vote_extra() -> int:
    """How many extra high-importance turns each qualifying session contributes.

    ``int_setting``: 0 would mean "expand no turns", which is what turning the join off
    already expresses, so a stored 0 inheriting the env default costs nothing and the
    boundary rejects it (ge=1).
    """
    return int_setting(
        "memorySessionVoteExtra", env_default=get_settings().memory_session_vote_extra, lo=1, hi=50
    )


def effective_session_vote_sessions() -> int:
    """How many top-voted sessions the vote join expands.

    ``hi=5`` is the size of the widest window ``_session_vote_join`` counts votes over
    (``rows[:5]`` at any fan-out above 1), so no corpus can supply a 6th vote. Whether a
    given fan-out does anything depends on the THRESHOLD, not on this knob alone: at most
    ``window // effective_session_vote_min()`` sessions can qualify — 5 at a threshold of
    1, 2 at the shipped threshold of 2 — so a flatter ``hi`` would exclude a working
    configuration. That coupling is rejected at the boundary by ``MemorySettingsUpdate``'s
    cross-field validator instead. If the window ever becomes a knob of its own, this bound
    has to change too.
    """
    return int_setting(
        "memorySessionVoteSessions",
        env_default=get_settings().memory_session_vote_sessions,
        lo=1,
        hi=5,
    )


def effective_temporal_k_boost() -> int:
    """How many extra in-window turns a parsed time window may append; 0 = off.

    ``optional_int_setting``: 0 is the off switch for the whole stage and the shipped env
    default is 15, so under ``admin or env_default`` an operator could never turn the
    sweep off from the UI — the stored 0 would read back as "never set".
    """
    return optional_int_setting(
        "memoryTemporalKBoost", env_default=get_settings().memory_temporal_k_boost, lo=0, hi=200
    )


def effective_temporal_filter() -> bool:
    """Whether a parsed query time window hard-filters the fused pool at all.

    ``bool_setting`` needs no ``optional`` twin: its strict-identity read already gives a
    stored ``False`` its own meaning ("rank the plain fused slice, never filter by ts"),
    which is a legitimate configuration rather than a destructive one — the pipeline simply
    keeps the behaviour it had before this filter existed. Both int knobs below sit past this gate.
    """
    return bool_setting("memoryTemporalFilter", default=get_settings().memory_temporal_filter)


def effective_temporal_pool() -> int:
    """How deep into the fused list the temporal branch looks for in-window candidates.

    ``int_setting`` with ``lo=1``: the read site is ``max(target_n, pool)``, so every value
    at or below ``target_n`` — 0 included — is the same single behaviour, and a stored 0
    would inherit the env default under ``admin or env_default`` anyway. Keeps its FULL
    ``[1, 2000]`` even so, because the value at which it starts to bite is
    ``max(rerank_top_n, recall_k) * recall_overfetch`` — a product of THREE admin-settable
    knobs, so no static ``hi`` (and no static ``lo`` above 1) can describe the inert region.
    ``settings_view.setting_status`` reports it per request instead, naming all four values.
    ``hi`` is a generous operator-sanity clamp, not a saturation point: how
    deep a fetch stops surfacing a new in-window row is corpus-dependent.
    """
    return int_setting(
        "memoryTemporalPool", env_default=get_settings().memory_temporal_pool, lo=1, hi=2000
    )


def effective_temporal_min_results() -> int:
    """In-window survivors below which the temporal filter falls back to the plain slice.

    ``lo=1`` is a PROVED floor, not a sanity clamp: the read site is
    ``if len(in_window) >= this``, so 0 makes the comparison unconditionally true and the
    branch substitutes the EMPTY in-window set — recall returns nothing whenever a window
    parses and no candidate falls inside it. That 0 is destructive rather than meaningful,
    which is what separates this knob from the ``optional_*`` rows whose stored 0 must
    survive the resolver ("no recency prior", "no cap", "shedding disabled").

    ``hi`` is the arithmetic ceiling of the fetch itself, so above it the threshold is
    unreachable for ANY corpus and the filter is permanently off — the same nothing
    ``memoryTemporalFilter`` already expresses: ``len(in_window) <= fetch_n <=
    max(memoryTemporalPool.hi, memoryRerankTopN.hi * memoryRecallOverfetch.hi)`` =
    max(2000, 500 * 20). It encodes today's neighbouring HI CONSTANTS (not their values),
    so raising any of those three means recomputing this one.
    """
    return int_setting(
        "memoryTemporalMinResults",
        env_default=get_settings().memory_temporal_min_results,
        lo=1,
        hi=10_000,
    )


def effective_chunk_recall_fanout() -> int:
    """Effective pre-dedup fan-out of the chunk dense leg; admin first, env fallback.

    ``int_setting``: a fan-out of 0 makes the PostgreSQL ``LIMIT :fanout`` return no chunk
    rows, which is the same nothing that turning chunking off already expresses — so it
    carries no meaning of its own and the boundary rejects it (ge=1). Inert while
    ``chunking_enabled()`` is False: ``_dense_leg`` returns before this is read at all,
    which the registry row declares as ``inert_unless="chunking"``.
    """
    return int_setting(
        "memoryChunkRecallFanout",
        env_default=get_settings().memory_chunk_recall_fanout,
        lo=1,
        hi=2000,
    )


def effective_chunk_recall_discount() -> float:
    """Effective multiplier on chunk-leg similarities before the max-merge; 0.0 = chunk hits
    carry no ranking weight at all.

    ``optional_float_setting``: 0.0 is a distinct behaviour (no chunk can outrank a parent
    hit, and chunk-only candidates sort last), and against the shipped env default of 0.70
    ``float_setting``'s ``admin or env_default`` would read a stored 0.0 back as 0.70 — an
    operator could never reach the value. ``lo=0.0`` for the same reason.
    """
    return optional_float_setting(
        "memoryChunkRecallDiscount",
        env_default=get_settings().memory_chunk_recall_discount,
        lo=0.0,
        hi=1.0,
    )


def _stream_weights(raw: str) -> list[float]:
    """Parse ``memory_fusion_weights`` ("0.4,0.6,1.0" -> lexical/dense/concept RRF
    weights). Empty or malformed input degrades to all-1.0 — the
    unweighted behavior — because recall must never fail on a config typo."""
    if not raw.strip():
        return [1.0, 1.0, 1.0]
    try:
        parts = [float(p) for p in raw.split(",")]
    except ValueError:
        return [1.0, 1.0, 1.0]
    return (parts + [1.0, 1.0, 1.0])[:3]


def _cap_rows_per_session(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Keep at most *cap* best-ranked *rows* per ``sessionId``, preserving *rows*'
    relative (best-first) order — a stable per-session diversity cap so one chatty
    session can't crowd out the top-k and starve multi-session-coverage questions
    of distinct sessions. Pure and unit-testable in isolation from the DB/models.

    Rows with a falsy ``sessionId`` (semantic facts — cross-session by
    construction) are exempt. Knowledge rows are capped per DOCUMENT via
    their ``doc:<relpath>`` pseudo-session.

    *cap* must be a positive integer; the ``memory_max_per_session <= 0``
    (unlimited) case is handled by the caller choosing not to invoke this at all.
    """
    counts: dict[str, int] = {}
    out: list[dict[str, Any]] = []
    for row in rows:
        sid = row["sessionId"]
        if not sid:
            out.append(row)
            continue
        counts[sid] = counts.get(sid, 0) + 1
        if counts[sid] <= cap:
            out.append(row)
    return out


def _merge_dense_hits(
    parent_hits: list[tuple[int, float]],
    chunk_hits: list[tuple[int, float, str]],
    *,
    discount: float,
    candidates: int,
) -> tuple[list[tuple[int, float]], dict[int, str]]:
    """Merge the chunk-table dense stream (*chunk_hits*) into the parent-table
    dense stream (*parent_hits*), deduping to one candidate per memoryId by
    taking the higher similarity (anti-dilution) — capped at *candidates*.

    *discount* (``memory_chunk_recall_discount``, default 1.0 = no discount) is
    applied to each chunk similarity BEFORE it competes against whatever's
    already in ``merged`` for that memoryId — chunk-competition mitigation, so
    a borderline chunk match can't displace a legitimate full-parent hit merely
    by nudging past it, while a strongly-matching chunk still wins.

    Additive-safe by construction: ``merged`` is seeded from *parent_hits*
    UNDISCOUNTED, and a chunk only ever overwrites its own memory's entry when
    strictly greater than what's there — so a memory with a parent hit can
    never end up below its own parent-row similarity, regardless of *discount*.
    Pure and unit-testable in isolation from the DB/models.

    Returns ``(hits, chunk_text_by_id)`` (rerank-chunk-awareness): the
    second element carries, for every memoryId whose entry in ``merged`` was
    won by its chunk rather than its parent, that chunk's own text —
    scoring-only input for memory/retrieval/rerank.py, never returned/injected memory
    content.
    """
    merged: dict[int, float] = dict(parent_hits)
    chunk_text_by_id: dict[int, str] = {}
    for memory_id, similarity, chunk_text in chunk_hits:
        discounted = similarity * discount
        if discounted > merged.get(memory_id, -1.0):
            merged[memory_id] = discounted
            chunk_text_by_id[memory_id] = chunk_text
    top = sorted(merged.items(), key=lambda t: t[1], reverse=True)[:candidates]
    return top, chunk_text_by_id


def _metrics_user_id(user_id: str | list[str]) -> str:
    """Single tenant-key string for the process-local observability ring buffer
    (memory/observability/recall_metrics.py stays keyed by one str — untouched
    by memory project-sharing). A pooled recall attributes its metrics
    to the REQUESTING user (list[0]) rather than the whole pool."""
    return user_id if isinstance(user_id, str) else (user_id[0] if user_id else "")


def _db_project_scope(
    project: str | list[str] | None, *, cross_project: bool
) -> str | list[str] | None:
    """The project scope the repository legs actually run over.

    Resolves the three cases a bare ``None`` used to collapse into one — an admin
    cross-project recall and a request whose project could not be resolved both reached
    the repositories as "no project filter", so an unattributed request read the caller's
    ENTIRE cross-project corpus:

    * a resolved *project* — itself: that key (or link-expanded key set) plus the
      NULL-project rows `session_memory._project_orm` admits as global durable knowledge.
      *cross_project* is inert here: the caller resolving a project is what scopes it, and
      the admin toggle already collapsed `effective_project` to None upstream if it is on.
    * no project, *cross_project* — None: no project filter, the `memoryCrossProject` scope.
    * no project, not cross-project — the empty list: NULL-project rows only, which is
      exactly the unattributed request's own corpus and none of the caller's other projects.
    """
    if project is not None:
        return project
    return None if cross_project else []


def _epoch_seconds(value: Any) -> float | None:
    """*value* as epoch seconds, or None when it is absent or not an ISO-8601 string.

    A naive parse is read as UTC, not as the server's local zone: every ``ts`` written today
    is ``now_iso()``-shaped and carries the offset, but ``.timestamp()`` on a naive datetime
    silently assumes local time, which on a host whose zone is ahead of UTC would shift an age
    comparison toward leniency the moment one row arrived without one.
    """
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()


def _age_exclusion_cutoffs(now: str | None) -> tuple[str | None, str | None]:
    """``(subagent_working_before, digested_raw_before)`` ISO cutoffs, ``now_iso()``-shaped.

    Each is ``now`` minus its knob's days, or None when that knob is 0 (off). *now* falls
    back to the real clock when absent or unparseable (the admin recall route passes none).
    """
    sw_days, dr_days = recall_exclude_subagent_working_days(), recall_exclude_digested_raw_days()
    if not (sw_days or dr_days):
        return None, None
    epoch = _epoch_seconds(now)
    base = datetime.now(UTC) if epoch is None else datetime.fromtimestamp(epoch, UTC)

    def cutoff(days: int) -> str | None:
        if not days:
            return None
        return (
            (base - timedelta(days=days)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        )

    return cutoff(sw_days), cutoff(dr_days)


def _requester_owns_row(row: dict[str, Any], agent_id: str | None) -> bool:
    """Whether the requester wrote *row*: a subagent owns only rows with its own ``agentId``.

    The root (no *agent_id*) owns rows with no ``agentId`` that are not subagent rows. A row with
    a NULL ``agentId`` never matches a subagent, so a pre-``agentId`` row fails closed.
    """
    if agent_id is not None:
        return row.get("agentId") == agent_id
    return row.get("agentId") is None and row.get("sessionKind") != _SUBAGENT_SESSION_KIND


def _readmit_own_session(
    rows: list[dict[str, Any]],
    *,
    session_id: str,
    now: str | None,
    requester_agent_id: str | None = None,
    agent_scoped: bool = False,
) -> list[dict[str, Any]]:
    """*rows*' own-*session_id* entries older than ``_SELF_EXCLUSION_FALLBACK_AGE_SECONDS``,
    in their existing order — the self-exclusion drop's fallback set.

    Empty (i.e. the strict drop's verdict stands unchanged) when *now* is absent or
    unparseable, since there is then nothing to measure a row's age against, and for any
    row whose own ``ts`` will not parse — an unaged row is not a provably-compacted one.
    With *agent_scoped* the root and its subagents share one *session_id*, so a row also has
    to belong to the requester (``_requester_owns_row``).
    """
    if (now_epoch := _epoch_seconds(now)) is None:
        return []
    cutoff = now_epoch - _SELF_EXCLUSION_FALLBACK_AGE_SECONDS
    return [
        row
        for row in rows
        if row.get("sessionId") == session_id
        and (ts := _epoch_seconds(row.get("ts"))) is not None
        and ts <= cutoff
        and (not agent_scoped or _requester_owns_row(row, requester_agent_id))
    ]


async def _recall_candidates(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    query: str,
    tiers: list[str] | None = None,
    project: str | list[str] | None = None,
    roles: list[str] | None = None,
    now: str | None = None,
    pool_out: list[int] | None = None,
    features_out: dict[int, dict[str, Any]] | None = None,
    pool_k: int | None = None,
    candidates_override: int | None = None,
    rerank: bool = True,
    query_vector_out: list[float] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> list[dict[str, Any]]:
    """The expensive stages of ``recall()``: lexical + dense + concept-graph search,
    Reciprocal Rank Fusion, and cross-encoder rerank. Returns the reranked candidate
    rows, each carrying the RRF fused ``score`` that ``_finalize_recall``'s
    ``apply_time_aware`` call overwrites with the final blended score.

    *pool_out*, when given a list, is extended in place with the PRE-final-slice fused
    candidate ids (ids only, fused rank order) — the memory-injection-quality
    instrument's ``poolIds``. Opt-in and additive: every other caller passes
    nothing and this stays a no-op, so the shared ``recall()``/``_recall_candidates()``
    boundary an offline sweep harness caches never changes shape.

    *pool_k*, *candidates_override*, *rerank* and *query_vector_out* are per-call overrides
    of otherwise global knobs, used by a selector experiment's treatment arm only:
    *pool_k* replaces ``effective_recall_k()`` in the rerank-slice width, *candidates_override*
    replaces ``effective_recall_candidates()`` as the per-stream width, ``rerank=False`` skips
    the cross-encoder for this call, and *query_vector_out* is filled in place with the
    dense-leg query vector (left empty when the dense stream did not run). Every default is
    today's behaviour, so every other caller is unchanged.

    *subagent_working_before* / *digested_raw_before* are the age/class exclusion cutoffs
    ``recall()`` derives from its two admin knobs (``_age_exclusion_cutoffs``): a subagent
    working turn / a digested raw user-or-assistant turn with ``ts`` at or before the cutoff
    never enters any leg, so it can never reach *pool_out*. Both None (the default, and what
    an offline sweep passes) changes no query and no code path.

    This is the exact boundary an embed-once/sweep-many harness caches:
    its output depends on ``memory_recall_candidates``, ``memory_rerank_top_n``,
    ``memory_recall_k`` and ``memory_recall_overfetch``, so a cached result stays
    valid across a whole sweep of the cheap post-rerank knobs.
    A sweep harness's cache filename keys on those same four — keep the two
    lists in step. Note that three of them are now read through resolvers
    (``effective_recall_candidates()``, ``effective_recall_k()``,
    ``effective_recall_overfetch()``), so a stored admin value renders stale a cache the
    env values alone would not: the filename records the env numbers while the pool was
    built at the stored ones. An offline sweep runs against an unwritten settings store, where
    every row is None and each resolver returns exactly its env default.

    Touches the embedder singleton, the DB, and the reranker singleton; raises on
    any failure — ``recall()`` is the fail-open boundary, not this helper.
    """
    settings = get_settings()
    # One resolution per call, shared by all three legs: they must fan out to the SAME
    # width or the fused ranking is computed over uneven streams.
    candidates = candidates_override or effective_recall_candidates()
    embedder = get_embedder()

    async def _dense_leg() -> tuple[list[tuple[int, float]], dict[int, str]]:
        # ONNX releases the GIL during inference, so to_thread genuinely unblocks
        # the event loop — a slow CPU embed must never stall the proxy (on a
        # 1-vCPU host a blocking model call freezes every in-flight request).
        # Per-call failures (possible with the remote sidecar provider) drop ONLY
        # the dense stream — lexical/concept still answer the query.
        qvec: list[float] | None = None
        if embedder is not None:
            try:
                with recall_timing.stage("query_embed"):
                    qvec = await run_on_recall_executor(embedder.embed_query, query)
            except Exception as exc:  # noqa: BLE001
                logger.warn(f"[memory] query embed failed, dense stream skipped: {exc}")
                metrics.record_memory_recall_dense_skipped()
        # Dense compares only rows produced by the embedder's currently-reported
        # model. None (embedder unreached this process, or qvec unavailable) skips the
        # dense stream entirely — lexical/concept still answer.
        dense_model = current_embedder_model()
        if qvec is None or dense_model is None:
            recall_timing.mark_degraded(dense_skipped=True)
            return [], {}
        if query_vector_out is not None:
            query_vector_out[:] = qvec
        with recall_timing.stage("dense_parent"):
            hits = await dense_search(
                sm,
                user_id=user_id,
                query_vector=qvec,
                embedding_model=dense_model,
                limit=candidates,
                tiers=tiers,
                project=project,
                roles=roles,
                subagent_working_before=subagent_working_before,
                digested_raw_before=digested_raw_before,
            )
        # pgvector's HNSW filters on "userId" AFTER the index scan, so this leg
        # can quietly return a fraction of `candidates`. Recorded here because this
        # is the only scope holding the tenant, the requested limit, and the result.
        # Records the PARENT leg's count — the chunk leg below has its own HNSW and is not
        # what this tracks.
        memory_metrics.record_dense_leg(
            user_id=_metrics_user_id(user_id), rows_returned=len(hits), limit_requested=candidates
        )
        if not chunking_enabled():
            return hits, {}

        # Per-turn embedding chunking: merge the chunk leg into the
        # parent-row leg, deduping to one candidate per memoryId (anti-dilution)
        # by taking whichever (optionally discounted) similarity
        # is higher — a memory whose tail fact only lives in one chunk's own
        # embedding, not its parent's, can now outrank a competitor with no
        # matching chunk at all. See _merge_dense_hits for the discount +
        # additive-safety contract. Rides the SAME qvec/dense_model the parent
        # leg just computed above — no separate embed call, so the fail-open
        # guard above already covers this leg too.
        # No `roles` (nor `tiers`): session_memory_chunk carries neither column, so
        # both filters are re-applied to whatever this leg surfaces once parent+chunk
        # hits fuse back through fetch_memories below.
        with recall_timing.stage("dense_chunk"):
            chunk_hits = await dense_search_chunks(
                sm,
                user_id=user_id,
                query_vector=qvec,
                embedding_model=dense_model,
                limit=candidates,
                fanout=effective_chunk_recall_fanout(),
                project=project,
            )
            # The chunk table carries no tier/sessionKind/role, so its hits are age-filtered
            # by one primary-key lookup BEFORE they merge with the parent hits: an excluded
            # memory surfaced only through a chunk must never reach fusion or pool_out.
            if (subagent_working_before or digested_raw_before) and chunk_hits:
                excluded = await fetch_age_excluded_ids(
                    sm,
                    memory_ids=list(dict.fromkeys(hit[0] for hit in chunk_hits)),
                    user_id=user_id,
                    subagent_working_before=subagent_working_before,
                    digested_raw_before=digested_raw_before,
                )
                chunk_hits = [hit for hit in chunk_hits if hit[0] not in excluded]
        return _merge_dense_hits(
            hits,
            chunk_hits,
            discount=effective_chunk_recall_discount(),
            candidates=candidates,
        )

    async def _lexical_leg() -> list[tuple[int, float]]:
        with recall_timing.stage("lexical"):
            return await lexical_search(
                sm,
                user_id=user_id,
                query=query,
                limit=candidates,
                tiers=tiers,
                project=project,
                roles=roles,
                subagent_working_before=subagent_working_before,
                digested_raw_before=digested_raw_before,
            )

    # lexical and dense are independent DB/embedder streams — gather() runs
    # them concurrently instead of one blocking the other; each leg already
    # fails open internally (embed except above), so a real DB error still
    # propagates to recall()'s fail-open boundary exactly as before.
    # Both legs' own timings are elapsed-IN-FLIGHT and so oversum this gather's
    # wall time — hence timing the gather separately (recall_timing's docstring).
    with recall_timing.stage(recall_timing.GATHER_WALL):
        lexical, dense_leg_result = await asyncio.gather(_lexical_leg(), _dense_leg())
    dense, chunk_text_by_id = dense_leg_result

    seed_ids: list[int] = []
    for item_id, _score in lexical + dense:
        if item_id not in seed_ids:
            seed_ids.append(item_id)
        if len(seed_ids) >= _CONCEPT_SEED_COUNT:
            break

    # Sequential, not gathered: the seeds it expands from are the fused head of the
    # two legs above, so it cannot start until both have answered.
    with recall_timing.stage("concept"):
        concept = await concept_search(
            sm,
            user_id=user_id,
            seed_memory_ids=seed_ids,
            limit=candidates,
            tiers=tiers,
            project=project,
            roles=roles,
            subagent_working_before=subagent_working_before,
            digested_raw_before=digested_raw_before,
        )

    with recall_timing.stage("fusion"):
        fused = reciprocal_rank_fusion(
            [lexical, dense, concept],
            k=settings.memory_fusion_rrf_k,
            weights=_stream_weights(settings.memory_fusion_weights),
        )

    # Temporal filter: when the query names a time window, look deeper
    # into the fused list and keep only in-window candidates for the rerank
    # slice — out-of-window competitors stop crowding the top-N. Falls back to
    # the plain slice when the window parses too tight (or not at all).
    # target_n, not rerank_top_n: slicing to rerank_top_n (10) made the final
    # memory_recall_k (above 10) unreachable on the ranked path — every row past the 10th
    # was discarded before _finalize_recall ever saw it.
    target_n = max(effective_rerank_top_n(), pool_k or effective_recall_k())
    window = parse_time_window(query, now=now) if effective_temporal_filter() and now else None
    pool_n = max(target_n, effective_temporal_pool()) if window else target_n
    # Over-fetch, then truncate AFTER filtering: fetch_memories re-filters on
    # ownership/isLatest/tier/project/role, so fetching exactly pool_n ids let every drop
    # shrink the rerank pool with no backfill. One `id IN (...)` SELECT either way.
    # max(pool_n, ...), NOT pool_n * overfetch: on the temporal branch pool_n is
    # already the deliberately-deep memory_temporal_pool (50), so multiplying would
    # fetch 150 and deepen the set `in_window` is computed over — silently retuning a
    # temporal lever (how often the memory_temporal_min_results fallback fires) under
    # cover of this fix. The temporal branch keeps its own depth; the over-fetch is a
    # floor for the plain branch, which has no deep pool of its own.
    fetch_n = min(len(fused), max(pool_n, target_n * effective_recall_overfetch()))
    fused_ids = [item_id for item_id, _score in fused[:fetch_n]]
    fused_scores = dict(fused[:fetch_n])
    if pool_out is not None:
        pool_out.extend(fused_ids)
    if features_out is not None:
        features_out.update({item_id: {"fusedScore": score} for item_id, score in fused[:fetch_n]})
        for leg, hits in (("lexical", lexical), ("dense", dense), ("concept", concept)):
            for rank, (item_id, score) in enumerate(hits, 1):
                if item_id in features_out:
                    features_out[item_id][f"{leg}Rank"] = rank
                    if leg != "concept":
                        features_out[item_id][f"{leg}Score"] = score
        for item_id in fused_ids:
            features_out[item_id]["chunkHit"] = item_id in chunk_text_by_id
    # Per-item best dense-leg cosine similarity (parent+chunk already merged) --
    # carried onto each row as the fallback signal top_relevance() reads when no
    # reranker ran. Present-only: an item with no dense-leg hit at all (embedder unreached,
    # or the dense stream skipped this call) simply has no entry here.
    dense_scores = dict(dense)

    with recall_timing.stage("fetch_memories"):
        found = await fetch_memories(
            sm,
            memory_ids=fused_ids,
            user_id=user_id,
            tiers=tiers,
            project=project,
            roles=roles,
            subagent_working_before=subagent_working_before,
            digested_raw_before=digested_raw_before,
        )
    # Carry the fused score onto each row as "score": it's the relevance term
    # time_aware.apply_time_aware falls back to when no reranker ran, and that same
    # function overwrites it on every path, so a reranked recall is unaffected.
    rows = [
        {
            **found[item_id],
            "score": fused_scores[item_id],
            **({"denseScore": dense_scores[item_id]} if item_id in dense_scores else {}),
        }
        for item_id in fused_ids
        if item_id in found
    ]

    if window is not None:
        start, end = window
        in_window = [row for row in rows if start <= (row.get("ts") or "") <= end]
        if len(in_window) >= effective_temporal_min_results():
            rows = in_window
    rows = rows[:target_n]
    # How much of the pool the fetch filters ate, and how much of that the
    # over-fetch won back — recorded here because this is the only scope holding the
    # tenant, the requested ids, and the surviving rows. "Backfilled" = rows that reached the
    # rerank slice only because the fetch looked past the nominal pool_n head of the fused list.
    head_ids = {item_id for item_id, _score in fused[:pool_n]}
    memory_metrics.record_pool_fetch(
        user_id=_metrics_user_id(user_id),
        ids_requested=len(fused_ids),
        rows_found=len(found),
        rows_reranked=len(rows),
        backfilled=sum(row["id"] not in head_ids for row in rows),
    )

    # Cross-encoder rerank is the heaviest CPU step (~100-300 ms) — same
    # off-loop treatment as the query embed above, and same per-call
    # degradation: a failed (remote) rerank returns the fused order unranked.
    try:
        # rerank-chunk-awareness: gated by memory_rerank_chunk_aware —
        # off by default, so passing None here keeps rerank_rows' scoring
        # identity-equal to the content-only behavior.
        chunk_map = chunk_text_by_id if effective_rerank_chunk_aware() else None
        with recall_timing.stage("rerank"):
            rows = await run_on_recall_executor(
                rerank_rows,
                query,
                rows,
                get_reranker() if rerank else None,
                chunk_text_by_id=chunk_map,
            )
        if features_out is not None:
            for rank, row in enumerate(rows, 1):
                features_out.setdefault(row["id"], {}).update(
                    {"rerankRank": rank, "rerankLogit": row.get("rerank_score")}
                )
        return rows
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[memory] rerank failed, returning fused order: {exc}")
        metrics.record_memory_recall_rerank_skipped()
        recall_timing.mark_degraded(rerank_failed=True)
        return rows


async def fetch_owner_vectors(
    sm: async_sessionmaker[AsyncSession], *, user_id: str | list[str], ids: list[int]
) -> dict[int, list[float]] | None:
    """Stored vectors of the current embedder model for *ids*, scoped to one owner or a share list.

    Absent ids have no vector (other owner, other model, never embedded). None when no
    embedder model is currently known, since no stored vector can then be matched to it.
    """
    if (model := current_embedder_model()) is None:
        return None
    return await fetch_embeddings_by_ids(sm, user_id=user_id, ids=ids, model=model)


def _finalize_recall(
    rows: list[dict[str, Any]],
    *,
    k: int | None,
    now: str | None,
    recency_weight: float,
    max_per_session: int,
    question_type: str | None,
    access_weight: float = 0.0,
    half_life_hours: float = 0.0,
    row_class_raw_weight: float = 1.0,
    row_class_doc_weight: float = 1.0,
    mmr_lambda: float = 0.0,
    complementarity_beta: float = 0.0,
    embeddings_by_id: dict[Any, list[float]] | None = None,
    candidate_scorer: CandidateScorer | None = None,
    features_by_id: Mapping[int, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """The cheap tail of ``recall()``: time-aware rescore, per-session diversity cap,
    optional diversity/coverage re-selection, top-*k* slice — shaped to ``{id, userId,
    sessionId, ts, role, content, score, tier, project, knowledgeType, rerankScore,
    denseScore}`` (``rerankScore`` present only when the rerank stage ran; ``denseScore``
    present only when the dense leg matched this item — the fallback confidence
    signal for when it didn't).

    Pure Python, no ONNX, no DB: an offline sweep harness replays this directly
    against a cached ``_recall_candidates`` output to compare
    ``(memory_recency_weight, memory_max_per_session, memory_recall_k)`` configs in
    seconds, instead of re-running the expensive stages for every config.

    One re-selection runs at the final-k cut, and only when *embeddings_by_id* is
    non-empty: ``complementarity.select_complementary`` when *complementarity_beta* is
    set, else ``mmr.mmr_select`` when *mmr_lambda* is. Both
    default off and both occupy the same hook — running them in sequence would compose
    two conflicting re-orderings and measure neither, so beta simply wins. Every
    existing caller omits all three, so the default path stays byte-identical.
    """
    rows = apply_time_aware(
        rows,
        now=now,
        recency_weight=recency_weight,
        question_type=question_type,
        access_weight=access_weight,
        half_life_hours=half_life_hours,
    )
    if row_class_raw_weight != 1.0 or row_class_doc_weight != 1.0:
        weights = {"raw": row_class_raw_weight, "doc": row_class_doc_weight}
        rows = [
            {**row, "score": row["score"] * weights.get(classify_row(row), 1.0)} for row in rows
        ]
        rows.sort(key=lambda row: row["score"], reverse=True)
    if candidate_scorer is not None:
        try:
            scores = candidate_scorer.score(rows, features_by_id or {}, question_type=question_type)
            if len(scores) != len(rows):
                raise ValueError("candidate scorer cardinality mismatch")
            if not all(math.isfinite(score) for score in scores):
                raise ValueError("candidate scorer non-finite score")
            rows = [
                row
                for _, row in sorted(
                    zip(scores, rows, strict=True), key=lambda pair: pair[0], reverse=True
                )
            ]
        except Exception as exc:  # noqa: BLE001 — optional scorer cannot break recall
            logger.warn(f"[memory] candidate scorer failed: {type(exc).__name__}")
    if max_per_session > 0:
        rows = _cap_rows_per_session(rows, max_per_session)

    limit = k if k is not None else effective_recall_k()
    if complementarity_beta > 0.0 and embeddings_by_id:
        rows = select_complementary(rows, embeddings_by_id, beta=complementarity_beta, k=limit)
    elif mmr_lambda > 0.0 and embeddings_by_id:
        rows = mmr_select(rows, embeddings_by_id, lam=mmr_lambda, k=limit)

    return [
        {
            "id": row["id"],
            "sessionId": row["sessionId"],
            "ts": row["ts"],
            "role": row["role"],
            "content": row["content"],
            "score": row["score"],
            "tier": row.get("tier", "episodic"),
            # Typed tag: both render paths fall back to role without this.
            "knowledgeType": row.get("knowledgeType"),
            # Carried through so recall() can drop rows from the caller's disabled
            # projects after the vote/boost joins that append post-finalize.
            "project": row.get("project"),
            # Same reason, for the sibling drop next to it: a pooled recall admits a
            # non-caller row only when its project is one the pool authorized, which it
            # can only decide per row (memory project-sharing).
            "userId": row.get("userId"),
            "sessionKind": row.get("sessionKind"),
            "agentId": row.get("agentId"),
            **({"rerankScore": row["rerank_score"]} if row.get("rerank_score") is not None else {}),
            **({"denseScore": row["denseScore"]} if row.get("denseScore") is not None else {}),
        }
        for row in rows[:limit]
    ]


async def _temporal_k_boost(
    sm: async_sessionmaker[AsyncSession],
    rows: list[dict[str, Any]],
    *,
    user_id: str | list[str],
    query: str,
    now: str,
    project: str | list[str] | None,
    limit: int,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> list[dict[str, Any]]:
    """When the query names a time window, append every
    in-window turn (bounded by *limit*, ``effective_temporal_k_boost()`` at the one
    call site) that ranking left out — aggregation questions ("how many times…",
    "what did I do last week") need the complete event sweep, not the best-ranked 15.
    Appended rows carry ``temporalBoost`` so the injection stage applies the expanded
    budget."""
    window = parse_time_window(query, now=now)
    if window is None:
        return rows
    extra = await fetch_in_window(
        sm,
        user_id=user_id,
        start_iso=window[0],
        end_iso=window[1],
        exclude_ids=[row["id"] for row in rows],
        limit=limit,
        project=project,
        subagent_working_before=subagent_working_before,
        digested_raw_before=digested_raw_before,
    )
    return rows + extra


async def _session_vote_join(
    sm: async_sessionmaker[AsyncSession],
    rows: list[dict[str, Any]],
    *,
    user_id: str | list[str],
    project: str | list[str] | None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> list[dict[str, Any]]:
    """When the top-3 recalled rows cluster in one session,
    append up to ``effective_session_vote_extra()`` more high-importance turns from
    that session — evidence for the answer often spans an episode, and handing
    the reader the whole episode is the one technique the field shows moving
    multi-session QA. Appended rows keep score 0.0 (the injection block orders
    chronologically anyway); the deliberate exception to the per-session cap.

    All three of its knobs are resolved HERE, per call, rather than threaded
    down: ``recall()``'s gate reads a DIFFERENT key, so nothing is read twice. The
    temporal boost next door is the opposite case and resolves in the caller instead.

    *project* is the caller's resolved DB scope, threaded down so the expansion runs under
    the SAME project filter as every search leg. A sessionId is not a project —
    one session can carry turns from more than one (the per-turn trust ladder
    re-resolves it) — so an unscoped expansion would append an out-of-scope row into a
    recall that had just excluded that project, for a single owner as much as a pooled one.
    This is a narrowing, never the whole guarantee: ``recall()``'s post-join predicate
    still enforces the pooled SHARE scope (a poolmate's row filed under a linked alias
    passes a project filter but was never vetted for the authorized key).
    """
    fan_out = effective_session_vote_sessions()
    # Fan-out >1 widens the vote window so a runner-up episode can qualify too
    # (cross-validated aggregation lever: the weak stage on BOTH benchmarks is
    # multi-evidence questions, whose evidence spans more than one episode).
    # The window is hardcoded, which is what caps both vote knobs at 5 and makes some
    # (threshold, fan-out) PAIRS inert: at most window // min_votes sessions can ever
    # qualify below, so the cross-field validator rejects a fan-out past that
    # ceiling and a threshold no window row can supply.
    window = rows[:3] if fan_out == 1 else rows[:5]
    counts: dict[tuple[str, str], int] = {}
    for row in window:
        owner = row.get("userId") if isinstance(user_id, list) else user_id
        if owner is None or (isinstance(user_id, list) and owner not in user_id):
            continue
        if sid := row.get("sessionId"):
            key = (owner, sid)
            counts[key] = counts.get(key, 0) + 1
    if not counts:
        return rows
    min_votes = effective_session_vote_min()
    qualified = [
        key for key, votes in sorted(counts.items(), key=lambda kv: -kv[1]) if votes >= min_votes
    ][:fan_out]
    if not qualified:
        return rows
    # Resolved once for the whole fan-out, like min_votes above: two reads could straddle
    # an admin PUT and expand the two qualifying episodes to different depths.
    per_session = effective_session_vote_extra()
    out = list(rows)
    for owner, sid in qualified:
        extra = await fetch_session_turns(
            sm,
            user_id=owner,
            session_id=sid,
            exclude_ids=[row["id"] for row in out],
            limit=per_session,
            project=project,
            subagent_working_before=subagent_working_before,
            digested_raw_before=digested_raw_before,
        )
        out.extend(extra)
    return out


def _share_authorized_rows(
    rows: list[dict[str, Any]], *, caller: str, allowed: Mapping[str, Collection[str]]
) -> list[dict[str, Any]]:
    """Filter every pooled row by its own owner's keys, preserving caller-only NULL amnesty."""
    caller_keys = allowed.get(caller)
    return [
        row
        for row in rows
        if (
            (row.get("project") is None or caller_keys is None or row.get("project") in caller_keys)
            if row.get("userId") == caller
            else row.get("project") in allowed.get(row.get("userId", ""), ())
        )
    ]


async def recall(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    query: str,
    k: int | None = None,
    now: str | None = None,
    question_type: str | None = None,
    tiers: list[str] | None = None,
    project: str | list[str] | None = None,
    cross_project: bool = True,
    share_authorized_projects: Mapping[str, Collection[str]] | None = None,
    roles: list[str] | None = None,
    exclude_scope: ProjectInjectScope | None = None,
    suppress_scope: RecallSuppressionScope | None = None,
    exclude_session_id: str | None = None,
    requester_agent_id: str | None = None,
    agent_scoped_readmit: bool = False,
    max_per_session: int | None = None,
    pool_out: list[int] | None = None,
    features_out: dict[int, dict[str, Any]] | None = None,
    pool_k: int | None = None,
    candidates_override: int | None = None,
    rerank: bool = True,
    query_vector_out: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Return up to *k* (default ``effective_recall_k()``) memories most relevant to
    *query*, best-first, each shaped ``{id, userId, sessionId, ts, role, content,
    project, score, tier, knowledgeType, rerankScore, denseScore}`` (``rerankScore``
    present only when the rerank stage ran; ``denseScore`` present only when the dense
    leg matched this item, and the fallback ``top_relevance()`` reads when it
    didn't) — the given user's (or, when *user_id* is a list,
    several users' pooled — memory project-sharing) rows across every tier (including
    doc-harvest knowledge rows). A pooled *user_id* combined with a *project*
    additionally tests each row against *share_authorized_projects*, the per-owner
    authorized key sets. The SQL scope is their union, never any owner's consent: even
    the caller is held to her own pre-pool scope, with her NULL-project amnesty retained.
    A missing owner map or entry authorizes no foreign rows. Without a map, the caller
    retains only the single-owner reach searched by SQL. Filtering runs after both
    append-only joins.
    *cross_project* decides what a None *project* means, the one thing a bare
    None could not express: True (the default, and what the admin `memoryCrossProject`
    toggle selects) searches every project of the scoped owner(s); False means the
    request's project could not be RESOLVED, so the search covers exactly the caller's
    unattributed (NULL-project) rows and none of his other projects. It is inert when
    *project* is set — a resolved project always scopes to itself plus the global
    durable-knowledge rows.
    *tiers* narrows the search (None = every tier except agent_reported;
    unknown names are dropped). *roles* narrows it to a set of ROW CLASSES
    (``shared.models.MEMORY_ROLES``: verbatim ``user``/``assistant`` turns, consolidation's
    ``summary``/``fact``/``procedure``, doc-harvest's ``doc``; None = every class,
    unknown names dropped) — the seam that makes "search consolidated rows
    INSTEAD OF the turns they were distilled from" expressible at all, which *tiers*
    cannot express because consolidation relabels a digest's source turns into the
    digest's own ``episodic`` tier. *exclude_scope* drops any row whose project's inject
    state RESOLVES off through the nearest-explicit-ancestor cascade — not exact
    membership in a flat key set, so a rowless descendant of an explicitly-OFF ancestor is
    dropped too (the per-project opt-out applied to the recall scope, NULL-safe — a
    global NULL-project row is never excluded); None is the unchanged default.
    *suppress_scope* drops candidates the recalling reader has been shown repeatedly
    without one of them ever being attributed (memory/shared/recall_suppression.py). Unlike
    every other filter here it is applied BEFORE the finalize tail rather than at the
    post-finalize seam, so a suppressed row frees its top-*k* slot for the next-best
    candidate instead of shrinking the injected block by one. It can never empty an
    otherwise non-empty result: when suppression would drop every candidate the whole
    filter is abandoned for that call, since returning nothing is strictly worse for the
    caller than returning memories that have so far gone unused. None is the default.
    *exclude_session_id* drops every row captured by the REQUESTING session
    itself — content captured seconds earlier in the same conversation should never be
    recalled back into it. Applied at the same post-finalize seam as *exclude_scope*, so
    it also covers rows the session-vote/temporal-boost joins append after finalize;
    None (the default) applies no filter. One fallback keeps that drop from making a
    single-session corpus structurally unrecallable: when it would empty an otherwise
    non-empty result, own-session rows older than
    ``_SELF_EXCLUSION_FALLBACK_AGE_SECONDS`` — long since compacted out of the session's
    own context window — are re-admitted instead of returning nothing. With
    *agent_scoped_readmit* only the requester's own rows come back: those with
    *requester_agent_id* for a subagent, and the non-subagent rows with no agent id for the
    root (None). Without it every own-session row older than the cut-off comes back.
    One documented overshoot: when the session-vote
    join fires (``effective_session_vote()``) the result may EXCEED *k* by up
    to ``effective_session_vote_extra()`` appended episode turns per expanded session.

    Before the top-*k* slice, rows are capped to at most ``effective_max_per_session()``
    per ``sessionId`` (best-ranked kept, order preserved; 0 disables the cap) so one
    chatty session can't crowd out the whole result. *max_per_session* overrides that
    setting for one call (0 disables the cap; None = use the setting) — query shapes
    whose evidence deliberately clusters in one episode need a different cap than the
    global default. With *max_per_session* left None,
    ``effective_multihop_max_per_session()`` (default 0 = off) applies that same swap
    automatically to queries ``query_construction.is_multi_hop_shaped`` flags.

    Fail-open: an empty/whitespace *query*, a missing embedder/reranker, or any
    repository/DB error all degrade to an empty list — never raises.

    *pool_out*, when given a list, is extended in place with the PRE-final-slice fused
    candidate pool's ids (ids only, fused rank order — see ``_recall_candidates``).
    Opt-in and additive: ``None`` (every existing caller) costs nothing extra and the
    returned row list is unaffected either way — this out-parameter exists so the
    memory-injection-quality instrument can capture the pool a caller's own
    recall drew from without recall()'s return shape changing for anyone else.

    *pool_k*, *candidates_override*, *rerank* and *query_vector_out* are a selector
    experiment's per-call overrides, passed straight to ``_recall_candidates`` (which
    documents them); *pool_k* additionally replaces *k* as the final slice, so the returned
    pool is as wide as the one the rerank stage was sized for. All default to today's
    behaviour.

    A thin composition of ``_recall_candidates`` (the expensive lexical/dense/
    concept/RRF/rerank stages) and ``_finalize_recall`` (the cheap time-aware
    rescore/diversity-cap/top-k tail) — split so a sweep harness can
    cache the former once and replay the latter across many post-rerank knob
    configs.

    Every stage below is timed into a ``recall_timing`` collector and handed to
    ``metrics.record_recall_stages`` on the way out; a caller that opens its own
    ``recall_timing.collect_stages()`` around this call reads the same split (that
    is how an eval harness stamps ``recall_stages`` onto each result row). The
    instrumentation cannot raise and does no I/O — see that module for the
    concurrent-leg semantics before summing any of it.
    """
    if not query or not query.strip():
        return []
    tiers = [
        tier for tier in (MEMORY_TIERS if tiers is None else tiers) if tier != "agent_reported"
    ]

    try:
        # Resolved ONCE for every leg below (search, fetch, temporal sweep): they must all
        # run over the SAME scope or a later leg re-widens what an earlier one narrowed.
        # Deliberately NOT assigned back onto `project`, which the share-pool predicate at
        # the bottom still reads as the caller's own authorized reach.
        db_project = _db_project_scope(project, cross_project=cross_project)
        # Resolved ONCE per call and handed to every leg and join, so no later leg re-admits a
        # row an earlier one excluded.
        subagent_working_before, digested_raw_before = _age_exclusion_cutoffs(now)
        with recall_timing.collect_stages() as timings, recall_timing.stage(recall_timing.TOTAL):
            rows = await _recall_candidates(
                sm,
                user_id=user_id,
                query=query,
                tiers=tiers,
                project=db_project,
                roles=roles,
                now=now,
                pool_out=pool_out,
                features_out=features_out,
                pool_k=pool_k,
                candidates_override=candidates_override,
                rerank=rerank,
                query_vector_out=query_vector_out,
                subagent_working_before=subagent_working_before,
                digested_raw_before=digested_raw_before,
            )

            # Auto-recall suppression, applied HERE rather than at the post-finalize seam
            # the other row filters share: post-finalize a dropped row has already spent
            # its top-k slot, so suppression would shrink the injected block; pre-finalize
            # it frees that slot for the next-best candidate instead. `pool_out` is
            # deliberately upstream of this — it records what the pipeline FOUND, which is
            # what makes a suppressed-away recall legible in the injection-quality
            # instrument rather than indistinguishable from an empty pool.
            # The fallback is not defensive padding: strict filtering empties an otherwise
            # non-empty result whenever every candidate is suppressed, and a shallow pool
            # makes that the common case rather than the corner one. Returning rows the
            # reader has so far ignored beats returning nothing at all.
            if suppress_scope is not None:
                kept = [row for row in rows if not suppress_scope.is_suppressed(row["id"])]
                rows = kept or rows

            # Vectors for whichever re-selection lever is armed — the MMR one or
            # the complementarity selector. Both are off by default, in which
            # case this is one settings read plus two float comparisons and nothing else
            # runs. Fetch failures are fail-open — skip the re-selection, keep the
            # untouched pipeline order — rather than failing the whole recall.
            # The beta and lambda are each resolved ONCE for both the gate and the selector call
            # below: two reads could straddle an admin PUT and arm a stage the selector then skips.
            embeddings_by_id: dict[Any, list[float]] | None = None
            vector_model = current_embedder_model()
            complementarity_beta = effective_complementarity_beta()
            mmr_lambda = effective_mmr_lambda()
            reselect = mmr_lambda > 0.0 or complementarity_beta > 0.0
            if reselect and vector_model is not None:
                try:
                    with recall_timing.stage("reselect_embeddings"):
                        embeddings_by_id = await fetch_embeddings_by_ids(
                            sm,
                            user_id=user_id,
                            ids=[row["id"] for row in rows],
                            model=vector_model,
                        )
                except Exception as exc:  # noqa: BLE001 — a bonus stage, never fatal
                    logger.warn(f"[memory] diversity re-selection skipped: {exc}")
                    embeddings_by_id = None

            # Swap the per-session cap for query shapes whose evidence is a
            # SET assembled across turns. Off by default (0), and the regex only runs once
            # the knob is set. An explicit caller override wins over both — it is a
            # deliberate per-call decision, not a default this is entitled to retune.
            cap = effective_max_per_session() if max_per_session is None else max_per_session
            multihop_cap = effective_multihop_max_per_session()
            if max_per_session is None and multihop_cap > 0 and is_multi_hop_shaped(query):
                cap = multihop_cap

            if features_out is not None:
                for row in rows:
                    features_out.setdefault(row["id"], {}).update(
                        {
                            "importance": row.get("importance"),
                            "accessCount": row.get("accessCount"),
                            "lastAccessedAt": row.get("lastAccessedAt"),
                        }
                    )
            with recall_timing.stage("finalize"):
                final = _finalize_recall(
                    rows,
                    k=pool_k or k,
                    now=now,
                    recency_weight=effective_recency_weight(),
                    max_per_session=cap,
                    question_type=question_type,
                    access_weight=effective_access_weight(),
                    row_class_raw_weight=effective_row_class_raw_weight(),
                    row_class_doc_weight=effective_row_class_doc_weight(),
                    half_life_hours=effective_recency_half_life_hours(),
                    mmr_lambda=mmr_lambda,
                    complementarity_beta=complementarity_beta,
                    embeddings_by_id=embeddings_by_id,
                    candidate_scorer=get_candidate_scorer(),
                    features_by_id=features_out,
                )
            if effective_session_vote() and final:
                with recall_timing.stage("session_vote"):
                    final = await _session_vote_join(
                        sm,
                        final,
                        user_id=user_id,
                        project=db_project,
                        subagent_working_before=subagent_working_before,
                        digested_raw_before=digested_raw_before,
                    )
            # Deliberately not gated on a non-empty `final`: "what did I do last
            # week?" has no content words for ranking — the time sweep IS the recall.
            # Resolved ONCE and handed down as *limit*, the same way complementarity_beta
            # is above: this knob is both the gate and the sweep depth, so a second read
            # inside the join could straddle an admin PUT and sweep with a limit the gate
            # never approved.
            if (k_boost := effective_temporal_k_boost()) > 0 and now:
                with recall_timing.stage("temporal_boost"):
                    final = await _temporal_k_boost(
                        sm,
                        final,
                        user_id=user_id,
                        query=query,
                        now=now,
                        project=db_project,
                        limit=k_boost,
                        subagent_working_before=subagent_working_before,
                        digested_raw_before=digested_raw_before,
                    )
            # Re-apply the row-class filter AFTER the two joins above, which
            # append verbatim turns post-finalize (both default ON: memorySessionVote,
            # memoryTemporalKBoost) and would otherwise smuggle `user`/`assistant`
            # rows into a digests-only recall — silently invalidating the very
            # substitutive measurement this filter exists for. Same shape and site as
            # the exclude_scope narrowing below: a pure Python drop, no extra query.
            # Membership is tested against the caller's raw list, which is equivalent to
            # the whitelisted one every leg applied (a name the whitelist would drop
            # cannot be any stored row's role), and `is not None` rather than truthiness
            # so an explicit empty list matches nothing here exactly as it does in SQL.
            if roles is not None:
                allowed = set(roles)
                final = [row for row in final if row["role"] in allowed]
            # Per-project opt-out applied to the SCOPE, not just the request's own
            # project: the own-project gate lives in recall_injection._project_memory_enabled,
            # but recall runs over a broader scope — a link-expanded set or (project=None) the
            # whole cross-project space — that can include OTHER projects the caller disabled.
            # Drop them here, after the vote/boost joins that append rows post-finalize. The
            # scope RESOLVES each project through the nearest-explicit-ancestor cascade
            # instead of testing exact membership, so a rowless descendant of an explicitly-OFF
            # ancestor is dropped too — the leak a flat key set could not see. NULL (global)
            # rows are never disable-able, and is_excluded(None) is always False, so they stay.
            if exclude_scope is not None:
                final = [row for row in final if not exclude_scope.is_excluded(row.get("project"))]
            # Same seam and shape as the exclude_scope drop above — after the
            # session-vote/temporal-boost joins so a row either of them appends
            # post-finalize is covered too, not just what _recall_candidates found.
            # Drops content the REQUESTING session itself captured seconds earlier,
            # which is otherwise indistinguishable from any other recalled memory and
            # would get read straight back into the conversation that just produced it.
            if exclude_session_id is not None:
                kept = [row for row in final if row.get("sessionId") != exclude_session_id]
                # In an empty injection event that had a non-empty candidate pool, every
                # pooled row belonged to the requesting session itself. On a (user, project)
                # corpus holding only ONE session, the strict drop above therefore guarantees
                # an empty recall for that session's entire life. The drop's rationale is
                # RECENCY (content captured "seconds earlier"), not the session's whole
                # history: a row older than _SELF_EXCLUSION_FALLBACK_AGE_SECONDS has since
                # been compacted out of the session's context window and is no longer
                # something it can already see. So when the strict drop leaves NOTHING at all,
                # re-admit just those older own-session rows instead of returning empty. Never a
                # widening of the normal path — it cannot fire while any other session
                # contributed a single surviving row — and it re-admits only out of `final`,
                # which the exclude_scope drop above has already filtered and which the
                # share-authorization predicate below still filters, so neither verdict can be
                # undone here.
                if final and not kept:
                    kept = _readmit_own_session(
                        final,
                        session_id=exclude_session_id,
                        now=now,
                        requester_agent_id=requester_agent_id,
                        agent_scoped=agent_scoped_readmit,
                    )
                final = kept
            # SQL searches the union, never consent. Filter after both append-only joins
            # so they cannot re-admit foreign NULL buckets or another owner's unshared keys.
            if project is not None and isinstance(user_id, list) and user_id:
                final = _share_authorized_rows(
                    final, caller=user_id[0], allowed=share_authorized_projects or {}
                )
        # Guarded independently of record_recall_stages' own guard: this call sits
        # inside recall's fail-open except, so an unguarded raise here would discard a
        # perfectly good result set and report "recall failed" — a metric turning into
        # an outage of the thing it measures.
        try:
            memory_metrics.record_recall_stages(user_id=_metrics_user_id(user_id), timings=timings)
        except Exception:  # noqa: BLE001 — a metric must never cost the recall result
            pass
        return [{k: v for k, v in row.items() if k not in _INTERNAL_ROW_KEYS} for row in final]
    except Exception as exc:  # noqa: BLE001 — recall is best-effort, never fatal
        logger.warn(
            f"[memory] recall failed for user_id={user_id} (query_len={len(query)}): "
            f"{type(exc).__name__}"
        )
        return []
