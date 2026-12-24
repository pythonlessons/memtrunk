"""Tiered memory consolidation worker: working -> episodic ->
semantic -> procedural.

MemTrunk memory feature: a 4-tier consolidation pipeline
in the memory service. Mirrors enrichment.py's
worker lifecycle (module-level task, start/stop, per-item exception isolation) and
its gating idiom (a server setting checked before any DB work).

Stages per tick, each directly unit-testable:

1. ``consolidate_working_to_episodic`` — sessions whose working turns have gone
   idle are digested (one ``role='summary'`` row via the summarizer seam) and their
   turns PROMOTED working->episodic (a tier relabel + ``consolidatedAt`` stamp,
   never a delete — the additive discipline).
2. ``consolidate_episodic_to_semantic`` — durable facts extracted from unconsumed
   digests; a fact verbatim-restating an existing one (embedding cosine >=
   ``memory_semantic_duplicate_ceiling``, or byte-identical text) REINFORCES it
   instead of inserting, and everything from ``memory_dedup_candidate_floor`` up to
   that ceiling is decided by the batched LLM adjudicator
   (``ingestion/adjudicator.py``) — fold, store-and-retire, or store alongside.
3. ``consolidate_to_procedural`` — how-to/workflow rows extracted from the same
   digest batch (no dedup pass in v1 — digests are stamped after processing, so a
   digest is never re-mined).

Everything is fail-open: a summarizer/embedder error skips the item this tick and
the un-stamped rows are retried next tick.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple, cast

import asyncpg.exceptions
import sqlalchemy.exc
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession, async_sessionmaker

from ..clients.embedder_client import current_embedder_model, embed_documents_off_loop, get_embedder
from ..repositories.erase_guard import SourceErasedError, require_sources, shown_fact_rows
from ..repositories.events import emit_memory_event
from ..repositories.restatement import expect_target, facts_of_session, require_targets
from ..repositories.session_memory import is_statement_timeout
from ..shared import extensions
from ..shared.access_mode import access_grace_cutoffs
from ..shared.models import (
    MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES,
    MEMORY_NON_PROMOTABLE_SESSION_KINDS,
)

# Absolute on purpose: relatively importing the top-level metrics module from inside a
# memory/ subpackage can silently resolve to a memory-local `metrics`.
from ..shared.platform import metrics
from ..shared.platform.clock import iso_after_seconds, now_iso
from ..shared.platform.logs import logger
from ..shared.platform.periodic import (
    run_periodic,
    start_periodic,
    stop_periodic,
)
from ..shared.pricing_catalog import estimate_cost_with_registry
from ..shared.project_scope import deep_state_for_project
from ..shared.runtime_config import (
    bool_setting,
    get_settings,
    int_setting,
    optional_int_setting,
    server_settings,
)
from ..shared.text_scrub import scrub_secrets_text
from .adjudicator import (
    DAILY_LLM_SPEND_CAP_USD,
    adjudicate,
)
from .concepts import extract_concepts
from .consolidation_memory_gate import (
    DeepGateCache,
    DeepScope,
    MemoryGateDiscard,
    deep_forbidden,
    discard_if_memory_off,
    load_deep_scope,
    memory_off_verdict,
)
from .consolidation_throttle import RateLimiter, limiter_for
from .contamination import ALGORITHM_VERSION, score_contamination
from .dedup_label_hook import emit_ingest_labels
from .digest_coverage import covered_turns
from .fact_quality import claim_reject_reason
from .ingest_plan import (
    FACT_BASE_CONFIDENCE,
    PROCEDURE_BASE_IMPORTANCE,
    IngestPlan,
    PlanHooks,
    plan_ingest,
    procedure_ingest_kwargs,
)
from .ingest_plan import verbatim_match as _verbatim_match
from .item_progress import (
    _INSTANCE_TAG,
    _WORKER_LABEL,
    _ItemCeilingExceeded,
    _ItemProgress,
    _ItemStalled,
)
from .spend_meter import SpendMeter, current_spend_meter, spend_meter_scope
from .summarizer import (
    ProgressCallback,
    Summarizer,
    SummarizerUnavailableError,
    _known_facts_block,
    digest_chunk_settings,
    pack_digest_chunks,
)
from .summarizer_resolution import (
    LLM_DIGESTS_ONLY,
    _is_llm_summarizer,
    _run_with_failover,
    _run_with_failover_served,
    fallback_cap_reached,
    llm_summarizer_available_for,
    resolve_summarizer_for_user,
    resolve_summarizer_key_source,
)

# Module-level bindings (patchable seams); None / 0.0 when no extension registers a measurement.
judge_after_digest = extensions.get_after_digest()
USEFULNESS_TIMEOUT_S = (
    timeout_s() if (timeout_s := extensions.get_after_digest_timeout_s()) else 0.0
)

_task: asyncio.Task[None] | None = None

# Durable claimable consolidation queue.
# Idle sessions swept into the queue per tick (an idempotent upsert; a bigger sweep
# than one claim batch so a backlog is enqueued in few ticks and then drained).
_ENQUEUE_SCAN_LIMIT = 500
# Assumed output tokens per summarizer call for the conservative spend estimate.
_DIGEST_OUTPUT_TOKENS_ESTIMATE = 2048
# Non-zero floor for the per-digest cost estimate so the daily cap ALWAYS accrues even
# when the model is unpriced (a 0 estimate would let spend run unbounded — err toward
# the cap biting).
_MIN_DIGEST_COST_USD = 0.005
# statement_timeout is a fault the worker inflicts on itself (see
# is_statement_timeout), unlike an external event such as a connection loss.
# The free-defer cap is small and FIXED, independent of consolidationDeadLetterThreshold
# -- but it does NOT bound total spend, and it RE-ARMS: fail() resets the streak
# fields (deferrals/lastDeferReason) on every counted failure, so each dead-letter
# cycle is 2 free defers + 1 counted fail, and EVERY one of those re-spends the LLM
# digest call this job already paid for (the whole transaction rolls back
# on failure). Worst case before dead-lettering is therefore 5 such cycles = 15
# total digest calls (10 free + 5 counted) -- vs 30 for the OTHER
# dead_threshold-capped reasons (connection_lost, summarizer_unavailable, whose free
# window IS dead_threshold itself) -- vs exactly 5 pre-fix, when every occurrence
# counted. The cap exists to give a transient timeout a couple of off-peak retries
# before it starts consuming dead-letter budget like a poison item; the real win is
# the raised per-statement cap itself (most timeouts now just succeed) and the
# honest "statement_timeout" label on the ones that still don't.
_STATEMENT_TIMEOUT_MAX_FREE_DEFERS = 2
# Same shape and the same economics for a stall (the item stopped making
# progress and was cancelled), with one asymmetry that argues FOR free defers: unlike a
# statement_timeout, which is largely deterministic on retry, a stall is usually
# TRANSIENT -- a hung upstream HTTP call, a wedged connection -- so a couple of retries
# genuinely succeed. What keeps the budget small and FIXED (rather than scaling with
# consolidationDeadLetterThreshold, as connection_lost/summarizer_unavailable do) is the
# cost: every retry re-spends the ENTIRE map-reduce digest this job already paid for
# (a very large session is costly to digest; the whole
# transaction rolls back, so nothing is salvaged). And it RE-ARMS -- fail() resets the
# streak fields -- so the worst case before dead-lettering is 5 cycles of (2 free defers
# + 1 counted fail) = 15 digests, matching statement_timeout's bound exactly.
_STALL_MAX_FREE_DEFERS = 2
# The upper bound of consolidationLookahead: digest calls of one user in flight together.
_MAX_LOOKAHEAD = 8

# Runtime queue tunables — API-only server settings, each read with a
# fail-safe default so a partial/monkeypatched settings dict still resolves.
#
# THROUGHPUT SIZING — not the obvious relation, so size against this and not
# against batch/interval alone. This worker registers NO wake event: its run_periodic call
# passes neither `wake` nor `wake_min_gap` (only the ENRICHMENT worker gets one),
# so its loop is strictly sequential and non-overlapping — `await tick()`, then
# `await asyncio.sleep(interval())`, the sleep added on top of however long the tick took and
# never clock-aligned. Achieved throughput is therefore
#     batch / (tick_seconds + interval) * 60   sessions/min
# and NOT the naive batch / interval * 60. The dependency is on this worker's NO-WAKE
# registration, not on run_periodic being sequential in general — it no longer is, so giving
# this worker a wake event would invalidate the formula above.
#
# consolidationMaxRequestsPerMinute and consolidationMaxConcurrency compose via MIN, never
# independently: at a per-digest latency of L seconds, concurrency alone ceilings the worker
# at concurrency / L * 60 sessions/min, so the RATE cap binds only while
# L < concurrency / rpm * 60 — 5s at the values below (concurrency 5, rpm 60). A real digest
# call runs seconds to tens of seconds, so in HEALTHY operation the rate cap is INERT and
# concurrency is what binds; raising the rate alone moves nothing. The rate cap earns its
# place on the FAILURE path: the fail-closed pool gate raises during candidate
# selection, before any UPSTREAM provider request (the digest's own POST into
# this instance's /v1/messages is still made, and is what returns the 529), so a cap-driven
# rejection comes back in milliseconds instead of after an upstream round-trip — L collapses
# far under that threshold and the rate cap becomes the binding constraint on what would
# otherwise be a retry storm against a pool already refusing work.
# It is a failure-path rail, not a throughput lever.
#
# The unit is CALL-STARTS, not sessions: one session's digest is
# ceil(turns / chunk) map calls plus an optional synthesis reduce call, so 60 rpm is not 60
# sessions/min.
#
# The interval is the strongest multiplier in that formula, and its floor is a FORMULA, not a
# constant: the host requires stale_window_sec(interval) > consolidationStallTimeoutSec,
# where the host watchdog's stale_window_sec(i) = max(workerStaleMultiplier * i,
# _MIN_STALE_SEC). The floor is consolidationStallTimeoutSec / workerStaleMultiplier,
# EXCLUSIVE — 61s at today's defaults (300 and 5.0), both admin-settable, so quoting a bare
# number here would go stale the moment either moves. It is NOT 241s: tick duration is
# decoupled from watchdog staleness (touch_heartbeat fires on every completed progress
# unit), so the item deadline no longer bears on this bound at all.
_QUEUE_DEFAULTS: dict[str, Any] = {
    "consolidationBatchSize": 64,
    "consolidationPromoteChunkSize": 500,
    # <= 0 or None = UNLIMITED — the OPPOSITE polarity from dailyDigestSpendCapUsd below,
    # whose stored 0 means "unset, inherit the default". See consolidation_throttle.py.
    "consolidationMaxRequestsPerMinute": 60.0,
    # le=5 (embedder.py's Field) bounds DB-pool capacity, independent of
    # consolidationMaxRequestsPerMinute's call-start ceiling above — a pool rail cannot move
    # because a rate cap did, and vice versa. The default sits ON that ceiling, so it spends
    # the whole "at most half the pool" allowance on digests.
    "consolidationMaxConcurrency": 5,
    "consolidationLookahead": 1,
    "consolidationBackoffBaseSec": 60.0,
    "consolidationBackoffMaxSec": 3600.0,
    # How long an item may publish NO progress before it is cancelled. This,
    # not a wall-clock budget, is the liveness bound: it must sit above the slowest
    # single unit of work (one summarizer completion, _API_TIMEOUT_S = 60s, or one
    # DB step already capped by consolidationStatementTimeoutMs) and below the
    # watchdog's stale window (the host validates the latter).
    "consolidationStallTimeoutSec": 300.0,
    # The ABSOLUTE backstop for a pathological item that trickles progress
    # forever, NOT an expected budget (it was the latter until progress-based liveness
    # replaced the guessed per-item deadline). The default is 2400s. A session that needs
    # longer than that needs a higher stored value.
    "consolidationItemDeadlineMaxSec": 2400.0,
    "consolidationDeadLetterThreshold": 5,
    # The reaper's LEGACY no-heartbeat lease (see effective_claim_lease_sec).
    # 900s. The heartbeat leg (2 * consolidationStallTimeoutSec) judges a claim that has
    # a heartbeat, so this leg only has to cover a worker that never wrote one.
    "consolidationClaimLeaseSec": 900.0,
    # Worker-side override of the memory-pool listener's 5s SET
    # LOCAL statement_timeout; applied only inside _digest_and_store's own
    # write transaction (_apply_worker_statement_timeout). Every other memory-pool
    # transaction keeps the listener's 5s request-path default unchanged.
    "consolidationStatementTimeoutMs": 60000,
    "dailyDigestSpendCapUsd": DAILY_LLM_SPEND_CAP_USD,
    "consolidationGateDeferSec": 600.0,
    "consolidationGateDeferMaxSec": 3600.0,
    "consolidationFaultDeferAlertThreshold": 5,
}

# Transcript prefix embedded as the `<known_facts>` retrieval query. Bounds
# one extra embed call per digest; the leading turns carry the session's topic, and the
# block only needs to be topically close, not exhaustive.
_KNOWN_FACTS_QUERY_CHARS = 4000
_DIGEST_BATCH = 32  # unconsumed digests mined for facts/procedures per tick
_REINFORCE_IMPORTANCE_STEP = 0.1
_FACT_BASE_IMPORTANCE = 0.6
_PROCEDURE_BASE_IMPORTANCE = PROCEDURE_BASE_IMPORTANCE
_FACT_BASE_CONFIDENCE = FACT_BASE_CONFIDENCE
_DECISION_CONFIDENCE = 0.7
# Lifecycle math (agentmemory's anchored variant): weekly linear decay
# with a floor; soft-retire only decayed-to-floor rows that were never reinforced.
_DECAY_PER_WEEK = 0.05
_DECAY_FLOOR = 0.05
_RETIRE_THRESHOLD = 0.1


def memory_consolidation_enabled() -> bool:
    """True when the tiered consolidation switch is on (default ON, closed on a cold cache).

    Fail-open to OFF if settings cannot be read — mirrors
    enrichment.memory_enrichment_enabled().
    """
    return bool_setting("memoryConsolidationEnabled")


async def deep_memory_enabled_for(
    sm: async_sessionmaker[AsyncSession],
    user_id: str,
    project: str | None,
    cache: DeepGateCache,
) -> bool:
    """Per-(user, project) Deep memory gate: True when the
    user has enabled Deep memory (LLM consolidation) for *project* OR for its nearest enabled
    filesystem-path ancestor, unless a nearer explicit-OFF overrides it (deep_state_for_project).
    Opt-in / default-OFF unless the user's ADMIN Deep default is ON (the root default of a project
    with no explicit ancestor), and always OFF under an admin FORBID; a None project (the "(none)"
    bucket) is NEVER eligible. The user's ``DeepScope`` (explicit sets plus the admin verdict) is
    loaded once and cached in *cache* (keyed by user_id) for the caller's scan. FAIL-SAFE: any lookup error resolves to False (skip) and never raises — the
    worker survives, and a gate failure can never trigger unpaid-for LLM spend on an unverified
    project (a transient error just defers to the next tick).
    """
    if project is None:
        return False
    if user_id not in cache:
        try:
            async with sm() as session:
                cache[user_id] = await load_deep_scope(session, user_id)
        except Exception as exc:  # noqa: BLE001 — fail-safe skip, never break the worker
            logger.warn(
                f"[MemoryConsolidation] deep-memory gate lookup failed for user_id={user_id}: "
                f"{type(exc).__name__}"
            )
            return False
    enabled, disabled, root_default, forbidden = DeepScope(*cache[user_id])
    if forbidden:
        return False
    return deep_state_for_project(project, enabled, disabled, root_default=root_default)


async def _insert_derived_row(
    sm: async_sessionmaker[AsyncSession],
    row: dict[str, Any],
    *,
    session: AsyncSession | None = None,
) -> int | None:
    """Insert one derived memory row + its concept links; return its id or None.

    *session*: when given, the insert flushes onto it and the CALLER commits —
    no try/except here, so a failure propagates and the caller's shared transaction rolls
    back the whole attempt. When omitted (default), unchanged: its own session + commit,
    fail-open (a failure is logged and this returns None instead of raising).
    """
    from ..repositories.session_memory import insert_concepts, insert_memories  # noqa: PLC0415

    async def _write(s: AsyncSession) -> int:
        ids = await insert_memories(s, [row], current_model=current_embedder_model())
        concept_rows = [
            {"memoryId": ids[0], "userId": row["userId"], "concept": concept}
            for concept in (row.get("concepts") or [])
        ]
        if concept_rows:
            await insert_concepts(s, concept_rows)
        return ids[0]

    if session is not None:
        return await _write(session)
    try:
        async with sm() as owned:
            result = await _write(owned)
            await owned.commit()
        return result
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryConsolidation] derived-row insert failed: {exc}")
        return None


def _queue_settings() -> dict[str, Any]:
    """Runtime queue tunables from server settings, each with a fail-safe default so a
    partial/monkeypatched settings dict still resolves."""
    try:
        server = server_settings()
    except Exception as exc:  # noqa: BLE001 — fall back to defaults, never break the worker
        logger.debug(f"queue settings defaulted: {type(exc).__name__}")
        server = {}
    return {key: server.get(key, default) for key, default in _QUEUE_DEFAULTS.items()}


def _promote_chunk_size(cfg: dict[str, Any]) -> int:
    """Clamp consolidationPromoteChunkSize to [50, 2000] — an admin-settable
    knob, unlike the other _QUEUE_DEFAULTS entries it feeds into a range() step. An
    unclamped 0 raises ValueError inside promote_and_stamp/stamp_consolidated; a negative
    value makes that range() empty, silently skipping every promotion while the job still
    reports done. Both are closed here rather than at the two call sites."""
    return max(50, min(2000, int(cfg["consolidationPromoteChunkSize"])))


def _digest_rate_limit(cfg: dict[str, Any]) -> float | None:
    """consolidationMaxRequestsPerMinute as a rate for consolidation_throttle.limiter_for.

    Deliberately NOT clamped, unlike _promote_chunk_size: every out-of-range value here is
    already meaningful. <= 0 means unlimited (as does None), which is why the Pydantic bound
    is ge=0.0 rather than ge=1 — a 0 is an operator turning pacing off, not a value to
    reject or coerce.
    """
    raw = cfg["consolidationMaxRequestsPerMinute"]
    return None if raw is None else float(raw)


def _estimate_digest_cost_usd(turns: list[dict[str, Any]], *, chunks: int) -> float:
    """Conservative per-digest USD estimate for the daily spend accumulator.

    Prices the transcript (~4 chars/token input) plus a full output budget PER CHUNK at
    the configured default summarizer model via pricing_registry, then floors at a small
    non-zero minimum so an unpriced model can never let spend run past the cap
    unaccounted. Never raises — any pricing error resolves to the floor.

    *chunks* comes from ``pack_digest_chunks`` rather than from ceil(turns/chunk_turns):
    the packer's char budget is what decides how many calls a session costs, so
    a count derived any other way would drift from the spend it is meant to bound. The
    input side is MORE accurate too — with the per-turn 4,000-char
    truncation gone, the summed content length is now what is actually sent, where before
    it over-priced small-turn sessions and under-priced large-turn ones.
    """
    try:
        chars = sum(len(str(t.get("content") or "")) for t in turns)
        priced = estimate_cost_with_registry(
            "anthropic",
            get_settings().memory_summarizer_model,
            input_tokens=chars // 4,
            output_tokens=_DIGEST_OUTPUT_TOKENS_ESTIMATE * chunks,
        )
    except Exception as exc:  # noqa: BLE001 — estimate must never break the worker
        logger.debug(f"[MemoryConsolidation] digest cost estimate defaulted: {type(exc).__name__}")
        priced = 0.0
    return max(priced, _MIN_DIGEST_COST_USD)


def effective_consolidation_window_chars() -> int:
    """Unconsolidated-character ceiling that makes a LIVE session eligible for consolidation,
    or 0 to turn the whole size trigger off and drain idle-only.

    A PATHOLOGY GUARD, deliberately not the normal path — the turn leg
    (``digestChunkTurns``, derived rather than configured for the reason below) is what
    ordinarily fires, and it is the leg that makes the trigger cost-neutral: at or under
    the chunk size a window is ONE summarizer call, exactly what those turns would have
    cost inside the idle pass's map-reduce. The char leg exists only because turn content
    is capped per row at ``session_content_max_bytes`` (64 KiB), so a few outsized turns
    can outweigh a whole ordinary window long before 60 of them accumulate.

    The DEFAULT is sized against window length, not against a token budget. Sizing
    it against the per-user ``user_summarizer_config.maxTokens`` was considered and rejected
    at the root: that value reaches ``_complete`` as the REPLY budget (max 8192), so
    4 chars/token would have set the ceiling near 32k. A ceiling that low trips on an
    ordinary full 60-turn window and manufactures one-turn windows that pay a whole LLM call
    plus the ``_MIN_DIGEST_COST_USD`` floor to summarize one message, which raises the digest
    call count sharply. 100,000 sits well above an ordinary full window, so it fires only on
    the heaviest windows and never on the long sessions.

    Dropping the leg entirely would be exactly cost-neutral and is still wrong: at a large
    per-turn size a 60-turn window runs to hundreds of thousands of chars and the tail
    passes the summarizer model's context, where a 400/413 becomes
    ``SummarizerPermanentError`` and the chunk is SKIPPED — the heaviest sessions, with the
    most to summarize, would be the ones that silently get nothing.

    Optional, not plain int_setting: a stored 0 is the operator's real "turn the size
    trigger off, go back to idle-only", which ``admin or env_default`` would read as unset.
    hi is a safety bound with headroom rather than a restatement of the default — widening
    the guard is legitimate, and ``digestMaxTurns`` plus the 400/413 path still backstop
    overflow above it.
    """
    return optional_int_setting(
        "memoryConsolidationWindowChars",
        env_default=get_settings().memory_consolidation_window_chars,
        lo=0,
        hi=500_000,
    )


def synthesis_enabled() -> bool:
    """Whether an idle session's WINDOW DIGESTS get one roll-up pass of their own.

    Live-session consolidation digests a session incrementally, which is why recall can reach
    it at all — but it also turned one long session into one ``role='summary'`` row PER
    WINDOW, and a sequential fold of independent windows has no view across them: five
    partial episodes compete for the same injection budget and none of them knows the shape
    of the session.
    Synthesis is the reduce step that was missing: at the idle reconciliation point, ONE
    pass over those summaries (never over the raw turns they compressed) writes a single
    coherent roll-up that supersedes them.

    It reads the summaries, so its input is ~5-10k tokens no matter how large the session
    was, which is what makes a deliberately better model affordable here — and the model is
    NOT resolved from this switch or any other setting: it comes from the per-(user, task)
    ``user_summarizer_config`` chain under the ``synthesis`` task, the same mechanism
    digest/facts/procedures/adjudicator already use, so tiering is config rather than code.
    With no ``synthesis`` row configured the chain resolves to exactly what ``digest``
    would have (the env-default tail), i.e. today's model — the tier is a choice, not a
    requirement.

    Default ON, and it acts only when consolidation is enabled. It is a second LLM call per
    idle session and it changes what recall sees (the windows stop surfacing), which is an
    operator's decision, not a silent upgrade.
    """
    return bool_setting("memorySynthesisEnabled", default=get_settings().memory_synthesis_enabled)


def contamination_shadow_enabled() -> bool:
    """Whether promotable turns are measured for contamination in shadow mode.

    Measurement only: the observation cannot abort or retry promotion, so toggling it
    changes telemetry, never what is stored. Default OFF.
    """
    return bool_setting(
        "memoryContaminationShadowEnabled",
        default=get_settings().memory_contamination_shadow_enabled,
    )


def _synthesis_turns(summaries: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """*(ts, text)* window digests shaped as the turn list every summarizer's
    ``summarize_session`` already accepts.

    ``role="summary"`` is not cosmetic — it is the assertion the synthesis payload carries
    about itself: this pass reads DIGESTS, never the verbatim turns they compressed, which
    is both what keeps its input small enough for a premium model and what keeps a
    prompt-injected turn one extraction further away from it.
    """
    return [{"ts": ts, "role": "summary", "content": text} for ts, text in summaries]


def _estimate_synthesis_cost_usd(summaries: list[tuple[str, str]]) -> float:
    """USD estimate for ONE synthesis call, priced on the summaries it actually reads.

    Charged after the fact rather than reserved before it, unlike the digest estimate: the
    input is only known once the window digests have been read, and the pre-call cap that
    gates the digest already bounds a user to at most one over-budget job per tick — the
    synthesis pass rides that same job and adds one bounded call to it.
    """
    try:
        chars = sum(len(text) for _ts, text in summaries)
        priced = estimate_cost_with_registry(
            "anthropic",
            get_settings().memory_summarizer_model,
            input_tokens=chars // 4,
            output_tokens=_DIGEST_OUTPUT_TOKENS_ESTIMATE,
        )
    except Exception as exc:  # noqa: BLE001 — estimate must never break the worker
        logger.debug(
            f"[MemoryConsolidation] synthesis cost estimate defaulted: {type(exc).__name__}"
        )
        priced = 0.0
    return max(priced, _MIN_DIGEST_COST_USD)


def effective_claim_lease_sec(cfg: dict[str, Any]) -> float:
    """The reaper's LEGACY-leg lease: ``consolidationClaimLeaseSec`` alone.

    Judges only a ``claimed`` row with NO progress heartbeat — an instance that crashed
    before completing its first unit of work, or an old blue-green colour predating the
    heartbeat (see ``reclaim_stale_claimed``'s two-cutoff predicate). It is a
    ``claimedAt``-age question, so it can only ever be a worst-case guess.

    The ``max(..., 2 * consolidationItemDeadlineMaxSec)`` floor this used to apply
    is GONE, and its removal is not a relaxation: the floor existed solely
    because ``claimedAt`` could not distinguish "the worker died" from "the worker is still
    chewing on a legitimately huge session", so the lease had to exceed the largest
    per-item deadline the worker might be under. A persisted progress heartbeat answers
    that question directly and far more truthfully, so the doubling now protects nothing —
    and it coupled the lease to a knob whose meaning changed (that cap is a pathological
    backstop, which as a doubled floor would have pushed the legacy lease far above the
    heartbeat leg). The default lease is 900s.

    Both readers (the tick reaper below, and the dead-letter endpoint's ``staleClaimed``
    view) MUST resolve BOTH cutoffs through this helper and
    :func:`effective_heartbeat_cutoff_sec` — a view judging staleness by its own rule would
    disagree with the reaper about what is stale. Missing keys fall back to the queue
    defaults so a partial settings dict still resolves safely.
    """
    return float(
        cfg.get("consolidationClaimLeaseSec", _QUEUE_DEFAULTS["consolidationClaimLeaseSec"])
    )


def effective_heartbeat_cutoff_sec(cfg: dict[str, Any]) -> float:
    """Silence window past which a claim that HAS published progress is reclaimed:
    ``2 * consolidationStallTimeoutSec``.

    Derived rather than separately configured, because it is the same question one hop out:
    a live worker rearms its own stall deadline on every completed unit of work, so it also
    refreshes its persisted heartbeat at least once per ``min(30s, stall/3)`` seconds
    (:class:`_ItemProgress`) — at the 300s default that is a write every 30s against a 600s
    cutoff, a 20x margin, while still reclaiming a genuinely wedged claim 4x sooner than the
    legacy lease. A separate knob could be set to contradict the stall timeout it depends
    on, which is the one way this leg could reclaim a live claim.
    """
    return 2.0 * float(
        cfg.get("consolidationStallTimeoutSec", _QUEUE_DEFAULTS["consolidationStallTimeoutSec"])
    )


async def _paused_at_fallback_cap(sm: async_sessionmaker[AsyncSession], user_id: str) -> bool:
    """True when a user who holds to an LLM summarizer has no candidate only because the fallback
    summarizer spent its daily cap. The job then waits for the next UTC day. A failed spend read
    gives False, and the job takes the shorter fault defer."""
    if not LLM_DIGESTS_ONLY.get():
        return False
    try:
        return await fallback_cap_reached(sm, user_id) is not None
    except Exception as exc:  # noqa: BLE001 - a failed read must not park a job for a day
        logger.warn(f"[MemoryConsolidation] cap lookup failed: {type(exc).__name__}")
        return False


def _seconds_until_next_utc_day(now: datetime | None = None) -> float:
    """Seconds from *now* (default: the real current UTC time) until the next UTC midnight —
    the ``release()`` defer for a budget-cap-hit skip: the daily spend bucket
    (``digest_spend``, keyed by UTC calendar date) can't free up before its day rolls, so any
    shorter defer would just re-hit the same cap on the next tick. Accepts an explicit *now*
    so the boundary math is unit-testable without freezing the wall clock."""
    now = now or datetime.now(UTC)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (tomorrow - now).total_seconds()


def _fault_defer_sec(deferrals: int, gate_defer_sec: float, max_defer_sec: float) -> float:
    """Exponential backoff for a fault-kind ``release()``: ``min(gate_defer_sec
    * 2**deferrals, max_defer_sec)``, the same shape as ``fail()``'s own attempt backoff. *deferrals*
    is the job's CURRENT (pre-release) count, so a persisting infra fault backs off across ticks
    instead of hammering the same short cadence forever; a deliberate release (gate_off/budget_cap)
    does not call this and keeps today's fixed cadence unchanged."""
    return min(gate_defer_sec * (2**deferrals), max_defer_sec)


def _unavailable_defer_sec(
    exc: SummarizerUnavailableError, deferrals: int, gate_defer_sec: float, max_defer_sec: float
) -> float:
    """Backoff for a ``summarizer_unavailable`` release: the server's own retry hint when it gave
    one (the gateway's daily spend cap names its reset), clamped to the same
    [``gate_defer_sec``, ``max_defer_sec``] window as every fault release so a hint can neither
    hammer the tick nor park the item past its bound. Monthly and token caps name no reset, so
    they take the ordinary exponential backoff."""
    if (hint := exc.retry_after_s) is None:
        return _fault_defer_sec(deferrals, gate_defer_sec, max_defer_sec)
    return min(max(hint, gate_defer_sec), max_defer_sec)


def _defer_streak(job: dict[str, Any], reason: str) -> int:
    """The job's pre-release consecutive-deferral count FOR *reason*.

    ``deferrals`` is a per-reason streak that ``release()`` resets to 1 whenever the
    reason changes, so it is only meaningful paired with the ``lastDeferReason`` it was
    counted for: a job parked on 9 ``gate_off`` deferrals is at streak 0 for its first
    fault, not 9 — otherwise that first fault would jump straight to the backoff clamp
    and trip the recurring-fault alert on a single occurrence."""
    return job["deferrals"] if job["lastDeferReason"] == reason else 0


def _is_connection_lost(exc: Exception) -> bool:
    """The asyncpg#1299 shape: a mid-operation connection loss surfaces as a bare
    ``sqlalchemy.exc.DBAPIError`` (asyncpg's ``_asyncpg_error_translate`` table has no
    mapping for ``ConnectionDoesNotExistError`` or its ``PostgresConnectionError``
    parent, so no more specific ``sqlalchemy.exc`` subclass ever applies) wrapping an
    ``asyncpg.exceptions.ConnectionDoesNotExistError`` as its ``.orig.__cause__``.
    Mirrors the host's request-path classification verbatim — kept
    local rather than shared, since this package may not import the host's utilities and
    a new cross-package leaf wasn't judged worth it for a two-call-site check.
    Deliberately narrow: a broad ``isinstance(exc, DBAPIError)`` would hide a genuine
    data-integrity bug behind indefinite fault-kind deferral instead of fixing this one."""
    return isinstance(exc, sqlalchemy.exc.DBAPIError) and isinstance(
        getattr(getattr(exc, "orig", None), "__cause__", None),
        asyncpg.exceptions.ConnectionDoesNotExistError,
    )


def fact_quality_gate_enabled() -> bool:
    """Live admin gate for the structural fact-quality gate (default ON)."""
    return bool_setting(
        "memoryFactQualityGateEnabled", default=get_settings().memory_fact_quality_gate_enabled
    )


def _keep_claim(text: str, *, gate_on: bool) -> bool:
    """Whether *text* survives the structural quality gate, counting each rejection.

    Counting lives here rather than in `ingest_facts` so a rejected claim is attributed to
    the reason it was refused and never reaches the dedup bands at all — the gate's whole
    point is to keep malformed text out of a permanent row, not to classify it.
    """
    if not gate_on or (reason := claim_reject_reason(text)) is None:
        return True
    metrics.record_fact_ingest_outcome("rejected_low_quality")
    logger.debug(f"[MemoryConsolidation] quality gate rejected a claim: {reason}")
    return False


def _origin_promotable(turn: dict[str, Any]) -> bool:
    """Whether *turn*'s capture-time provenance permits promoting it into a durable tier.

    A PRECONDITION, not a weight. A turn that fails here is withheld from the digest input
    entirely, so it contributes nothing to the episodic summary and can produce neither a
    semantic fact nor a procedural row — it is not promoted at all, rather than promoted
    with a lower score. That makes the class behind much of the
    semantic-tier debris (subagent self-narration) unreachable regardless of extractor
    or prompt, which is what deleting a first-person heuristic could not achieve. Mirrors
    the shape of openclaw's `trustedOrigin && sessionKind === "interactive"` gate.

    NULL PASSES. Both columns are NULL on every turn captured before they existed, and NULL
    means "provenance was not recorded", not "provenance is hostile" — failing it would
    silently stop consolidating the entire pre-migration corpus. Only a POSITIVELY
    disqualifying value withholds a turn. The conservative-default rule this pairs with
    binds the WRITER (classify_origin never infers 'owner' without positive evidence), not
    the reader.

    The disqualifying values live in shared/models.py because retention reads the same fact:
    memory/repositories/session_memory._expiry_clause must exempt a turn withheld here from
    digest-gated expiry, since withholding guarantees it never gets a digest.
    """
    return (
        turn.get("tier") != "agent_reported"
        and turn.get("role") != "agent_reported"
        and turn.get("originClass") not in MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES
        and turn.get("sessionKind") not in MEMORY_NON_PROMOTABLE_SESSION_KINDS
    )


def _split_promotable(
    turns: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """*turns* split into the ones the digest may read and the ones withheld from it."""
    promotable: list[dict[str, Any]] = []
    withheld: list[dict[str, Any]] = []
    for turn in turns:
        (promotable if _origin_promotable(turn) else withheld).append(turn)
    return promotable, withheld


_contamination_log_times: dict[str, float] = {}


def _contamination_log_due(kind: str) -> bool:
    now = time.monotonic()
    if (previous := _contamination_log_times.get(kind)) is not None and now - previous < 60:
        return False
    _contamination_log_times[kind] = now
    return True


def _observe_contamination(turn: dict[str, Any]) -> None:
    result = score_contamination(str(turn.get("content") or ""))
    metrics.record_contamination_score(result.score, result.reasons)
    if result.flagged and _contamination_log_due("flagged"):
        logger.warn(
            "[MemoryConsolidation] contamination shadow flagged",
            meta={
                "version": ALGORITHM_VERSION,
                "turn_id": turn["id"],
                "score": result.score,
                "reasons": list(result.reasons),
                "discussion_discount": "discussionContext" in result.reasons,
            },
        )


def _record_contamination_error() -> None:
    try:
        metrics.record_contamination_error()
        if _contamination_log_due("error"):
            logger.warn(
                "[MemoryConsolidation] contamination shadow error",
                meta={"version": ALGORITHM_VERSION},
            )
    except Exception:  # noqa: BLE001 — even error reporting must not change the digest
        return


def known_facts_enabled() -> bool:
    """Live admin gate for the digest ``<known_facts>`` block (default ON)."""
    return bool_setting(
        "memoryKnownFactsEnabled", default=get_settings().memory_known_facts_enabled
    )


def effective_known_facts_k() -> int:
    """How many stored claims the digest's ``<known_facts>`` block may carry. 0 = none, so
    it resolves through optional_int_setting: a stored 0 is the operator turning the block
    off by width, not a request to inherit the env default."""
    return optional_int_setting(
        "memoryKnownFactsK", env_default=get_settings().memory_known_facts_k, lo=0, hi=100
    )


def _digest_known_facts_k() -> int:
    """How many stored claims the next digest prompt carries: 0 while the block is off."""
    return effective_known_facts_k() if known_facts_enabled() else 0


def digest_input_is_session_local() -> bool:
    """True when the digest prompt holds no stored fact, so the digest call depends on its own
    turns alone. The known facts come from what earlier digests of the same session stored.
    ``_known_facts_for_digest`` reads the same count, so this answer and the prompt cannot drift
    apart."""
    return _digest_known_facts_k() <= 0


async def _known_facts_for_digest(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    turns: list[dict[str, Any]],
    project: str | None,
    session_id: str | None,
) -> tuple[list[str], list[Mapping[Any, Any]]]:
    """The stored facts of the session (*project*, *session_id*) closest to *turns*, for the
    digest prompt's ``<known_facts>`` block: the texts and the rows behind them.

    No fact of another session is shown, so no prompt can carry its text into this session. An
    erase can take a shown fact and leave the sources of the writer. So the writer passes the rows
    as ``shown`` to ``require_sources`` in its write transaction. A fact that the character budget
    cuts, or whose row is gone at this read, is not returned.

    Cross-CALL restatement is structurally invisible to any prompt rule: a chunked session
    is digested in several independent calls, so neither sees the other's output. Showing
    the model what is already stored is the only place that duplicate class can be refused
    before it is written.

    FAIL-OPEN in every degraded case — gate off, k of 0, no session, no embedder model yet, a
    failed embed, a query error, no rows — returns two empty lists, and the digest then runs with
    no block at all. The texts are secret-scrubbed on the way out: they
    are attacker-influenced (a stored fact can carry markup planted in the session that
    produced it) and the summarizer prompt is a new place for them to surface.
    """
    if (k := _digest_known_facts_k()) <= 0 or not session_id:
        return [], []
    from ..repositories.session_memory import top_known_facts  # noqa: PLC0415

    if (model := current_embedder_model()) is None:
        return [], []
    try:
        # Before the embedding call: a session with no fact of its own needs none.
        async with sm() as session:
            if not await facts_of_session(session, user_id, project, session_id):
                return [], []
        query = " ".join(str(t.get("content") or "") for t in turns)[:_KNOWN_FACTS_QUERY_CHARS]
        vecs = await embed_documents_off_loop(
            get_embedder(), [query], log_prefix="consolidation:known_facts"
        )
        if not vecs or vecs[0] is None:
            return [], []
        rows = await top_known_facts(
            sm,
            user_id=user_id,
            session_id=session_id,
            project=project,
            query_vector=vecs[0],
            embedding_model=model,
            limit=k,
        )
        facts = [
            (row["id"], row["content"], text)
            for row in rows
            if (text := scrub_secrets_text(row["content"]).strip())
        ]
        # The character budget can cut the list, and an erase of a cut fact must not discard.
        # The neutralizer escapes a closing tag inside a fact, so each tag ends one rendered fact.
        rendered = _known_facts_block([text for _, _, text in facts]).count("</known_fact>")
        if not (facts := facts[:rendered]):
            return [], []
        async with sm() as session:
            contents = {fact_id: content for fact_id, content, _ in facts}
            shown = await shown_fact_rows(session, user_id, contents)
    except Exception as exc:  # noqa: BLE001 — fail open: no block, digest unchanged
        logger.warn(
            f"[MemoryConsolidation] known-facts lookup failed: {scrub_secrets_text(str(exc))}"
        )
        return [], []
    present = {row["id"] for row in shown}
    return [text for fact_id, _, text in facts if fact_id in present], shown


async def _apply_worker_statement_timeout(session: AsyncSession, timeout_ms: int) -> None:
    """Raise this transaction's statement_timeout above the
    memory-pool listener's 5s default, for the rest of *session*'s transaction.

    Postgres applies a later ``SET LOCAL`` in the same transaction immediately,
    superseding the listener's ``after_begin`` value for every statement that
    follows — the same per-transaction-GUC mechanism as ``_apply_hnsw_scan_gucs``
    (session_memory.py), and required rather than optional here: under PgBouncer
    transaction pooling a session-level GUC would not reliably reach the statement
    that needs it. Every OTHER memory-pool transaction keeps the listener's 5s
    default untouched — only ``_digest_and_store``'s single write
    transaction calls this, as its first statement. Postgres-only (SQLite has no
    ``statement_timeout`` GUC and never runs the listener). *timeout_ms* is always
    an int from validated Settings/server-setting bounds, so the f-string
    interpolation is not an injection surface (Postgres ``SET`` also rejects bind
    parameters). Unlike ``_apply_hnsw_scan_gucs``'s best-effort SAVEPOINT, this
    never swallows a failure: silently keeping the buggy 5s default is exactly the
    bug this exists to fix, so a failure here must propagate.
    """
    if cast(AsyncEngine | AsyncConnection, session.bind).dialect.name != "postgresql":
        return
    await session.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))


class _Runnable(NamedTuple):
    """One admission-cleared item, carried positionally into the digest pass's concurrency loop.

    A NamedTuple rather than the bare 7-tuple it grew out of: every field is either a gate's
    verdict (*has_llm*, *est*, *synthesis_candidates*) or an input the digest pass must not
    re-derive, and at seven positions the tuple stopped being readable at either end.
    """

    job: dict[str, Any]
    turns: list[dict[str, Any]]
    project: str | None
    candidates: list[Summarizer]
    has_llm: bool
    est: float
    # None means "no reduce pass for this item" — synthesis off, the session is still live,
    # or the user resolved no candidate chain at all.
    synthesis_candidates: list[Summarizer] | None


class _ProgressRelay:
    """The progress sink of a digest call that starts before its job is applied.

    A report made before ``bind`` is dropped. The stall window of the item opens when its job is
    applied, so only the reports after that moment keep the item alive."""

    def __init__(self) -> None:
        self._sink: ProgressCallback | None = None

    def bind(self, sink: ProgressCallback) -> None:
        self._sink = sink

    async def __call__(self, phase: str) -> None:
        if self._sink is not None:
            await self._sink(phase)


@dataclass(frozen=True, slots=True)
class _DigestResult:
    digest: dict[str, Any]
    served: Summarizer


@dataclass(frozen=True, slots=True)
class _DigestPrefetch:
    task: asyncio.Task[_DigestResult]
    relay: _ProgressRelay
    meter: SpendMeter


def _start_digest_prefetch(
    item: _Runnable, limiter: RateLimiter, slots: asyncio.Semaphore
) -> _DigestPrefetch:
    """Start the failover digest call of *item* ahead of its job. It holds no database session
    and reads no known facts, so it is valid only while ``digest_input_is_session_local``.

    The task takes one of the batch-wide *slots* around the call only, so starting a prefetch
    never blocks the caller.

    The prefetch owns a spend meter from its start, and the job of *item* uses it as its own
    meter. So the call is charged like the call of a sequential job, also when it fails or when
    no job uses it."""
    promotable, _ = _split_promotable(item.turns)
    relay = _ProgressRelay()
    meter = SpendMeter()

    async def _digest_call(s: Summarizer) -> dict[str, Any]:
        await limiter.acquire()
        return await s.digest_session(promotable, known_facts=[], progress=relay)

    async def _run() -> _DigestResult:
        async with slots:
            with spend_meter_scope(meter):
                digest, served = await _run_with_failover_served(
                    item.candidates, "digest", _digest_call
                )
        return _DigestResult(digest, served)

    return _DigestPrefetch(asyncio.create_task(_run()), relay, meter)


async def _add_digest_spend(
    sm: async_sessionmaker[AsyncSession],
    meter: SpendMeter,
    *,
    user_id: str,
    bucket_day: str,
    cost_usd: float,
) -> None:
    """Add the spend of the attempts of *meter* to the daily spend. Never raises."""
    from ..repositories import digest_spend  # noqa: PLC0415

    meter.settled = True
    try:
        await digest_spend.finish_despite_cancel(
            digest_spend.add_daily_cost(
                sm, user_id=user_id, bucket_day=bucket_day, cost_usd=cost_usd
            )
        )
    except Exception as exc:  # noqa: BLE001 - a charge failure must not change the job outcome
        logger.warn(f"[MemoryConsolidation] spend accounting failed: {type(exc).__name__}")


async def _charge_failed_digest(
    sm: async_sessionmaker[AsyncSession], meter: SpendMeter, item: _Runnable, *, bucket_day: str
) -> None:
    """Charge the calls of a digest that stored nothing, one time. No call, or only calls that
    cost nothing, add nothing."""
    if not meter.settled and (cost := meter.charge(item.est, llm_served=False)) > 0:
        await _add_digest_spend(
            sm, meter, user_id=item.job["userId"], bucket_day=bucket_day, cost_usd=cost
        )


async def _drop_prefetch(
    sm: async_sessionmaker[AsyncSession],
    prefetch: _DigestPrefetch,
    item: _Runnable,
    *,
    bucket_day: str,
) -> None:
    """End the call ahead of *item*, then charge what no job charged."""
    prefetch.task.cancel()
    await asyncio.wait({prefetch.task})
    await _charge_failed_digest(sm, prefetch.meter, item, bucket_day=bucket_day)


def _mean_importance(prior: list[dict[str, Any]], digest_importance: float | None) -> float | None:
    """Mean importance of the rows a roll-up consumes, or None when none of them carried one.

    Not decoration: ``fetch_in_window``'s temporal sweep orders by importance with NULLs
    LAST, so a roll-up that inherited no importance would sort behind the very windows it
    replaced everywhere that ordering applies.
    """
    values = [float(p["importance"]) for p in prior if p.get("importance") is not None]
    if digest_importance is not None:
        values.append(digest_importance)
    return (sum(values) / len(values)) if values else None


async def _synthesize(
    sm: async_sessionmaker[AsyncSession],
    candidates: list[Summarizer],
    summaries: list[tuple[str, str]],
    *,
    user_id: str,
    bucket_day: str,
    limiter: RateLimiter | None = None,
) -> str:
    """ONE reduce pass over *summaries* -> the roll-up text, or "" when it could not run.

    Fail-open by construction, and that direction is load-bearing: raising here would roll
    back the window digest this same job just paid an LLM call to produce, so a synthesis
    outage would cost the session BOTH rows. Returning "" costs it only the roll-up and
    leaves exactly the arrangement without synthesis — the windows, standing.

    The call is charged as soon as it RETURNS, before the empty-reply check, because an
    empty reply is still a call that spent money. A call that raises is charged with the digest
    that it belongs to.
    """
    try:

        async def _synthesis_call(s: Summarizer) -> str:
            if limiter is not None:
                await limiter.acquire()
            return await s.summarize_session(_synthesis_turns(summaries))

        with spend_meter_scope() as meter:
            text, served = await _run_with_failover_served(candidates, "synthesis", _synthesis_call)
    except Exception as exc:  # noqa: BLE001 — never sink the digest this job already produced
        logger.warn(
            f"[MemoryConsolidation] synthesis pass failed, window digests left standing: "
            f"{type(exc).__name__}"
        )
        return ""
    if bucket_day:
        from ..repositories import digest_spend  # noqa: PLC0415

        try:
            await digest_spend.finish_despite_cancel(
                digest_spend.add_daily_cost(
                    sm,
                    user_id=user_id,
                    bucket_day=bucket_day,
                    cost_usd=meter.charge(
                        _estimate_synthesis_cost_usd(summaries),
                        llm_served=_is_llm_summarizer(served),
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001 — a charge failure must not fail the roll-up
            logger.warn(
                f"[MemoryConsolidation] synthesis spend accounting failed: {type(exc).__name__}"
            )
    return str(text or "").strip()


async def _store_rollup(
    sm: async_sessionmaker[AsyncSession],
    *,
    session: AsyncSession,
    user_id: str,
    session_id: str,
    project: str | None,
    text: str,
    event_ts: str,
    stamp: str,
    importance: float | None,
    superseded: list[int],
) -> None:
    """Insert the synthesis roll-up and RETIRE the window digests it consumed.

    Supersession is live here, not decorative — verified before it was built rather than
    assumed: recall hydrates every candidate id through
    ``memory.repositories.session_memory.fetch_memories``, whose WHERE carries
    ``SessionMemory.isLatest.is_(True)`` under an explicit comment ("superseded
    derived rows stay stored (lineage/as-of) but never surface in recall"), and the session-
    expansion and temporal-window legs (``fetch_session_turns``, ``fetch_in_window``) carry
    the same predicate. So retiring a window genuinely removes it from the injection budget
    instead of leaving it to double-count against its own roll-up.

    Retention is unaffected, and by design rather than by luck: the digest-gated
    expiry guard deliberately reads NEITHER ``isLatest`` NOR ``supersededBy`` (see the
    ``require_digest`` branch of ``delete_old``), precisely so that retiring a digest cannot
    re-expose the turns it already compressed.

    Runs inside the caller's shared transaction, so a failure rolls the whole
    attempt back and the job retries from true-zero — the roll-up can never end up stored
    with its windows un-retired, nor the windows retired behind a roll-up that is not there.
    """
    from ..repositories.session_memory import supersede_memory  # noqa: PLC0415

    text = scrub_secrets_text(text)
    rollup_id = await _insert_derived_row(
        sm,
        {
            "sessionContentId": None,
            "userId": user_id,
            "sessionId": session_id,
            "ts": event_ts,
            "role": "summary",
            "content": text,
            "embedding": (
                await embed_documents_off_loop(
                    get_embedder(), [text], log_prefix="consolidation:synthesis"
                )
            )[0],
            "importance": importance,
            "concepts": extract_concepts(text),
            "enrichedAt": stamp,
            "tier": "episodic",
            # The DIGEST rows this rolled up, not their turns: lineage points one hop back,
            # exactly as a semantic fact's sourceIds point at the digest that produced it.
            "sourceIds": superseded,
            "project": project,
            # Consumed at creation, like every digest this pipeline writes — the legacy
            # digest-mining stages must not re-mine a row whose knowledge was already
            # extracted at full fidelity from the windows behind it.
            "consolidatedAt": stamp,
        },
        session=session,
    )
    if rollup_id is None:
        raise RuntimeError("synthesis roll-up insert failed")
    for memory_id in superseded:
        await supersede_memory(
            session, memory_id=memory_id, user_id=user_id, new_id=rollup_id, tvalid_end=event_ts
        )


async def _digest_and_store(
    sm: async_sessionmaker[AsyncSession],
    *,
    job: dict[str, Any],
    turns: list[dict[str, Any]],
    project: str | None,
    candidates: list[Summarizer],
    promote_chunk_size: int = 500,
    statement_timeout_ms: int = 60000,
    progress: _ItemProgress | None = None,
    synthesis_candidates: list[Summarizer] | None = None,
    bucket_day: str = "",
    limiter: RateLimiter | None = None,
    prefetched: _DigestPrefetch | None = None,
) -> tuple[int, str] | None:
    """Digest one claimed session and store the results, then mark the job done.

    Preserves the per-session semantics exactly: ONE structured digest ->
    one episodic ``role='summary'`` row (consumed at creation) -> best-effort
    facts/procedures/graph ingestion -> promote the source turns working->episodic.
    RAISES on any digest/insert failure so the caller records a retryable job failure
    (backoff); a successful run ends by completing the job. The final promotion UPDATE
    is chunked in *promote_chunk_size*-sized slices regardless of session size.

    Atomicity: from the digest row onward — the digest insert, its derived
    facts/procedures/graph, the turn promotion, and the job completion — all share ONE
    session and commit exactly ONCE, at the very end. A failure anywhere in that span
    rolls back the entire attempt, so a retry always starts from true-zero: no orphaned
    digest row left behind by a later step (e.g. ``promote_and_stamp``) that failed after
    the digest had already committed on its own. The session opens only once the digest
    LLM call (map-reduce chunked, and the call that dominates wall-clock time for a large
    session) has already returned plain Python data — never earlier, so a pooled
    connection is never held idle across it. The one accepted exception is the
    bounded per-batch adjudicator call inside ``ingest_facts``/``_ingest_procedures``
    (≤100 facts / ≤40 procedures regardless of session size, per the merge caps).

    Atomicity vs. best-effort extraction is a real tradeoff, and it is accepted here: on
    the standalone (``session=None``) path, ``ingest_facts``/``_ingest_procedures``/
    ``_ingest_graph`` log-and-swallow their own failures, so a facts/procedures/graph
    error there leaves the digest and turn promotion intact. This function never takes
    that path — it always calls them with the shared *session* above — and on THAT path
    they instead RE-RAISE, so a facts/procedures/graph failure now aborts the whole
    digest attempt (rolling back the digest row and the promotion too) where before it
    would not have. That is the price of the atomicity described above: keeping one
    attempt all-or-nothing was the priority. A SAVEPOINT-based refinement
    (``session.begin_nested()`` around each of the three extraction calls, so they stay
    independently best-effort while the digest insert and promotion remain atomic) was
    considered and deliberately deferred to keep the blast radius bounded; it
    remains a valid future improvement, not a requirement.

    The transaction's very first statement (before ``if digest_text:`` below)
    raises this attempt's ``statement_timeout`` from the memory-pool listener's
    5s default to *statement_timeout_ms* via ``_apply_worker_statement_timeout``, so a
    legitimately slow digest/promote/ingest span is not Postgres-cancelled mid-transaction
    and misclassified as a bare connection loss (see ``is_statement_timeout``).

    *progress* (when the caller supplies one — the worker always does) is reported
    at each of the six step boundaries below, plus once per map-phase chunk inside the
    summarizer, which is what keeps the item's stall deadline rearmed and its claim
    heartbeat fresh for as long as it is advancing. Deliberately NOT plumbed further down
    into ``session_memory``'s internal chunk loops: every statement there is already bounded
    by ``consolidationStatementTimeoutMs``, so a step cannot hang silently, and the stall
    window sits well above that cap.

    *limiter* paces digest CALL-STARTS (``consolidationMaxRequestsPerMinute``),
    acquired inside the failover driver's callable so a retry onto the next candidate
    summarizer is paced exactly like a first attempt. It covers BOTH LLM calls this function
    makes — the map-phase digest and the optional ``_synthesize`` reduce pass — since
    a digest is two calls, not one, and pacing only the first would leave the newer
    one unbounded. ``None`` — the default, and what a direct call from a unit test gets —
    means unthrottled.

    Turns failing the ``_origin_promotable`` precondition are split off BEFORE the digest:
    they never reach the summarizer (so no spend, and no path to a durable derived row) and
    stay in the working tier. They are still ``consolidatedAt``-stamped — the queue selects
    on that column, so leaving them unstamped would re-enqueue their session every tick
    forever — via ``stamp_consolidated``, which records "consolidation is finished with this
    row" without touching its tier.

    A chunked digest can leave turns uncovered (``digest_coverage``). They are neither
    promoted nor stamped, so the next run reads them. The digest row, the synthesis input and
    the judge cutoff come from the covered turns only. The erase check keeps every turn.

    *synthesis_candidates* (non-None only on the IDLE reconciliation pass of a
    session that already carries window digests, and only with ``memorySynthesisEnabled``
    on) adds ONE reduce call over those digests plus this pass's own — see
    ``_synthesize_and_supersede``. It is best-effort in the strict sense: it runs after the
    digest call and before the transaction opens, and any failure leaves the windows
    standing, which is exactly the result without synthesis rather than a lost digest.

    *prefetched* (the ordered lookahead of ``_process_user_group``) is a digest call that
    already started for this job. The function awaits it in place of the known-facts read and the
    failover call, so a failure of that call surfaces here and takes the failure path of a
    sequential call. A cancel of this function cancels the awaited call too. Everything after the
    call is unchanged.
    """
    user_id, session_id, job_id = job["userId"], job["sessionId"], job["id"]
    from ..repositories import consolidation_jobs  # noqa: PLC0415
    from ..repositories.digest_spend import charging_session  # noqa: PLC0415
    from ..repositories.session_memory import (  # noqa: PLC0415
        get_standing_session_digests,
        promote_and_stamp,
        stamp_consolidated,
    )

    async def _step(phase: str) -> None:
        """Report one completed unit of work, when the caller wired a progress channel."""
        if progress is not None:
            await progress.report(phase)

    promotable, withheld = _split_promotable(turns)

    if contamination_shadow_enabled():
        for turn in promotable:
            try:
                _observe_contamination(turn)
            except Exception:  # noqa: BLE001 — measurement cannot abort or retry promotion
                _record_contamination_error()

    digest: dict[str, Any] = {}
    shown: list[Mapping[Any, Any]] = []
    if promotable:
        if prefetched is None:
            known_facts, shown = await _known_facts_for_digest(
                sm, user_id=user_id, turns=promotable, project=project, session_id=session_id
            )

            async def _digest_call(s: Summarizer) -> dict[str, Any]:
                if limiter is not None:
                    await limiter.acquire()
                return await s.digest_session(promotable, known_facts=known_facts, progress=_step)

            digest, served = await _run_with_failover_served(candidates, "digest", _digest_call)
        else:
            prefetched.relay.bind(_step)
            ready = await prefetched.task
            digest, served = ready.digest, ready.served
        if (meter := current_spend_meter()) is not None:
            meter.served_llm = _is_llm_summarizer(served)
    promotable = covered_turns(promotable, digest)
    stamp = now_iso()
    turn_ids = [t["id"] for t in promotable]
    digest_text = str(digest.get("summary") or "").strip()
    if digest.get("title"):
        digest_text = f"{digest['title']}: {digest_text}" if digest_text else digest["title"]
    digest_text = scrub_secrets_text(digest_text)
    importances = [t["importance"] for t in promotable if t.get("importance") is not None]
    digest_importance = (sum(importances) / len(importances)) if importances else None

    # The synthesis reduce step, resolved BEFORE the transaction opens for the same reason the
    # digest call above is (never hold a pooled connection idle across an LLM call).
    prior = (
        await get_standing_session_digests(sm, user_id=user_id, session_id=session_id)
        if synthesis_candidates
        else []
    )
    summaries = [(str(p["ts"]), text) for p in prior if (text := str(p["content"] or "").strip())]
    if digest_text:
        summaries.append((str(promotable[-1]["ts"]), digest_text))
    # A retry digests turns that are older than the earlier digests of the session.
    summaries.sort(key=lambda summary: summary[0])
    rollup_text = ""
    if synthesis_candidates and len(summaries) >= 2:
        rollup_text = await _synthesize(
            sm,
            synthesis_candidates,
            summaries,
            user_id=user_id,
            bucket_day=bucket_day,
            limiter=limiter,
        )

    await discard_if_memory_off(sm, user_id)
    digest_id: int | None = None
    async with charging_session(sm) as session:
        await _apply_worker_statement_timeout(session, statement_timeout_ms)
        if digest_text:
            # Event time of everything distilled from this episode: the episode ends at
            # its last turn. NOT `stamp` — `ts` is a when-it-happened coordinate, not a
            # when-we-processed-it one (recall's temporal window and injection read it so).
            event_ts = promotable[-1]["ts"]
            digest_id = await _insert_derived_row(
                sm,
                {
                    "sessionContentId": None,
                    "userId": user_id,
                    "sessionId": session_id,
                    "ts": event_ts,
                    "role": "summary",
                    "content": digest_text,
                    "embedding": (
                        await embed_documents_off_loop(
                            get_embedder(), [digest_text], log_prefix="consolidation:digest"
                        )
                    )[0],
                    "importance": digest_importance,
                    "concepts": extract_concepts(digest_text),
                    "enrichedAt": stamp,
                    "tier": "episodic",
                    "sourceIds": turn_ids,
                    "project": project,
                    # Consumed at creation: this pipeline already extracted the
                    # facts/procedures below, so the legacy digest-mining stages must
                    # not re-mine it.
                    "consolidatedAt": stamp,
                },
                session=session,
            )
            if digest_id is None:
                # A transient DB failure — raise so the job retries with backoff (turns
                # stay working+unstamped until a later attempt succeeds).
                raise RuntimeError("digest insert failed")
            await _step("digest_row")
            # Derived knowledge from the same extraction — each best-effort, and each first
            # filtered by the structural quality gate. Decisions ride the same
            # gate: they become durable semantic rows too, so a truncated or list-shaped one
            # is exactly as permanent as a malformed fact.
            gate_on = fact_quality_gate_enabled()
            facts = [
                fact
                for fact in (
                    [
                        {"text": d, "type": "decision", "confidence": _DECISION_CONFIDENCE}
                        for d in digest.get("key_decisions") or []
                    ]
                    + list(digest.get("facts") or [])
                )
                if _keep_claim(str(fact.get("text") or ""), gate_on=gate_on)
            ]
            procedures = [
                str(p)
                for p in digest.get("procedures") or []
                if _keep_claim(str(p or ""), gate_on=gate_on)
            ]
            await ingest_facts(
                sm,
                user_id=user_id,
                facts=facts,
                source_ids=[digest_id],
                event_ts=event_ts,
                project=project,
                session=session,
                source_session_id=session_id,
            )
            await _step("facts")
            await _ingest_procedures(
                sm,
                user_id=user_id,
                procedures=procedures,
                source_ids=[digest_id],
                event_ts=event_ts,
                project=project,
                session=session,
                source_session_id=session_id,
            )
            await _step("procedures")
        if rollup_text:
            await _store_rollup(
                sm,
                session=session,
                user_id=user_id,
                session_id=session_id,
                project=project,
                text=rollup_text,
                # max, not summaries[-1]: the pass that triggers synthesis is normally the
                # newest slice, but a session can be re-enqueued out of order and a roll-up
                # dated BEFORE a window it consumed would sit wrong in every ts-ordered read.
                event_ts=max(ts for ts, _text in summaries),
                stamp=stamp,
                importance=_mean_importance(prior, digest_importance),
                superseded=[int(p["id"]) for p in prior]
                + ([digest_id] if digest_id is not None else []),
            )
            await _step("synthesis")
        # An erase can commit during the calls above. No slow call follows this check, and an
        # erase then waits for the commit.
        sources = [*turns, *(prior if rollup_text else ())]
        await require_sources(
            session, user_id, [{**r, "sessionId": session_id} for r in sources], shown=shown
        )
        await require_targets(session, user_id)
        # Promote the source turns even for an empty digest (nothing worth summarizing is
        # still a closed episode).
        await promote_and_stamp(
            session,
            memory_ids=turn_ids,
            tier="episodic",
            stamp_iso=stamp,
            chunk_size=promote_chunk_size,
        )
        await _step("promote")
        # Stamp-only, no tier change: a withheld turn is never promoted, but the queue
        # selects unstamped working turns, so an unstamped one would re-enqueue this
        # session every tick forever.
        await stamp_consolidated(
            session,
            memory_ids=[t["id"] for t in withheld],
            stamp_iso=stamp,
            chunk_size=promote_chunk_size,
        )
        await _step("stamp")
        await consolidation_jobs.complete(sm, job_id, project=project, session=session)
        if digest_id is not None:
            # The graph writes stay last (lock order: repositories/graph.py). The heartbeat
            # goes first, because it writes on another connection.
            await _step("graph")
            await _ingest_graph(
                sm, user_id=user_id, memory_id=digest_id, ts_iso=stamp, session=session,
                entities=digest.get("entities") or [], relations=digest.get("relations") or [],
            )
        await session.commit()
    return (digest_id, promotable[-1]["ts"]) if digest_id is not None else None


async def _reap_and_enqueue_sessions(
    sm: async_sessionmaker[AsyncSession],
    *,
    cfg: dict[str, Any],
    now: str,
    cutoff_iso: str,
    chunk_turns: int,
    window_chars: int,
) -> list[dict[str, Any]]:
    """Reclaim orphaned claims, prune settled progress rows, enqueue eligible sessions, and claim a batch."""
    from ..repositories import consolidation_jobs  # noqa: PLC0415
    from ..repositories.session_memory import (  # noqa: PLC0415
        get_idle_working_sessions,
        get_material_working_sessions,
    )

    try:
        lease_cutoff_iso = (
            datetime.now(UTC) - timedelta(seconds=effective_claim_lease_sec(cfg))
        ).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        heartbeat_cutoff_iso = (
            datetime.now(UTC) - timedelta(seconds=effective_heartbeat_cutoff_sec(cfg))
        ).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        reclaimed = await consolidation_jobs.reclaim_stale_claimed(
            sm,
            now,
            claim_cutoff_iso=lease_cutoff_iso,
            heartbeat_cutoff_iso=heartbeat_cutoff_iso,
        )
        if reclaimed:
            logger.info(f"[MemoryConsolidation] reclaimed {reclaimed} orphaned claimed job(s)")
        if pruned := await consolidation_jobs.prune_progress_for_settled_jobs(sm):
            logger.debug(f"[MemoryConsolidation] pruned {pruned} settled progress row(s)")
    except Exception as exc:  # noqa: BLE001
        logger.warn(
            f"[MemoryConsolidation] stale-claim reclaim failed: {scrub_secrets_text(str(exc))}",
            exc_info=True,
        )

    try:
        idle = await get_idle_working_sessions(
            sm, idle_cutoff_iso=cutoff_iso, limit=_ENQUEUE_SCAN_LIMIT
        )
        material = (
            await get_material_working_sessions(
                sm, min_turns=chunk_turns, min_chars=window_chars, limit=_ENQUEUE_SCAN_LIMIT
            )
            if window_chars
            else []
        )
        await consolidation_jobs.enqueue_idle_sessions(
            sm, sessions=list(dict.fromkeys(idle + material)), now=now
        )
    except Exception as exc:  # noqa: BLE001
        logger.warn(
            f"[MemoryConsolidation] enqueue failed: {scrub_secrets_text(str(exc))}",
            exc_info=True,
        )

    try:
        return await consolidation_jobs.claim_batch(
            sm,
            limit=int(cfg["consolidationBatchSize"]),
            now=now,
            claimed_by=_INSTANCE_TAG,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warn(
            f"[MemoryConsolidation] claim failed: {scrub_secrets_text(str(exc))}",
            exc_info=True,
        )
        return []


async def _release_memory_gate_job(
    sm: async_sessionmaker[AsyncSession],
    job: dict[str, Any],
    error: Exception | None,
    *,
    gate_defer_sec: float,
    gate_defer_max_sec: float,
    fault_alert_threshold: int,
    fault_alerts: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Release a job blocked by the hard-off memory gate or a gate-read failure."""
    from ..repositories import consolidation_jobs  # noqa: PLC0415

    if error is not None:
        error_type = type(error).__name__
        streak = _defer_streak(job, "turn_load_error")
        await consolidation_jobs.release(
            sm,
            job["id"],
            reason="turn_load_error",
            defer_sec=_fault_defer_sec(streak, gate_defer_sec, gate_defer_max_sec),
            error_type=error_type,
        )
        if fault_alerts is not None and streak + 1 >= fault_alert_threshold:
            bucket = fault_alerts.setdefault(
                "turn_load_error", {"jobs": 0, "deferrals": 0, "lastError": None}
            )
            bucket["jobs"] += 1
            bucket["deferrals"] = max(bucket["deferrals"], streak + 1)
            bucket["lastError"] = error_type or bucket["lastError"]
        return
    streak = _defer_streak(job, "user_memory_off")
    await consolidation_jobs.release(
        sm,
        job["id"],
        reason="user_memory_off",
        defer_sec=_fault_defer_sec(streak, gate_defer_sec, gate_defer_max_sec),
    )


async def _admit_claimed_jobs(
    sm: async_sessionmaker[AsyncSession],
    claimed: list[dict[str, Any]],
    *,
    cfg: dict[str, Any],
    bucket_day: str,
    cutoff_iso: str,
    synthesis_on: bool,
) -> tuple[list[_Runnable], dict[str, dict[str, Any]]]:
    """Admission pass (serial): gate, budget, and summarizer admission for each claimed job."""
    from ..repositories import consolidation_jobs, digest_spend  # noqa: PLC0415
    from ..repositories.session_memory import get_working_turns  # noqa: PLC0415

    spend_cap = float(cfg["dailyDigestSpendCapUsd"])
    gate_defer_sec = float(cfg["consolidationGateDeferSec"])
    gate_defer_max_sec = float(cfg["consolidationGateDeferMaxSec"])
    fault_alert_threshold = int(cfg["consolidationFaultDeferAlertThreshold"])
    gate_cache: DeepGateCache = {}
    daily_cost: dict[str, float] = {}
    budget_error_type: dict[str, str] = {}
    reserved: dict[str, float] = {}
    fault_alerts: dict[str, dict[str, Any]] = {}

    def _note_fault_alert(reason: str, post_deferrals: int, error_type: str | None) -> None:
        if post_deferrals < fault_alert_threshold:
            return
        bucket = fault_alerts.setdefault(reason, {"jobs": 0, "deferrals": 0, "lastError": None})
        bucket["jobs"] += 1
        bucket["deferrals"] = max(bucket["deferrals"], post_deferrals)
        bucket["lastError"] = error_type or bucket["lastError"]

    memory_off, memory_off_error = await memory_off_verdict(sm, {j["userId"] for j in claimed})
    runnable: list[_Runnable] = []
    for job in claimed:
        job_id, user_id, session_id = job["id"], job["userId"], job["sessionId"]
        if memory_off_error is not None or user_id in memory_off:
            await _release_memory_gate_job(
                sm,
                job,
                memory_off_error,
                gate_defer_sec=gate_defer_sec,
                gate_defer_max_sec=gate_defer_max_sec,
                fault_alert_threshold=fault_alert_threshold,
                fault_alerts=fault_alerts,
            )
            continue
        try:
            turns = await get_working_turns(sm, user_id=user_id, session_id=session_id)
        except Exception as exc:  # noqa: BLE001 — transient read error: leave for retry, no attempt
            logger.warn(
                f"[MemoryConsolidation] turn load failed: {scrub_secrets_text(str(exc))}",
                exc_info=True,
            )
            await _release_memory_gate_job(
                sm,
                job,
                exc,
                gate_defer_sec=gate_defer_sec,
                gate_defer_max_sec=gate_defer_max_sec,
                fault_alert_threshold=fault_alert_threshold,
                fault_alerts=fault_alerts,
            )
            continue
        if not turns:
            await consolidation_jobs.complete(sm, job_id)
            continue
        project = turns[0].get("project")
        if not await deep_memory_enabled_for(sm, user_id, project, gate_cache):
            if deep_forbidden(gate_cache, user_id):
                await _release_memory_gate_job(
                    sm,
                    job,
                    None,
                    gate_defer_sec=gate_defer_sec,
                    gate_defer_max_sec=gate_defer_max_sec,
                    fault_alert_threshold=fault_alert_threshold,
                )
                continue
            await consolidation_jobs.release(
                sm, job_id, reason="gate_off", defer_sec=gate_defer_sec
            )
            continue
        if user_id not in daily_cost:
            try:
                daily_cost[user_id] = await digest_spend.get_daily_cost(
                    sm, user_id=user_id, bucket_day=bucket_day
                )
            except Exception as exc:  # noqa: BLE001 — err toward NOT spending: treat as over cap
                logger.warn(
                    f"[MemoryConsolidation] budget lookup failed: {scrub_secrets_text(str(exc))}",
                    exc_info=True,
                )
                daily_cost[user_id] = float("inf")
                budget_error_type[user_id] = type(exc).__name__
        if daily_cost[user_id] + reserved.get(user_id, 0.0) >= spend_cap:
            if math.isinf(daily_cost[user_id]):
                budget_err_type = budget_error_type.get(user_id)
                streak = _defer_streak(job, "budget_error")
                await consolidation_jobs.release(
                    sm,
                    job_id,
                    reason="budget_error",
                    defer_sec=_fault_defer_sec(streak, gate_defer_sec, gate_defer_max_sec),
                    error_type=budget_err_type,
                )
                _note_fault_alert("budget_error", streak + 1, budget_err_type)
            else:
                await consolidation_jobs.release(
                    sm, job_id, reason="budget_cap", defer_sec=_seconds_until_next_utc_day()
                )
            continue
        candidates = await resolve_summarizer_for_user(sm, user_id, "digest")
        if not candidates and await _paused_at_fallback_cap(sm, user_id):
            await consolidation_jobs.release(
                sm, job_id, reason="budget_cap", defer_sec=_seconds_until_next_utc_day()
            )
            continue
        if not candidates:
            streak = _defer_streak(job, "no_summarizer")
            await consolidation_jobs.release(
                sm,
                job_id,
                reason="no_summarizer",
                defer_sec=_fault_defer_sec(streak, gate_defer_sec, gate_defer_max_sec),
            )
            _note_fault_alert("no_summarizer", streak + 1, None)
            continue
        has_llm = any(_is_llm_summarizer(c) for c in candidates)
        est = (
            _estimate_digest_cost_usd(turns, chunks=len(pack_digest_chunks(turns)))
            if has_llm
            else 0.0
        )
        if has_llm:
            reserved[user_id] = reserved.get(user_id, 0.0) + est
        synthesis: list[Summarizer] | None = None
        if synthesis_on and turns[-1]["ts"] < cutoff_iso:
            synthesis = await resolve_summarizer_for_user(sm, user_id, "synthesis") or None
        runnable.append(_Runnable(job, turns, project, candidates, has_llm, est, synthesis))

    return runnable, fault_alerts


async def _emit_consolidation_fault_alerts(
    sm: async_sessionmaker[AsyncSession],
    fault_alerts: dict[str, dict[str, Any]],
    *,
    bucket_day: str,
) -> None:
    """Emit one best-effort admin notification per recurring admission-pass fault reason."""
    for reason, info in fault_alerts.items():
        try:
            await emit_memory_event(
                sm,
                kind="consolidation_gate_fault",
                severity="warning",
                audience="admins",
                title="Memory consolidation stuck on a recurring fault",
                message=(
                    f"{info['jobs']} session(s) have deferred on '{reason}' "
                    f"{info['deferrals']}+ times in a row "
                    f"(last error: {info['lastError'] or 'unknown'})."
                ),
                link="#/settings/global/memory?section=consolidation-queue",
                metadata={
                    "reason": reason,
                    "kind": "fault",
                    "jobs": info["jobs"],
                    "deferrals": info["deferrals"],
                    "lastError": info["lastError"],
                },
                dedupe_key=f"consolidation_gate_fault:{reason}:{bucket_day}",
            )
        except Exception as notify_exc:  # noqa: BLE001 — best-effort, never break the tick
            logger.warn(
                "[MemoryConsolidation] gate-fault alert failed for "
                f"reason={reason}: {type(notify_exc).__name__}"
            )


async def _counted_consolidation_fail(
    sm: async_sessionmaker[AsyncSession],
    job: dict[str, Any],
    project: str | None,
    error_type: str,
    *,
    cfg: dict[str, Any],
) -> None:
    """Record an attempt-counting job failure and emit dead-letter notification if dead."""
    from ..repositories import consolidation_jobs  # noqa: PLC0415

    dead = await consolidation_jobs.fail(
        sm,
        job["id"],
        error_type,
        backoff_base=float(cfg["consolidationBackoffBaseSec"]),
        backoff_max=float(cfg["consolidationBackoffMaxSec"]),
        dead_threshold=int(cfg["consolidationDeadLetterThreshold"]),
        project=project,
    )
    logger.warn(
        f"[MemoryConsolidation] session digest failed "
        f"(session_id={job['sessionId']}): {error_type}"
    )
    if not dead:
        return
    try:
        await emit_memory_event(
            sm,
            kind="consolidation_dead_letter",
            severity="error",
            audience="user",
            subject_user_id=job["userId"],
            title="Memory consolidation dead-lettered",
            message=(
                f"Session {job['sessionId']} (project {project or 'none'}) "
                f"failed after {job['attempts'] + 1} attempts and was moved "
                "to the dead-letter queue."
            ),
            link="#/settings/global/memory?section=dead-letter",
            metadata={
                "project": project,
                "sessionId": job["sessionId"],
                "lastError": error_type,
            },
            dedupe_key=f"consolidation_dead_letter:{job['sessionId']}",
        )
    except Exception as notify_exc:  # noqa: BLE001 — best-effort, never break the worker
        logger.warn(
            f"[MemoryConsolidation] dead-letter notification failed: "
            f"{type(notify_exc).__name__}"
        )


async def _process_claimed_job(
    sm: async_sessionmaker[AsyncSession],
    item: _Runnable,
    *,
    cfg: dict[str, Any],
    bucket_day: str,
    semaphore: asyncio.Semaphore,
    limiter: RateLimiter,
    prefetched: _DigestPrefetch | None = None,
) -> bool:
    """Digest and store one admitted job in the digest pass; return True if consolidated."""
    from ..repositories import consolidation_jobs  # noqa: PLC0415

    job, turns, project, candidates, has_llm, est, synthesis_candidates = item
    gate_defer_sec = float(cfg["consolidationGateDeferSec"])
    gate_defer_max_sec = float(cfg["consolidationGateDeferMaxSec"])
    fault_alert_threshold = int(cfg["consolidationFaultDeferAlertThreshold"])
    meter = SpendMeter() if prefetched is None else prefetched.meter

    async def _charge_failed() -> None:
        """Charge the paid calls of this item before its job goes back to the queue. A cancel
        during the charge stops the caller, so the job goes back here."""
        try:
            if prefetched is None:
                await _charge_failed_digest(sm, meter, item, bucket_day=bucket_day)
            else:
                await _drop_prefetch(sm, prefetched, item, bucket_day=bucket_day)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await consolidation_jobs.release(sm, job["id"], reason="cancelled")
            raise

    async with semaphore:
        off_now, off_error = await memory_off_verdict(sm, {job["userId"]})
        if off_now or off_error is not None:
            await _charge_failed()
            await _release_memory_gate_job(
                sm,
                job,
                off_error,
                gate_defer_sec=gate_defer_sec,
                gate_defer_max_sec=gate_defer_max_sec,
                fault_alert_threshold=fault_alert_threshold,
            )
            return False
        stall_sec = float(cfg["consolidationStallTimeoutSec"])
        ceiling_cm = asyncio.timeout(float(cfg["consolidationItemDeadlineMaxSec"]))
        stall_cm = asyncio.timeout(stall_sec)
        progress = _ItemProgress(sm, job_id=job["id"], stall_sec=stall_sec, deadline=stall_cm)
        discarded: MemoryGateDiscard | SourceErasedError | None = None
        try:
            try:
                async with ceiling_cm, stall_cm:
                    await progress.start("start")
                    with spend_meter_scope(meter):
                        measurement = await _digest_and_store(
                            sm,
                            job=job,
                            turns=turns,
                            project=project,
                            candidates=candidates,
                            promote_chunk_size=_promote_chunk_size(cfg),
                            statement_timeout_ms=int(cfg["consolidationStatementTimeoutMs"]),
                            progress=progress,
                            synthesis_candidates=synthesis_candidates,
                            bucket_day=bucket_day,
                            limiter=limiter,
                            prefetched=prefetched,
                        )
            except (MemoryGateDiscard, SourceErasedError) as exc:
                discarded = exc
            except TimeoutError as exc:
                if stall_cm.expired():
                    raise _ItemStalled from exc
                if ceiling_cm.expired():
                    raise _ItemCeilingExceeded from exc
                raise
        except asyncio.CancelledError:
            await _charge_failed()
            with contextlib.suppress(Exception):
                await consolidation_jobs.release(sm, job["id"], reason="cancelled")
            raise
        except _ItemStalled:
            await _charge_failed()
            if (streak := _defer_streak(job, "stalled")) < _STALL_MAX_FREE_DEFERS:
                await consolidation_jobs.release(
                    sm,
                    job["id"],
                    reason="stalled",
                    defer_sec=_fault_defer_sec(streak, gate_defer_sec, gate_defer_max_sec),
                    error_type="stalled",
                )
                logger.warn(
                    f"[MemoryConsolidation] session digest stalled "
                    f"(session_id={job['sessionId']}, "
                    f"streak={streak + 1}/{_STALL_MAX_FREE_DEFERS}): no progress in "
                    f"{stall_sec:g}s"
                )
                return False
            await _counted_consolidation_fail(sm, job, project, "stalled", cfg=cfg)
            return False
        except _ItemCeilingExceeded:
            await _charge_failed()
            await _counted_consolidation_fail(sm, job, project, "item_ceiling_exceeded", cfg=cfg)
            return False
        except Exception as exc:  # noqa: BLE001 — a per-item failure
            await _charge_failed()
            dead_threshold = int(cfg["consolidationDeadLetterThreshold"])
            if (
                isinstance(exc, SummarizerUnavailableError)
                and (streak := _defer_streak(job, "summarizer_unavailable")) < dead_threshold
            ):
                await consolidation_jobs.release(
                    sm,
                    job["id"],
                    reason="summarizer_unavailable",
                    defer_sec=_unavailable_defer_sec(
                        exc, streak, gate_defer_sec, gate_defer_max_sec
                    ),
                    error_type=type(exc).__name__,
                )
                logger.warn(
                    f"[MemoryConsolidation] session digest summarizer-unavailable "
                    f"(session_id={job['sessionId']}, streak={streak + 1}/{dead_threshold}): "
                    f"{type(exc).__name__}"
                )
                return False
            if (
                _is_connection_lost(exc)
                and (streak := _defer_streak(job, "connection_lost")) < dead_threshold
            ):
                await consolidation_jobs.release(
                    sm,
                    job["id"],
                    reason="connection_lost",
                    defer_sec=_fault_defer_sec(streak, gate_defer_sec, gate_defer_max_sec),
                    error_type=type(exc).__name__,
                )
                logger.warn(
                    f"[MemoryConsolidation] session digest connection-lost "
                    f"(session_id={job['sessionId']}, streak={streak + 1}/{dead_threshold}): "
                    f"{type(exc).__name__}"
                )
                return False
            if (
                is_statement_timeout(exc)
                and (streak := _defer_streak(job, "statement_timeout"))
                < _STATEMENT_TIMEOUT_MAX_FREE_DEFERS
            ):
                await consolidation_jobs.release(
                    sm,
                    job["id"],
                    reason="statement_timeout",
                    defer_sec=_fault_defer_sec(streak, gate_defer_sec, gate_defer_max_sec),
                    error_type=type(exc).__name__,
                )
                logger.warn(
                    f"[MemoryConsolidation] session digest statement-timeout "
                    f"(session_id={job['sessionId']}, "
                    f"streak={streak + 1}/{_STATEMENT_TIMEOUT_MAX_FREE_DEFERS}): "
                    f"{type(exc).__name__}"
                )
                return False
            await _counted_consolidation_fail(
                sm,
                job,
                project,
                "statement_timeout" if is_statement_timeout(exc) else type(exc).__name__,
                cfg=cfg,
            )
            return False

        # A digest without an LLM candidate can still hold the attempts of a failed synthesis.
        if has_llm or meter.attempts:
            llm_served = has_llm if meter.served_llm is None else meter.served_llm
            await _add_digest_spend(
                sm,
                meter,
                user_id=job["userId"],
                bucket_day=bucket_day,
                cost_usd=meter.charge(est, llm_served=llm_served),
            )
        if isinstance(discarded, SourceErasedError):
            logger.info(
                f"[MemoryConsolidation] digest discarded, a source was erased "
                f"(session_id={job['sessionId']})"
            )
            await consolidation_jobs.release(sm, job["id"], reason="cancelled")
            return False
        if discarded is not None:
            await _release_memory_gate_job(
                sm,
                job,
                discarded.error,
                gate_defer_sec=gate_defer_sec,
                gate_defer_max_sec=gate_defer_max_sec,
                fault_alert_threshold=fault_alert_threshold,
            )
            return False
        if measurement is not None and judge_after_digest is not None:
            digest_id, cutoff_iso = measurement
            try:
                async with asyncio.timeout(USEFULNESS_TIMEOUT_S):
                    await judge_after_digest(
                        sm,
                        user_id=job["userId"],
                        session_id=job["sessionId"],
                        digest_id=digest_id,
                        cutoff_iso=cutoff_iso,
                        limiter=limiter,
                    )
            except Exception:  # noqa: BLE001 — a measurement cannot replay its producer
                logger.warn("[MemoryConsolidation] usefulness measurement unavailable")
        return True


def _lookahead_for(cfg: dict[str, Any]) -> int:
    """consolidationLookahead as a width from 1 to 8, the bound of the setting."""
    return max(1, min(_MAX_LOOKAHEAD, int(cfg["consolidationLookahead"])))


def _user_groups(runnable: list[_Runnable]) -> list[list[_Runnable]]:
    """*runnable* split by user. A group keeps the claim order of its jobs, and the groups keep
    the claim order of their first jobs."""
    groups: dict[str, list[_Runnable]] = {}
    for item in runnable:
        groups.setdefault(item.job["userId"], []).append(item)
    return list(groups.values())


async def _process_user_group(
    sm: async_sessionmaker[AsyncSession],
    group: list[_Runnable],
    *,
    cfg: dict[str, Any],
    bucket_day: str,
    semaphore: asyncio.Semaphore,
    limiter: RateLimiter,
    lookahead: int,
    prefetch_slots: asyncio.Semaphore,
) -> list[bool]:
    """Apply the jobs of one user strictly in claim order, with their digest calls overlapped.

    The call of the job that is applied and the calls of the next ``lookahead - 1`` jobs may run
    together. The job in front runs its own call inline, under the semaphore, unless an earlier
    window already started it. The calls ahead hold no semaphore slot and no database session.
    They share the batch-wide *prefetch_slots*. Each store step runs only after the store step
    of the previous job, so the stored result equals the sequential run.

    Before each prefetch the group reads the memory gate of its user again, because a prefetch
    sends the transcript to the provider ahead of the check of its own job. The latch closes, and
    no prefetch starts for the rest of the group, when that read says off or fails, when a
    prefetch raises, or when a job returns False. Calls already in flight finish, and every later
    job runs its own call inline like a sequential job.
    """
    prefetches: dict[int, _DigestPrefetch] = {}
    closed = False

    def _note_outcome(task: asyncio.Task[_DigestResult]) -> None:
        nonlocal closed
        if not task.cancelled() and task.exception() is not None:
            closed = True

    async def _launch(index: int) -> None:
        nonlocal closed
        item = group[index]
        if closed or index in prefetches or not _split_promotable(item.turns)[0]:
            return
        off, error = await memory_off_verdict(sm, {item.job["userId"]})
        if closed or off or error is not None:
            closed = True
            return
        prefetch = _start_digest_prefetch(item, limiter, prefetch_slots)
        prefetch.task.add_done_callback(_note_outcome)
        prefetches[index] = prefetch

    outcomes: list[bool] = []
    try:
        for index, item in enumerate(group):
            for ahead in range(index + 1, min(index + lookahead, len(group))):
                await _launch(ahead)
            try:
                consolidated = await _process_claimed_job(
                    sm,
                    item,
                    cfg=cfg,
                    bucket_day=bucket_day,
                    semaphore=semaphore,
                    limiter=limiter,
                    prefetched=prefetches.get(index),
                )
                outcomes.append(consolidated)
                closed = closed or not consolidated
            finally:
                # A job that was cancelled before its digest started charged nothing.
                if (used := prefetches.pop(index, None)) is not None:
                    await _drop_prefetch(sm, used, item, bucket_day=bucket_day)
    finally:
        for prefetch in prefetches.values():
            prefetch.task.cancel()
        await asyncio.gather(*(p.task for p in prefetches.values()), return_exceptions=True)
        for index, prefetch in prefetches.items():
            await _charge_failed_digest(sm, prefetch.meter, group[index], bucket_day=bucket_day)
    return outcomes


async def _execute_consolidation_batch(
    sm: async_sessionmaker[AsyncSession],
    runnable: list[_Runnable],
    *,
    cfg: dict[str, Any],
    bucket_day: str,
) -> int:
    """Digest pass (bounded-concurrent): digest and store all admitted jobs.

    With ``consolidationLookahead`` above 1, a digest prompt without known facts and a user that
    holds 2 or more jobs, the users run as concurrent groups and each group applies its jobs in
    order (``_process_user_group``). Every other batch takes the unchanged path below."""
    semaphore = asyncio.Semaphore(max(1, int(cfg["consolidationMaxConcurrency"])))
    limiter = limiter_for(_digest_rate_limit(cfg))
    lookahead = _lookahead_for(cfg)
    groups = _user_groups(runnable)
    overlap_possible = len(groups) < len(runnable)
    if lookahead > 1 and overlap_possible and not digest_input_is_session_local():
        logger.info(
            f"[MemoryConsolidation] consolidationLookahead={lookahead} not applied: "
            "the digest prompt carries known facts, so each digest waits for the store "
            "of the session before it"
        )
        lookahead = 1
    if lookahead > 1 and overlap_possible:
        # Every job after the first of a group is itself a prefetch, so one user needs
        # `lookahead` slots to keep `lookahead` calls in flight.
        prefetch_slots = asyncio.Semaphore(lookahead)
        by_group = await asyncio.gather(
            *(
                _process_user_group(
                    sm,
                    group,
                    cfg=cfg,
                    bucket_day=bucket_day,
                    semaphore=semaphore,
                    limiter=limiter,
                    lookahead=lookahead,
                    prefetch_slots=prefetch_slots,
                )
                for group in groups
            )
        )
        return sum(1 for outcomes in by_group for ok in outcomes if ok)
    outcomes = await asyncio.gather(
        *(
            _process_claimed_job(
                sm, item, cfg=cfg, bucket_day=bucket_day, semaphore=semaphore, limiter=limiter
            )
            for item in runnable
        )
    )
    return sum(1 for ok in outcomes if ok)


async def consolidate_working_to_episodic(sm: async_sessionmaker[AsyncSession]) -> int:
    """Drain the durable consolidation queue one batch; return the number of
    sessions consolidated."""
    settings = get_settings()
    cfg = _queue_settings()
    now = now_iso()
    bucket_day = datetime.now(UTC).strftime("%Y-%m-%d")
    idle_sec = int_setting(
        "memoryConsolidationIdleSec",
        env_default=settings.memory_consolidation_idle_sec,
        lo=1,
        hi=604_800,
    )
    cutoff_iso = (datetime.now(UTC) - timedelta(seconds=idle_sec)).strftime(
        "%Y-%m-%dT%H:%M:%S.000Z"
    )
    _max_turns, chunk_turns = digest_chunk_settings()
    window_chars = effective_consolidation_window_chars()
    synthesis_on = synthesis_enabled()

    claimed = await _reap_and_enqueue_sessions(
        sm,
        cfg=cfg,
        now=now,
        cutoff_iso=cutoff_iso,
        chunk_turns=chunk_turns,
        window_chars=window_chars,
    )
    if not claimed:
        return 0

    runnable, fault_alerts = await _admit_claimed_jobs(
        sm,
        claimed,
        cfg=cfg,
        bucket_day=bucket_day,
        cutoff_iso=cutoff_iso,
        synthesis_on=synthesis_on,
    )
    if fault_alerts:
        await _emit_consolidation_fault_alerts(sm, fault_alerts, bucket_day=bucket_day)
    if not runnable:
        return 0

    return await _execute_consolidation_batch(sm, runnable, cfg=cfg, bucket_day=bucket_day)


def _strengthened(row: Mapping[str, Any]) -> dict[str, Any]:
    """The confidence and the importance of *row* after one more claim states it."""
    old_conf = row.get("confidence") or _FACT_BASE_CONFIDENCE
    importance = (row.get("importance") or _FACT_BASE_IMPORTANCE) + _REINFORCE_IMPORTANCE_STEP
    new_conf = min(1.0, old_conf + 0.1 * (1.0 - old_conf))
    return {"confidence": new_conf, "importance": min(importance, 1.0)}


async def _fold_into_match(
    sm: async_sessionmaker[AsyncSession],
    match: dict[str, Any],
    plan: IngestPlan,
    claim: Mapping[str, Any],
    *,
    session: AsyncSession | None = None,
) -> None:
    """Fold a new claim INTO *match* instead of storing it as a fact of its own — the verbatim
    restatement and an adjudicated DUPLICATE alike (lesson-strengthening): asymptotic
    confidence, importance bump, decay anchor advanced to wall clock.

    The match takes the sources of *claim* only when both come from one session. A claim of
    another session is stored as a restatement of the match (repositories/restatement.py), so an
    erase of one session keeps what the other one states. The row's ``ts`` stays put; only
    ``lastReinforcedAt`` moves — re-stamping ``ts`` would make a merely-touched stale claim
    look freshly observed to recall's temporal window. A match still pending in this batch has
    no id yet and is merged in place on its dict, with no DB write of its own.

    *session*: when given, the writes flush onto it and the CALLER commits, joining the caller's
    shared transaction. When omitted (default): its own session + commit.
    """
    from ..repositories.restatement import fold_session, place_claim  # noqa: PLC0415
    from ..repositories.session_memory import reinforce_fact  # noqa: PLC0415

    values = _strengthened(match)
    merged: list[int] | None = sorted(set(match.get("sourceIds") or []) | set(claim["sourceIds"]))
    if (fact_id := match.get("id")) is not None:
        async with fold_session(sm, session, plan.user_id) as writer:
            joins = await place_claim(
                writer,
                fact_id=fact_id,
                seen=plan.targets.get(fact_id),
                claim=claim,
                current_model=plan.model,
                strengthen=_strengthened,
            )
            if not joins:
                merged = match.get("sourceIds")
            await reinforce_fact(
                writer,
                fact_id=fact_id,
                source_ids=merged if joins else None,
                touch_iso=now_iso(),
                **values,
            )
    match.update(values, sourceIds=merged)


async def _fold_tracked(
    sm: async_sessionmaker[AsyncSession],
    match: dict[str, Any],
    reinforced: dict[int, dict[str, Any]],
    plan: IngestPlan,
    claim: Mapping[str, Any],
    *,
    session: AsyncSession | None = None,
) -> None:
    """`_fold_into_match`, but a committed row folded twice in one batch keeps both folds.

    Each claim's candidate is its own copy of the stored row, read before any fold ran.
    *reinforced* maps a row id to the values its latest fold wrote. They replace the copy's
    stale values before the next fold builds on them.
    """
    row_id = match.get("id")
    if row_id is not None:
        match.update(reinforced.get(row_id, {}))
    await _fold_into_match(sm, match, plan, claim, session=session)
    if row_id is not None:
        reinforced[row_id] = {key: match[key] for key in ("confidence", "importance", "sourceIds")}


async def _apply_ingest_plan(
    sm: async_sessionmaker[AsyncSession],
    plan: IngestPlan,
    *,
    session: AsyncSession | None = None,
) -> int:
    """Write what *plan* decided and return ``plan.changed``. A plan can be applied once.

    Verbatim folds reinforce their matches first. Each adjudicated DUPLICATE folds its claim
    away. Every other claim keeps its row, and a REFINEMENT or CORRECTION also retires one
    committed row, at most once per batch. The surviving rows, their concepts and the
    retirements are written together, so a crash never retires a row whose successor is
    missing. *session* has the meaning that it has for `ingest_facts`.
    """
    from ..repositories.session_memory import (  # noqa: PLC0415
        insert_concepts,
        insert_memories,
        supersede_memory,
    )

    user_id, event_ts = plan.user_id, plan.event_ts
    reinforced: dict[int, dict[str, Any]] = {}
    for verbatim, claim in zip(plan.verbatim_folds, plan.verbatim_claims, strict=True):
        await _fold_tracked(sm, verbatim, reinforced, plan, claim, session=session)
        metrics.record_fact_ingest_outcome("band1_reinforce")
    # (stale row, its successor's row dict) — resolved to ids and written only once the
    # successor exists, inside the same transaction (see below).
    supersede_intents: list[tuple[dict[str, Any], dict[str, Any]]] = []
    # Staged rows an adjudicated DUPLICATE folded away, keyed by identity: two claims in
    # one batch can carry equal dicts, so `list.remove` could drop the wrong one.
    folded: set[int] = set()
    # Committed ids already retired by this batch. A stored row offered as a candidate to
    # two claims must not be retired twice — the second write would overwrite the first
    # successor pointer and leave two latest rows contradicting each other.
    retired_ids: set[int] = set()
    # Every outcome below describes a row the end-of-batch insert has yet to write, so it
    # is only true once that insert commits — a failed batch must credit nothing it rolled
    # back. A fold commits on its own and is counted immediately.
    deferred_outcomes = list(plan.deferred_outcomes)
    for (new_row, by_ref), verdict in zip(plan.staged, plan.verdicts):
        target = by_ref.get(verdict.ref) if verdict.ref is not None else None
        if target is None:
            deferred_outcomes.append(verdict.outcome)
            continue
        if verdict.decision == "DUPLICATE":
            folded.add(id(new_row))
            await _fold_tracked(sm, target, reinforced, plan, new_row, session=session)
            metrics.record_fact_ingest_outcome(verdict.outcome)
            continue
        target_id = target.get("id")
        if target_id is None or target_id in retired_ids:
            deferred_outcomes.append("adjudicated_distinct")
            continue
        retired_ids.add(target_id)
        supersede_intents.append((target, new_row))
        deferred_outcomes.append(verdict.outcome)
    new_rows = [row for row in plan.new_rows if id(row) not in folded]

    if new_rows:

        async def _write_new_rows(s: AsyncSession) -> None:
            ids = await insert_memories(s, new_rows, current_model=plan.model)
            for row_id, row in zip(ids, new_rows):
                row["id"] = row_id
            concept_rows = [
                {"memoryId": row["id"], "userId": user_id, "concept": concept}
                for row in new_rows
                for concept in (row.get("concepts") or [])
            ]
            if concept_rows:
                await insert_concepts(s, concept_rows)
            # Retirements ride the SAME transaction as the successors they point at:
            # committing them first would leave a crash window where the old claim is
            # retired and its replacement was never written, and the user loses the
            # knowledge outright. tvalidEnd is the successor's validity start —
            # COALESCE(tvalid, ts), and nothing writes tvalid, so event_ts (every new
            # row's ts) is exactly that.
            for stale_row, successor in supersede_intents:
                expect_target(s, stale_row["id"], plan.targets.get(stale_row["id"]))
                await supersede_memory(
                    s,
                    memory_id=stale_row["id"],
                    new_id=successor["id"],
                    tvalid_end=event_ts,
                    user_id=user_id,
                )

        if session is not None:
            await _write_new_rows(session)
        else:
            async with sm() as owned:
                await _write_new_rows(owned)
                await require_targets(owned, user_id)
                await owned.commit()
    if session is not None:
        await emit_ingest_labels(
            session,
            user_id=user_id,
            project=plan.project,
            source_session_id=plan.source_session_id,
            role=plan.role,
            claim_pairs=plan.claim_pairs,
            staged=plan.staged,
            verdicts=plan.verdicts,
            folded=folded,
            supersede_intents=supersede_intents,
        )
    for outcome in deferred_outcomes:
        metrics.record_fact_ingest_outcome(outcome)
    return plan.changed


async def ingest_facts(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    facts: list[dict[str, Any]],
    source_ids: list[int],
    event_ts: str,
    project: str | None = None,
    tier: str = "semantic",
    role: str = "fact",
    importance: float = _FACT_BASE_IMPORTANCE,
    session: AsyncSession | None = None,
    source_session_id: str | None = None,
    origin_class: str | None = None,
    row_extra: dict[str, Any] | None = None,
) -> int:
    """Fold-or-store typed durable claims; return rows changed.

    *event_ts* is the event-time coordinate of the source material these claims were
    distilled from (the LATEST, when several sources merge) — it becomes each new row's
    ``ts``. *tier*/*role*/*importance* select the durable tier: the defaults are the semantic
    fact tier, and `_ingest_procedures` passes the procedural ones so both tiers share this
    one dedup path. *origin_class* marks each NEW row only. A fold reinforces its match and
    appends *source_ids* to its ``sourceIds`` when both come from one session. A claim of another
    session is stored as a restatement. A fold keeps the origin class of the match.

    Per claim, candidates are RETRIEVED (never decided) by cosine — the indexed, cross-tier
    `nearest_semantic_facts` down to ``memoryDedupCandidateFloor``, capped at
    ``memoryDedupCandidatesPerFact``. Then:

    - a VERBATIM restatement (`_verbatim_match`: exact text, or cosine at or above
      ``memory_semantic_duplicate_ceiling``) folds into its match and is not stored — the
      cheap path, no LLM;
    - every other claim WITH candidates goes to the batched LLM adjudicator in ONE call per
      batch, which returns DUPLICATE (fold), REFINEMENT/CORRECTION (store the new row, SOFT
      close out the stale one) or DISTINCT (store, retire nothing);
    - a claim with no candidate at all is simply stored.

    Cosine bands used to make the whole decision and could not: folding precision
    was low even at cosine 0.96, and the lexical retirement predicate they were paired with
    had no precision at all, so band 2 always inserted and nothing folded a paraphrase.
    Every fail-open path of the adjudicator — disabled, no capable summarizer, LLM error,
    timeout, truncation, parse failure, over budget — resolves to exactly that old behavior:
    store the claim, retire nothing.

    A retirement is a soft close-out: ``isLatest=false`` plus the validity interval
    (``supersededBy`` = the successor's id, ``tvalidEnd`` = the successor's validity start).
    Nothing here ever DELETEs. It is deferred to the same session and commit as the insert,
    so a crash can never retire a row whose successor was never written, and a stored row
    offered as a candidate to two claims in one batch is retired at most once. Fail-open per
    user batch.

    All claim texts are embedded in ONE batched call, candidate retrieval is
    the indexed pgvector query rather than an O(n) Python scan, and every surviving row is
    written by one bulk `insert_memories` + `insert_concepts` pair at end of batch. The
    degraded no-embedder path (no model yet, or this claim's embed failed)
    contributes no candidates, so it stores the claim unchanged.

    *session*: when given, every DB touch in this call — including the
    `get_semantic_facts`/`nearest_semantic_facts` reads, not just the writes — runs on it
    instead of opening a separate one. Reads join too, not only writes: opening any OTHER
    session on the same connection while this one is mid-transaction (flushed but not yet
    committed) is a correctness hazard under the SQLite test engine's single shared
    (StaticPool) connection — an independently-closed sibling session there implicitly
    rolls back whatever the shared session had already flushed, silently discarding it
    with no exception (verified: a bare nested read-then-close on the same StaticPool
    connection rolls back a sibling's already-flushed, uncommitted insert). Every write
    (each fold, the final bulk insert/supersede) flushes and the CALLER commits — this
    call joins whatever larger atomic unit the caller is building (one digest's full
    write, or one consolidation group) — and a failure anywhere in this function
    propagates instead of being swallowed, so the caller's rollback covers it too.
    `adjudicate()`'s own DB touches join the SAME *session* too, with one exception:
    it is threaded straight through to `adjudicate(sm, ..., session=session)`
    below, which threads it on into `digest_spend.get_daily_cost`/`add_daily_cost` and
    `resolve_summarizer_for_user` — so every DB touch this function reaches, including the
    adjudicator's own spend-cap/resolver calls, is part of the one shared transaction. The
    exception is the charge on a session from `digest_spend.charging_session`, which is written
    after that session closes, so a rollback keeps it.
    A caller that passes *session* calls ``restatement.require_targets`` before it commits, so
    nothing is stored when a row that a claim folded into or retired is gone.
    When *session* is omitted (default), unchanged: every write commits on its own, and a
    failure is logged and swallowed (fail-open per user batch). A failure while planning
    writes nothing and returns 0. A failure while applying returns the planned count.

    *source_session_id* names the session the claims were distilled from, or None when they
    come from several. It only labels the batch that a registered ``dedup_labels`` hook
    receives. That hook runs only with a shared *session*, after the new rows are written.

    The call is `plan_ingest` (every read and the adjudicator call, no write) followed by
    `_apply_ingest_plan` (every write). *row_extra* adds columns to each NEW row only.
    """
    plan: IngestPlan | None = None
    try:
        plan = await plan_ingest(
            sm,
            user_id=user_id,
            facts=facts,
            source_ids=source_ids,
            event_ts=event_ts,
            project=project,
            tier=tier,
            role=role,
            importance=importance,
            session=session,
            source_session_id=source_session_id,
            origin_class=origin_class,
            row_extra=row_extra,
            hooks=PlanHooks(
                embed=embed_documents_off_loop,
                get_embedder=get_embedder,
                current_model=current_embedder_model,
                verbatim_match=_verbatim_match,
                adjudicate=adjudicate,
                now_iso=now_iso,
            ),
        )
        return await _apply_ingest_plan(sm, plan, session=session)
    except Exception as exc:  # noqa: BLE001
        if session is not None:
            # Propagate so the caller's shared transaction rolls back the
            # whole attempt — never swallow a failure this function did not commit.
            raise
        logger.warn(
            f"[MemoryConsolidation] fact ingestion failed: {scrub_secrets_text(str(exc))}",
            exc_info=True,
        )
    return plan.changed if plan is not None else 0


async def _ingest_procedures(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    procedures: list[str],
    source_ids: list[int],
    event_ts: str,
    project: str | None = None,
    session: AsyncSession | None = None,
    source_session_id: str | None = None,
    origin_class: str | None = None,
    row_extra: dict[str, Any] | None = None,
) -> int:
    """Fold-or-store procedural how-to rows; return rows changed.

    Delegates to `ingest_facts` on the procedural tier, which is the whole point: the probe
    this replaces was a byte-exact, case-SENSITIVE ``content.in_(...)`` with no project
    scope, no ``isLatest`` filter and no embedding, and it folded NOTHING in the corpus's
    lifetime.
    Routing this tier through the shared verbatim fold + LLM adjudicator gives a
    near-duplicate procedure a real decision, and — because `nearest_semantic_facts` is
    cross-tier by default — lets a procedure and the semantic claim restating it see each
    other at last.

    *session* and *source_session_id*: passed straight through to `ingest_facts`. See its
    docstring.
    """
    return await ingest_facts(
        sm,
        user_id=user_id,
        **procedure_ingest_kwargs(procedures),
        source_ids=source_ids,
        event_ts=event_ts,
        project=project,
        session=session,
        source_session_id=source_session_id,
        origin_class=origin_class,
        row_extra=row_extra,
    )


async def _ingest_graph(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    entities: list[dict[str, Any]],
    relations: list[dict[str, Any]],
    memory_id: int,
    ts_iso: str,
    session: AsyncSession | None = None,
) -> None:
    """Write the digest's typed entities + relations into the memory graph.

    Relations resolve source/target names against THIS digest's entity batch
    (agentmemory's batch-local resolution — cross-batch linking happens
    naturally when names recur).

    *session*: when given, every write flushes onto it and the CALLER commits —
    a failure propagates so the caller's shared transaction rolls back the whole attempt
    (the digest row and facts/procedures this graph batch came from, included). When
    omitted (default), unchanged: its own session + commit, fail-open — a graph write
    failure never fails the digest.
    """
    from ..repositories.graph import (  # noqa: PLC0415
        link_mentions,
        upsert_entities,
        upsert_relation,
    )
    from ..shared.entities import normalize_entity  # noqa: PLC0415

    async def _write(s: AsyncSession) -> None:
        name_to_id: dict[str, int] = {}
        for entity in entities:
            name = str(entity.get("name") or "").strip()
            if not name:
                continue
            ids = await upsert_entities(
                s,
                user_id=user_id,
                names=[name],
                ts_iso=ts_iso,
                entity_type=str(entity.get("type") or "concept"),
            )
            name_to_id.update(ids)
        if name_to_id:
            await link_mentions(
                s,
                user_id=user_id,
                entity_ids=list(name_to_id.values()),
                memory_id=memory_id,
            )
        for relation in relations:
            source_id = name_to_id.get(normalize_entity(str(relation.get("source") or "")))
            target_id = name_to_id.get(normalize_entity(str(relation.get("target") or "")))
            if source_id is None or target_id is None or source_id == target_id:
                continue
            await upsert_relation(
                s,
                user_id=user_id,
                source_entity_id=source_id,
                target_entity_id=target_id,
                relation_type=str(relation.get("type") or "related_to")[:40],
                weight=float(relation.get("weight") or 0.5),
                source_memory_ids=[memory_id],
                ts_iso=ts_iso,
            )

    if session is not None:
        await _write(session)
        return

    try:
        async with sm() as owned:
            await _write(owned)
            await owned.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warn(
            f"[MemoryConsolidation] graph ingestion failed: {scrub_secrets_text(str(exc))}",
            exc_info=True,
        )


def effective_decay_access_grace_days() -> int:
    """Recency-exemption window (days) for the anchored decay sweep; 0 = no grace period.

    ``optional_int_setting``: 0 means every anchor-eligible row decays regardless of how
    recently it was accessed (the ``access_grace_cutoff_iso`` this feeds becomes ``None``,
    which skips ``get_decayable_derived``'s exemption filter entirely) — a real, meaningful
    setting that ``int_setting``'s ``admin or env_default`` could not represent. ``lo=0``
    for the same reason; ``hi=3650`` (10 years) is a judgement call, not a derived ceiling.
    """
    return optional_int_setting(
        "memoryDecayAccessGraceDays",
        env_default=get_settings().memory_decay_access_grace_days,
        lo=0,
        hi=3650,
    )


async def decay_derived_memories(sm: async_sessionmaker[AsyncSession]) -> int:
    """ANCHORED weekly confidence decay over semantic/procedural rows;
    returns rows decayed.

    conf = max(floor, conf - 0.05 * whole weeks since anchor); anchor advances to
    now on every application (agentmemory's unanchored variant recompounded per
    run and is deliberately not adopted). Rows decayed to <= 0.1 with zero
    reinforcements are soft-retired (isLatest=false) — never deleted.
    """
    from datetime import datetime as dt  # noqa: PLC0415

    from ..repositories.session_memory import (  # noqa: PLC0415
        apply_decay,
        get_decayable_derived,
    )

    week_ago_iso = (datetime.now(UTC) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    grace_days = effective_decay_access_grace_days()
    access_cutoff = access_grace_cutoffs(grace_days)[1] if grace_days > 0 else None
    try:
        rows = await get_decayable_derived(
            sm,
            anchor_cutoff_iso=week_ago_iso,
            access_grace_cutoff_iso=access_cutoff,
            skip_memory_off=get_settings().auth_enabled,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryConsolidation] decay scan failed: {exc}")
        return 0
    if not rows:
        return 0

    stamp = now_iso()
    now_dt = datetime.now(UTC)
    decayed = 0
    try:
        async with sm() as session:
            for row in rows:
                try:
                    anchor = dt.fromisoformat(str(row["anchor"]).replace("Z", "+00:00"))
                except ValueError:
                    continue
                weeks = int((now_dt - anchor).days // 7)
                if weeks < 1:
                    continue
                old_conf = (
                    row["confidence"] if row["confidence"] is not None else _FACT_BASE_CONFIDENCE
                )
                new_conf = max(_DECAY_FLOOR, old_conf - _DECAY_PER_WEEK * weeks)
                retire = new_conf <= _RETIRE_THRESHOLD and (row["reinforcements"] or 0) == 0
                await apply_decay(
                    session,
                    memory_id=row["id"],
                    confidence=new_conf,
                    stamp_iso=stamp,
                    retire=retire,
                )
                decayed += 1
            await session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryConsolidation] decay write failed: {exc}")
    if decayed:
        logger.info(f"[MemoryConsolidation] decayed {decayed} derived row(s)")
    return decayed


async def consolidate_episodic_to_semantic(
    sm: async_sessionmaker[AsyncSession],
    digests: list[dict[str, Any]],
    *,
    retry: set[int] | None = None,
) -> int:
    """Extract semantic facts from *digests* (grouped per user AND project); return facts
    inserted + reinforced. Does NOT stamp the digests — the tick does, once, after
    the procedural stage has mined the same batch.

    Grouping includes the project because the resulting `ingest_facts` call must be
    project-scoped: called without one, its candidate pool (and therefore every fold and
    every retirement) spanned EVERY project this user has, so one project's claim could
    retire another's — the same leak `get_semantic_facts`' project scope closed on the
    per-session path.

    Each group's `ingest_facts` call runs inside its OWN shared session, opened
    after that group's `extract_facts` LLM call has already returned, with one commit per
    group — so a mid-group failure (any fold, or the final bulk write) rolls back that
    group's writes atomically while leaving sibling groups' already-committed work intact.
    The existing per-group `try/except` still isolates one group's failure from the rest.

    A group whose digests or fold targets changed during a model call stores nothing. Its digest
    ids go to *retry*, so the caller leaves them for a later run.
    """
    if not digests:
        return 0

    from ..repositories.digest_spend import charging_session  # noqa: PLC0415

    by_scope: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
    for digest in digests:
        if digest.get("tier") == "agent_reported" or digest.get("role") == "agent_reported":
            continue
        by_scope.setdefault((digest["userId"], digest.get("project")), []).append(digest)

    changed = 0
    for (user_id, project), scope_digests in by_scope.items():
        try:
            candidates = await resolve_summarizer_for_user(sm, user_id, "facts")
            if not candidates:
                continue
            texts = [d["content"] for d in scope_digests]
            facts = await _run_with_failover(candidates, "facts", lambda s: s.extract_facts(texts))
            gate_on = fact_quality_gate_enabled()
            facts = [f for f in facts if _keep_claim(f, gate_on=gate_on)]
            if not facts:
                continue
            async with charging_session(sm) as session:
                group_changed = await ingest_facts(
                    sm,
                    user_id=user_id,
                    facts=[
                        {"text": fact, "type": "fact", "confidence": _FACT_BASE_CONFIDENCE}
                        for fact in facts
                    ],
                    source_ids=[d["id"] for d in scope_digests],
                    event_ts=max(d["ts"] for d in scope_digests),
                    project=project,
                    session=session,
                )
                await require_sources(session, user_id, scope_digests)
                await require_targets(session, user_id)
                await session.commit()
            changed += group_changed
        except SourceErasedError:
            logger.info("[MemoryConsolidation] semantic stage discarded, a row changed")
            if retry is not None:
                retry.update(d["id"] for d in scope_digests)
        except Exception as exc:  # noqa: BLE001
            logger.warn(
                f"[MemoryConsolidation] semantic stage failed for one user: {type(exc).__name__}"
            )
    return changed


async def consolidate_to_procedural(
    sm: async_sessionmaker[AsyncSession], digests: list[dict[str, Any]]
) -> int:
    """Extract procedural how-to rows from *digests* (grouped per user AND project); return
    the number inserted. No dedup pass in v1 — batch stamping guarantees a
    digest is only ever mined once.

    Grouping includes the project, and the inserted row carries it, for the same reason
    `consolidate_episodic_to_semantic` does: a procedural row written with project=NULL is
    a GLOBAL row, so it surfaces in every project's recall and every project's dedup
    candidate pool — and the retro dedup sweep would then be free to fold one project's
    procedure into another's. The project a digest came from is the project its procedures
    belong to.

    Each group's procedure inserts share ONE session, opened after that group's
    `extract_procedures`/embed calls have already returned, with one commit per group
    (today: N independent commits, one per procedure) — so a mid-group failure rolls back
    every procedure inserted so far for that group instead of losing only the failed one
    while its earlier siblings stay stranded half-committed. The existing per-group
    `try/except` still isolates one group's failure from the rest.
    """
    if not digests:
        return 0

    by_scope: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
    for digest in digests:
        if digest.get("tier") == "agent_reported" or digest.get("role") == "agent_reported":
            continue
        by_scope.setdefault((digest["userId"], digest.get("project")), []).append(digest)

    inserted = 0
    for (user_id, project), user_digests in by_scope.items():
        try:
            candidates = await resolve_summarizer_for_user(sm, user_id, "procedures")
            if not candidates:
                continue
            texts = [d["content"] for d in user_digests]
            procedures = await _run_with_failover(
                candidates, "procedures", lambda s: s.extract_procedures(texts)
            )
            gate_on = fact_quality_gate_enabled()
            procedures = [
                p
                for raw in procedures
                if _keep_claim(p := scrub_secrets_text(raw), gate_on=gate_on)
            ]
            digest_ids = [d["id"] for d in user_digests]
            # Several digests merge into one procedural row: take the latest event time.
            # `ts` is a fixed-width UTC now_iso() string, so lexicographic max is chronological.
            event_ts = max(d["ts"] for d in user_digests)
            vecs = await embed_documents_off_loop(
                get_embedder(), procedures, log_prefix="consolidation:procedural-tick"
            )
            group_inserted = 0
            async with sm() as session:
                for procedure, vec in zip(procedures, vecs):
                    row_id = await _insert_derived_row(
                        sm,
                        {
                            "sessionContentId": None,
                            "userId": user_id,
                            "sessionId": None,
                            "ts": event_ts,
                            "role": "procedure",
                            "content": procedure,
                            "embedding": vec,
                            "importance": _PROCEDURE_BASE_IMPORTANCE,
                            "concepts": extract_concepts(procedure),
                            "enrichedAt": now_iso(),
                            "tier": "procedural",
                            "sourceIds": digest_ids,
                            "project": project,
                        },
                        session=session,
                    )
                    if row_id is not None:
                        group_inserted += 1
                await require_sources(session, user_id, user_digests)
                await session.commit()
            inserted += group_inserted
        except Exception as exc:  # noqa: BLE001
            logger.warn(
                f"[MemoryConsolidation] procedural stage failed for one user: {type(exc).__name__}"
            )
    return inserted


_tick_count = 0


def effective_decay_every_n_ticks() -> int:
    """Consolidation ticks between anchored decay sweeps; 0 = sweep disabled.

    ``optional_int_setting``: 0 means the cadence gate below (``if every_n > 0 and
    _tick_count % every_n == 0``) short-circuits before the modulo, so the sweep never
    fires — a real, meaningful setting, and also the guard that keeps a stored 0 from
    ever reaching a ``% 0`` division. ``lo=0`` for the same reason a plain int_setting's
    ``admin or env_default`` cannot represent that stored zero; ``hi=1_000_000`` is a
    judgement call, mirroring memoryDedupSweepDailySpendCapUsd's own generous ceiling.
    """
    return optional_int_setting(
        "memoryDecayEveryNTicks",
        env_default=get_settings().memory_decay_every_n_ticks,
        lo=0,
        hi=1_000_000,
    )


async def run_memory_consolidation_tick(sm: async_sessionmaker[AsyncSession]) -> int:
    """One full tick: drain a batch of the consolidation queue (which now extracts
    facts/graph/procedures inline), mine any LEGACY unconsumed digests,
    and periodically run the anchored decay sweep. Gated on
    memory_consolidation_enabled() — zero DB work while the switch is off or the cache is cold.
    Returns the number of sessions consolidated this tick, which the periodic
    loop accrues into the worker heartbeat's itemsProcessed. Public and directly
    callable (the testability convention shared with enrichment/sweeper workers).

    After that work it advances at most one item of an operator-requested usefulness backfill.
    That drain never creates runs and never fails the tick.
    """
    if not memory_consolidation_enabled():
        return 0
    return await _consolidate_and_mine(sm)


async def consolidation_work_due(sm: async_sessionmaker[AsyncSession]) -> bool:
    """True when a tick would find work: a job that a claim can take, a stale claim, a session that
    went idle, or a live session with a full window of turns. It reads four small queries and loads
    nothing, so a caller can skip the model and the rest of the tick when it is False."""
    from ..repositories import consolidation_jobs  # noqa: PLC0415
    from ..repositories.session_memory import (  # noqa: PLC0415
        get_idle_working_sessions,
        get_material_working_sessions,
    )

    idle_sec = int_setting(
        "memoryConsolidationIdleSec",
        env_default=get_settings().memory_consolidation_idle_sec,
        lo=1,
        hi=604_800,
    )
    cutoff_iso = (datetime.now(UTC) - timedelta(seconds=idle_sec)).strftime(
        "%Y-%m-%dT%H:%M:%S.000Z"
    )
    _max_turns, chunk_turns = digest_chunk_settings()
    window_chars = effective_consolidation_window_chars()
    cfg = _queue_settings()
    return bool(
        await consolidation_jobs.has_claimable(sm, now=now_iso())
        # A claim that a stopped process left. Only the reaper of a tick returns it to the queue.
        or await consolidation_jobs.list_stale_claimed(
            sm,
            claim_cutoff_iso=iso_after_seconds(-effective_claim_lease_sec(cfg)),
            heartbeat_cutoff_iso=iso_after_seconds(-effective_heartbeat_cutoff_sec(cfg)),
            limit=1,
        )
        or await get_idle_working_sessions(sm, idle_cutoff_iso=cutoff_iso, limit=1)
        or (
            window_chars
            and await get_material_working_sessions(
                sm, min_turns=chunk_turns, min_chars=window_chars, limit=1
            )
        )
    )


async def release_own_claims(sm: async_sessionmaker[AsyncSession]) -> int:
    """Hand every job that this process still holds back to the queue. A tick that a time limit
    cancels leaves the jobs that it claimed but never started, and their lease would hide them
    from the next run. Returns the number of jobs released."""
    from ..repositories import consolidation_jobs  # noqa: PLC0415

    return await consolidation_jobs.release_claimed_by(sm, _INSTANCE_TAG, now_iso=now_iso())


async def _consolidate_and_mine(sm: async_sessionmaker[AsyncSession]) -> int:
    global _tick_count

    from ..repositories.session_memory import (  # noqa: PLC0415
        get_unconsumed_digests,
        stamp_consolidated,
    )

    consolidated = await consolidate_working_to_episodic(sm)
    _tick_count += 1
    every_n = effective_decay_every_n_ticks()
    if every_n > 0 and _tick_count % every_n == 0:
        await decay_derived_memories(sm)

    try:
        digests = await get_unconsumed_digests(sm, limit=_DIGEST_BATCH)
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryConsolidation] digest fetch failed: {exc}")
        return consolidated
    if not digests:
        return consolidated

    # The legacy digest-mining stages (2/3) run ONLY for Deep-memory-enabled
    # (user, project) pairs. Filter before mining AND stamping — a disabled-project
    # digest stays unstamped for later, mirroring the stage-1 skip. (Modern digests are
    # consumed at creation, so this batch is near-empty in practice.)
    gate_cache: DeepGateCache = {}
    enabled_digests: list[dict[str, Any]] = []
    # A hard-off user's digests stay unmined and unstamped (a lookup error mines none).
    memory_off, memory_off_error = await memory_off_verdict(sm, {d["userId"] for d in digests})
    if memory_off_error is not None:
        return consolidated
    for digest in digests:
        if digest["userId"] in memory_off:
            continue
        if await deep_memory_enabled_for(sm, digest["userId"], digest.get("project"), gate_cache):
            enabled_digests.append(digest)
    if not enabled_digests:
        return consolidated
    digests = enabled_digests

    retry: set[int] = set()
    await consolidate_episodic_to_semantic(sm, digests, retry=retry)
    # Neither stage consumes a digest of a discarded group, so a later run mines it again.
    digests = [digest for digest in digests if digest["id"] not in retry]
    await consolidate_to_procedural(sm, digests)

    try:
        async with sm() as session:
            await stamp_consolidated(
                session,
                memory_ids=[d["id"] for d in digests],
                stamp_iso=now_iso(),
                chunk_size=_promote_chunk_size(_queue_settings()),
            )
            await session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryConsolidation] digest stamping failed: {exc}")

    return consolidated


async def _tick() -> int:
    from ..shared.platform.engine import get_memory_sessionmaker  # noqa: PLC0415

    return await run_memory_consolidation_tick(get_memory_sessionmaker())


def start_memory_consolidation() -> None:
    global _task
    # Raw env, deliberately unresolved: <= 0 disables the worker entirely, and the
    # live resolver's lo=1 clamp would silently override that documented contract.
    if get_settings().memory_consolidation_interval_sec <= 0:
        return
    loop = run_periodic(
        _tick,
        lambda: int_setting(
            "memoryConsolidationIntervalSec",
            env_default=get_settings().memory_consolidation_interval_sec,
            lo=1,
            hi=86_400,
        ),
        label=_WORKER_LABEL,
        fail_verb="tick failed",
        initial_delay=30.0,
    )
    _task = start_periodic(_task, loop, start_log="[MemoryConsolidation] background worker started")


async def stop_memory_consolidation() -> None:
    global _task
    await stop_periodic(_task)
    _task = None


__all__ = [
    "memory_consolidation_enabled",
    "deep_memory_enabled_for",
    "llm_summarizer_available_for",
    "resolve_summarizer_for_user",
    "resolve_summarizer_key_source",
    "effective_claim_lease_sec",
    "effective_heartbeat_cutoff_sec",
    "consolidate_working_to_episodic",
    "consolidate_episodic_to_semantic",
    "consolidate_to_procedural",
    "ingest_facts",
    "decay_derived_memories",
    "run_memory_consolidation_tick",
    "consolidation_work_due",
    "release_own_claims",
    "start_memory_consolidation",
    "stop_memory_consolidation",
]
