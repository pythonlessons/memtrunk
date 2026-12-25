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
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..clients.embedder_client import current_embedder_model, embed_documents_off_loop, get_embedder
from ..repositories.erase_guard import SourceErasedError, require_sources
from ..repositories.events import emit_memory_event
from ..repositories.restatement import facts_of_session, require_targets
from ..repositories.session_memory import is_statement_timeout
from ..shared import extensions
from ..shared.access_mode import access_grace_cutoffs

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
from ..shared.runtime_config import (
    bool_setting,
    get_settings,
    int_setting,
    optional_int_setting,
    server_settings,
)
from ..shared.text_scrub import (
    REDACTED,
    scrub_derived_text,
    scrub_for_storage,
    scrub_secrets_text,
)
from .adjudicator import (
    DAILY_LLM_SPEND_CAP_USD,
    adjudicate,
)
from .concepts import extract_concepts
from .consolidation_backoff import (
    _defer_streak,
    _fault_defer_sec,
    _is_connection_lost,
    _seconds_until_next_utc_day,
    _unavailable_defer_sec,
)
from .consolidation_memory_gate import (
    DeepGateCache,
    MemoryGateDiscard,
    deep_forbidden,
    deep_memory_enabled_for,
    memory_off_verdict,
    require_memory_on,
    require_memory_still_on,
)
from .consolidation_throttle import RateLimiter, limiter_for
from .dead_revive import (
    dead_letter_notice,
    effective_revive_backoff_sec,
    effective_revive_max,
    revive_due_jobs,
)
from .digest_batch import max_chunks_per_run
from .digest_coverage import covered_turns
from .digest_input import (
    _observe_contamination,
    _record_contamination_error,
    _split_promotable,
)
from .early_digest import (
    EarlyResults,
    PromptFacts,
    StaleDigest,
    may_call_again,
    ranked_facts,
    require_same_facts,
)
from .fact_quality import claim_reject_reason
from .ingest_apply import apply_ingest_plan
from .ingest_plan import (
    FACT_BASE_CONFIDENCE,
    FACT_BASE_IMPORTANCE,
    PROCEDURE_BASE_IMPORTANCE,
    IngestPlan,
    PlanHooks,
    plan_ingest,
    plan_tiers,
)
from .ingest_plan import verbatim_match as _verbatim_match
from .item_progress import (
    _INSTANCE_TAG,
    _WORKER_LABEL,
    _ItemCeilingExceeded,
    _ItemProgress,
    _ItemStalled,
)
from .mining_spend import at_a_cap, by_group, charged_group, uncapped_digests
from .project_run import RunTriggers, Wait, plan_job_run
from .spend_meter import SpendMeter, current_spend_meter, spend_meter_scope
from .statement_timeout import apply_worker_statement_timeout as _apply_worker_statement_timeout
from .summarizer import (
    ProgressCallback,
    Summarizer,
    SummarizerUnavailableError,
    digest_chunk_settings,
    pack_digest_chunks,
)
from .summarizer_resolution import (
    LLM_DIGESTS_ONLY,
    _is_llm_summarizer,
    _run_with_failover,  # noqa: F401 - code outside this package reads it from here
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
    # Model calls of one digest run (one call for each chunk). 0 = no limit. See digest_batch.py.
    "consolidationMaxChunksPerRun": 12,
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
    # Later chances of a dead job. See dead_revive.py.
    "consolidationDeadReviveMax": 5,
    "consolidationDeadReviveBackoffSec": 3600.0,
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
_FACT_BASE_IMPORTANCE = FACT_BASE_IMPORTANCE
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


def _estimate_extraction_cost_usd(texts: list[str]) -> float:
    """The estimate of one fact or procedure call over the digest *texts*."""
    return _estimate_digest_cost_usd([{"content": text} for text in texts], chunks=1)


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


async def _known_facts_for_digest(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    turns: list[dict[str, Any]],
    project: str | None,
    session_id: str | None,
    prompt: PromptFacts | None = None,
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

    An early call passes *prompt*, which then keeps the query and the result for the later check,
    and whether the lookup answered.
    """
    if (k := _digest_known_facts_k()) <= 0 or not session_id:
        if prompt is not None:
            prompt.answered = True
        return [], []
    model = current_embedder_model()
    try:
        # Before the embedding call: a session with no fact of its own needs none.
        async with sm() as session:
            if not await facts_of_session(session, user_id, project, session_id):
                if prompt is not None:
                    prompt.answered = True
                return [], []
        if model is None:
            return [], []
        query = " ".join(str(t.get("content") or "") for t in turns)[:_KNOWN_FACTS_QUERY_CHARS]
        vecs = await embed_documents_off_loop(
            get_embedder(), [query], log_prefix="consolidation:known_facts"
        )
        if not vecs or vecs[0] is None:
            return [], []
        if prompt is not None:
            prompt.vector, prompt.model = vecs[0], model
        facts, shown = await ranked_facts(
            sm,
            user_id=user_id,
            session_id=session_id,
            project=project,
            vector=vecs[0],
            model=model,
            limit=k,
        )
    except Exception as exc:  # noqa: BLE001 — fail open: no block, digest unchanged
        logger.warn(
            f"[MemoryConsolidation] known-facts lookup failed: {scrub_secrets_text(str(exc))}"
        )
        return [], []
    if prompt is not None:
        prompt.facts, prompt.shown, prompt.answered = facts, shown, True
    return [text for _, text in facts], shown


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
    # True when turns of the session stay for a later run, so the job goes back to the queue.
    remainder: bool = False
    # ``Run.failed_next`` of ``project_run``.
    failed_next: bool | None = None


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
    prompt: PromptFacts


@dataclass(frozen=True, slots=True)
class _DigestPrefetch:
    task: asyncio.Task[_DigestResult | None]
    relay: _ProgressRelay
    meter: SpendMeter
    results: EarlyResults
    prompt: PromptFacts


def _start_digest_prefetch(
    item: _Runnable,
    limiter: RateLimiter,
    slots: asyncio.Semaphore,
    sm: async_sessionmaker[AsyncSession],
    results: EarlyResults,
) -> _DigestPrefetch:
    """Start the failover digest call of *item* ahead of its job. It reads the known facts of
    its session first, so ``_digest_and_store`` reads them again before it stores the result.

    The task takes one of the batch-wide *slots* around the read and the call only, so starting a
    prefetch never blocks the caller.

    It reads the memory gate before it reads the facts, and again right before each send. A gate
    that is off or unreadable raises ``MemoryGateDiscard``. A lookup with no answer ends the task
    with None, and the job of *item* makes its own call.

    The prefetch owns a spend meter from its start, and the job of *item* uses it as its own
    meter. So the call is charged like the call of a sequential job, also when it fails or when
    no job uses it."""
    promotable, _ = _split_promotable(item.turns)
    relay = _ProgressRelay()
    meter = SpendMeter()
    prompt = PromptFacts()

    async def _run() -> _DigestResult | None:
        user_id, project = item.job["userId"], item.project
        async with slots:
            with spend_meter_scope(meter):
                try:
                    await require_memory_still_on(sm, user_id, project)
                    known_facts, _ = await _known_facts_for_digest(
                        sm,
                        user_id=user_id,
                        turns=promotable,
                        project=project,
                        session_id=item.job["sessionId"],
                        prompt=prompt,
                    )
                    # A call without the facts of its session would be dropped and paid.
                    if not prompt.answered:
                        return None

                    async def _digest_call(s: Summarizer) -> dict[str, Any]:
                        await limiter.acquire()
                        # The waits for a slot and for the limiter can be long.
                        await require_memory_still_on(sm, user_id, project)
                        prompt.sent = True
                        return await s.digest_session(
                            promotable, known_facts=known_facts, progress=relay
                        )

                    digest, served = await _run_with_failover_served(
                        item.candidates, "digest", _digest_call
                    )
                except MemoryGateDiscard:
                    # With no call sent, the job owes no charge, also not the estimate.
                    meter.settled = not prompt.sent
                    raise
        return _DigestResult(digest, served, prompt)

    return _DigestPrefetch(asyncio.create_task(_run()), relay, meter, results, prompt)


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
    """ONE reduce pass over *summaries* -> the scrubbed roll-up text, or "" when it could not run.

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
    return scrub_derived_text(str(text or ""))


async def _rollup_row(
    *,
    user_id: str,
    session_id: str,
    project: str | None,
    text: str,
    event_ts: str,
    stamp: str,
    importance: float | None,
) -> dict[str, Any]:
    """The row of the synthesis roll-up, with its embedding. It has no ``sourceIds`` yet.

    It makes the embedding call, so call it before the write transaction opens.
    """
    vector = (
        await embed_documents_off_loop(get_embedder(), [text], log_prefix="consolidation:synthesis")
    )[0]
    return {
        "sessionContentId": None,
        "userId": user_id,
        "sessionId": session_id,
        "ts": event_ts,
        "role": "summary",
        "content": text,
        "embedding": vector,
        "embeddingModel": current_embedder_model(),
        "importance": importance,
        "concepts": extract_concepts(text),
        "enrichedAt": stamp,
        "tier": "episodic",
        "project": project,
        # Consumed at creation, like every digest this pipeline writes — the legacy
        # digest-mining stages must not re-mine a row whose knowledge was already
        # extracted at full fidelity from the windows behind it.
        "consolidatedAt": stamp,
    }


async def _store_rollup(
    sm: async_sessionmaker[AsyncSession],
    *,
    session: AsyncSession,
    row: dict[str, Any],
    superseded: list[int],
) -> None:
    """Insert the synthesis roll-up *row* and RETIRE the window digests it consumed.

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

    rollup_id = await _insert_derived_row(
        sm,
        # The DIGEST rows this rolled up, not their turns: lineage points one hop back,
        # exactly as a semantic fact's sourceIds point at the digest that produced it.
        {**row, "sourceIds": superseded},
        session=session,
    )
    if rollup_id is None:
        raise RuntimeError("synthesis roll-up insert failed")
    for memory_id in superseded:
        await supersede_memory(
            session,
            memory_id=memory_id,
            user_id=row["userId"],
            new_id=rollup_id,
            tvalid_end=row["ts"],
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
    remainder: bool = False,
    failed_next: bool | None = None,
) -> tuple[int, str] | None:
    """Digest one claimed session and store the results, then mark the job done.

    Preserves the per-session semantics exactly: ONE structured digest ->
    one episodic ``role='summary'`` row (consumed at creation) -> best-effort
    facts/procedures/graph ingestion -> promote the source turns working->episodic.
    RAISES on any digest/insert failure so the caller records a retryable job failure
    (backoff); a successful run ends by completing the job. The final promotion UPDATE
    is chunked in *promote_chunk_size*-sized slices regardless of session size.

    Order: every model call and every embedding call runs first, with no transaction open. That
    is the digest call, the synthesis call, the two embeddings of the digest and the roll-up, and
    the plans of the facts and the procedures with their adjudicator calls (`plan_tiers`). One
    short transaction then writes the result.

    Atomicity: the digest insert, its derived facts/procedures/graph, the turn promotion, and the
    job completion — all share ONE session and commit exactly ONCE, at the very end. A failure
    anywhere in that span rolls back the entire attempt, so a retry always starts from
    true-zero: no orphaned digest row left behind by a later step (e.g. ``promote_and_stamp``)
    that failed after the digest had already committed on its own. So a facts, procedures or
    graph failure aborts the whole digest attempt. Keeping one attempt all-or-nothing was the
    priority. A SAVEPOINT-based refinement (``session.begin_nested()`` around each extraction
    write) was considered and deliberately deferred to keep the blast radius bounded.

    Other writers can change the store during the calls. So the transaction checks again what
    the plans depend on. A fold builds on the current values of its row, and a retirement leaves
    a row that another writer closed. After the inserts it checks the consent of the user and of
    the project (``require_memory_on``), then that no source and no target is gone.

    The transaction's very first statement raises this attempt's ``statement_timeout`` from the
    memory-pool listener's 5s default to *statement_timeout_ms* via
    ``_apply_worker_statement_timeout``, so a legitimately slow digest/promote/ingest span is not
    Postgres-cancelled mid-transaction and misclassified as a bare connection loss (see
    ``is_statement_timeout``). The short sessions that read for the plans do the same.

    *progress* (when the caller supplies one — the worker always does) is reported
    after each slow call and at each step of the write, plus once per map-phase chunk inside the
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

    With *remainder* the job goes back to the queue in the same transaction, for the later turns.
    *failed_next* goes to ``consolidation_jobs.complete``.

    *prefetched* (the ordered lookahead of ``_process_user_group``) is a digest call that
    already started for this job. The function awaits it in place of the known-facts read and the
    failover call, so a failure of that call surfaces here and takes the failure path of a
    sequential call. A cancel of this function cancels the awaited call too.

    The known facts of such a call can be old. So the function reads them again before the later
    paid calls, and again in the write transaction before the first insert. The second read
    decides the store. It raises ``StaleDigest``, and nothing is stored.
    """
    user_id, session_id, job_id = job["userId"], job["sessionId"], job["id"]
    from ..repositories import consolidation_jobs  # noqa: PLC0415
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

    async def _require_same_facts(session: AsyncSession | None = None) -> None:
        """Raise ``StaleDigest`` when the prompt of the early call is not the prompt of now."""
        if early is not None:
            await require_same_facts(
                sm,
                early,
                user_id=user_id,
                session_id=session_id,
                project=project,
                limit=_digest_known_facts_k(),
                model=current_embedder_model(),
                session=session,
            )

    digest: dict[str, Any] = {}
    shown: list[Mapping[Any, Any]] = []
    early: PromptFacts | None = None
    if promotable:
        ready: _DigestResult | None = None
        if prefetched is not None:
            prefetched.relay.bind(_step)
            ready = await prefetched.task
        if ready is None:
            known_facts, shown = await _known_facts_for_digest(
                sm, user_id=user_id, turns=promotable, project=project, session_id=session_id
            )

            async def _digest_call(s: Summarizer) -> dict[str, Any]:
                if limiter is not None:
                    await limiter.acquire()
                return await s.digest_session(promotable, known_facts=known_facts, progress=_step)

            digest, served = await _run_with_failover_served(candidates, "digest", _digest_call)
        else:
            digest, served, early = ready.digest, ready.served, ready.prompt
            shown = early.shown
        if (meter := current_spend_meter()) is not None:
            meter.served_llm = _is_llm_summarizer(served)
    # Before the synthesis and adjudicator calls, so a result that will be dropped pays no more.
    await _require_same_facts()
    promotable = covered_turns(promotable, digest)
    stamp = now_iso()
    turn_ids = [t["id"] for t in promotable]
    digest_text = str(digest.get("summary") or "").strip()
    if digest.get("title"):
        digest_text = f"{digest['title']}: {digest_text}" if digest_text else digest["title"]
    digest_text = scrub_derived_text(digest_text)
    importances = [t["importance"] for t in promotable if t.get("importance") is not None]
    digest_importance = (sum(importances) / len(importances)) if importances else None

    # The synthesis reduce step, resolved BEFORE the transaction opens for the same reason the
    # digest call above is (never hold a pooled connection idle across an LLM call).
    prior = (
        await get_standing_session_digests(
            sm, user_id=user_id, session_id=session_id, project=project
        )
        if synthesis_candidates
        else []
    )
    summaries = [
        (str(p["ts"]), t) for p in prior if (t := scrub_derived_text(str(p["content"] or "")))
    ]
    if digest_text:
        summaries.append((str(promotable[-1]["ts"]), digest_text))
    # A retry digests turns that are older than the earlier digests of the session.
    summaries.sort(key=lambda summary: summary[0])
    rollup_text = ""
    if synthesis_candidates and len(summaries) >= 2:
        await require_memory_still_on(sm, user_id, project)
        rollup_text = await _synthesize(
            sm,
            synthesis_candidates,
            summaries,
            user_id=user_id,
            bucket_day=bucket_day,
            limiter=limiter,
        )
        await _step("synthesis_call")
    if digest_text or rollup_text:
        # The user can withdraw during a call. No later call may send stored text then.
        await require_memory_still_on(sm, user_id, project)

    digest_row: dict[str, Any] | None = None
    plans: list[IngestPlan] = []
    if digest_text:
        # Event time of everything distilled from this episode: the episode ends at
        # its last turn. NOT `stamp` — `ts` is a when-it-happened coordinate, not a
        # when-we-processed-it one (recall's temporal window and injection read it so).
        event_ts = promotable[-1]["ts"]
        vector = (
            await embed_documents_off_loop(
                get_embedder(), [digest_text], log_prefix="consolidation:digest"
            )
        )[0]
        digest_row = {
            "sessionContentId": None,
            "userId": user_id,
            "sessionId": session_id,
            "ts": event_ts,
            "role": "summary",
            "content": digest_text,
            "embedding": vector,
            # Read now. The plan calls below can outlast a change of the model.
            "embeddingModel": current_embedder_model(),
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
        }
        await _step("digest_embedding")
        # Derived knowledge from the same extraction — each best-effort, and each first
        # filtered by the structural quality gate. Decisions ride the same
        # gate: they become durable semantic rows too, so a truncated or list-shaped one
        # is exactly as permanent as a malformed fact.
        gate_on = fact_quality_gate_enabled()
        facts = [
            {**fact, "text": text}
            for fact in (
                [
                    {"text": d, "type": "decision", "confidence": _DECISION_CONFIDENCE}
                    for d in digest.get("key_decisions") or []
                ]
                + list(digest.get("facts") or [])
            )
            if (text := scrub_derived_text(str(fact.get("text") or "")))
            and _keep_claim(text, gate_on=gate_on)
        ]
        procedures = [
            text
            for p in digest.get("procedures") or []
            if (text := scrub_derived_text(str(p or ""))) and _keep_claim(text, gate_on=gate_on)
        ]
        plans = await plan_tiers(
            sm,
            facts=facts,
            procedures=procedures,
            progress=_step,
            user_id=user_id,
            event_ts=event_ts,
            project=project,
            source_session_id=session_id,
            statement_timeout_ms=statement_timeout_ms,
            hooks=_plan_hooks(),
        )
    rollup_row: dict[str, Any] | None = None
    if rollup_text:
        rollup_row = await _rollup_row(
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
        )
        await _step("synthesis_embedding")

    sources = [{**r, "sessionId": session_id} for r in (*turns, *(prior if rollup_text else ()))]
    digest_id: int | None = None
    async with sm() as session:
        await _apply_worker_statement_timeout(session, statement_timeout_ms)
        if early is not None:
            # The locks of the two checks come first. The read is before the first insert, so it
            # holds no row of this digest. A correction that commits after it is the case of the
            # sequential run, which reads the facts before its call.
            await require_memory_on(session, user_id, project)
            await require_sources(session, user_id, sources)
            await _require_same_facts(session)
        if digest_row is not None:
            digest_id = await _insert_derived_row(sm, digest_row, session=session)
            if digest_id is None:
                # A transient DB failure — raise so the job retries with backoff (turns
                # stay working+unstamped until a later attempt succeeds).
                raise RuntimeError("digest insert failed")
            await _step("digest_row")
            for plan in plans:
                await apply_ingest_plan(sm, plan, source_ids=[digest_id], session=session)
                await _step(f"{plan.role}s")
        if rollup_row is not None:
            await _store_rollup(
                sm,
                session=session,
                row=rollup_row,
                superseded=[int(p["id"]) for p in prior]
                + ([digest_id] if digest_id is not None else []),
            )
            await _step("synthesis")
        # The user can withdraw and an erase can commit during the calls above. No slow call
        # follows these checks, and an erase then waits for the commit.
        await require_memory_on(session, user_id, project)
        await require_sources(session, user_id, sources, shown=shown)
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
        await consolidation_jobs.complete(
            sm,
            job_id,
            project=project,
            session=session,
            remainder=remainder,
            failed_next=failed_next,
        )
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

    await revive_due_jobs(sm, cfg, now=now)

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
    triggers: RunTriggers,
    synthesis_on: bool,
) -> tuple[list[_Runnable], dict[str, dict[str, Any]]]:
    """Admission pass (serial): gate, budget, and summarizer admission for each claimed job."""
    from ..repositories import consolidation_jobs, digest_spend  # noqa: PLC0415

    spend_cap = float(cfg["dailyDigestSpendCapUsd"])
    gate_defer_sec = float(cfg["consolidationGateDeferSec"])
    gate_defer_max_sec = float(cfg["consolidationGateDeferMaxSec"])
    fault_alert_threshold = int(cfg["consolidationFaultDeferAlertThreshold"])
    max_chunks = max_chunks_per_run(cfg)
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
        job_id, user_id = job["id"], job["userId"]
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
            planned = await plan_job_run(
                sm, job, max_chunks=max_chunks, gate_cache=gate_cache, triggers=triggers
            )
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
        if planned is None:
            await consolidation_jobs.complete(sm, job_id)
            continue
        if isinstance(planned, Wait):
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
                sm, job_id, reason=planned.reason, defer_sec=gate_defer_sec, project=planned.project
            )
            continue
        project, turns, bounded, remainder, failed_next = planned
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
        read = _split_promotable(turns)[0]
        has_llm = bool(read) and any(_is_llm_summarizer(c) for c in candidates)
        est = (
            _estimate_digest_cost_usd(read, chunks=len(pack_digest_chunks(read)))
            if has_llm
            else 0.0
        )
        if has_llm:
            reserved[user_id] = reserved.get(user_id, 0.0) + est
        synthesis: list[Summarizer] | None = None
        # The roll-up belongs to the run that ends the project in this session.
        if synthesis_on and not bounded and turns[-1]["ts"] < triggers.idle_cutoff_iso:
            synthesis = await resolve_summarizer_for_user(sm, user_id, "synthesis") or None
        runnable.append(
            _Runnable(
                job, turns, project, candidates, has_llm, est, synthesis, remainder, failed_next
            )
        )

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
        revive_backoff_sec=effective_revive_backoff_sec(cfg),
    )
    logger.warn(
        f"[MemoryConsolidation] session digest failed "
        f"(session_id={job['sessionId']}): {error_type}"
    )
    if not dead:
        return
    if (notice := dead_letter_notice(job, revive_max=effective_revive_max(cfg))) is None:
        return
    dedupe_key, outlook = notice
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
                f"to the dead-letter queue. {outlook}"
            ),
            link="#/settings/global/memory?section=dead-letter",
            metadata={
                "project": project,
                "sessionId": job["sessionId"],
                "lastError": error_type,
            },
            dedupe_key=dedupe_key,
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

    job, turns, project, candidates, has_llm, est, synthesis_candidates, remainder, failed_next = (
        item
    )
    gate_defer_sec = float(cfg["consolidationGateDeferSec"])
    gate_defer_max_sec = float(cfg["consolidationGateDeferMaxSec"])
    fault_alert_threshold = int(cfg["consolidationFaultDeferAlertThreshold"])
    meter = SpendMeter() if prefetched is None else prefetched.meter
    # The early call whose result is not yet in the tally of the batch.
    uncounted = prefetched

    def _count_early(dropped: str | None = None) -> None:
        """Add the result of the early call to the tally, one time: used, or *dropped* with its
        reason. A call that was not sent has no result."""
        nonlocal uncounted
        if uncounted is not None and uncounted.prompt.sent:
            if dropped is None:
                uncounted.results.used += 1
            else:
                uncounted.results.dropped[dropped] += 1
        uncounted = None

    async def _charge_digest() -> None:
        """Add the cost of the digest of *meter* to the daily spend, one time."""
        # A digest without an LLM candidate can still hold the attempts of a failed synthesis.
        if not meter.settled and (has_llm or meter.attempts):
            llm_served = has_llm if meter.served_llm is None else meter.served_llm
            await _add_digest_spend(
                sm,
                meter,
                user_id=job["userId"],
                bucket_day=bucket_day,
                cost_usd=meter.charge(est, llm_served=llm_served),
            )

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
            _count_early("consent_discard")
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
        measurement: tuple[int, str] | None = None
        capped = False

        async def _store() -> tuple[int, str] | None:
            with spend_meter_scope(meter):
                return await _digest_and_store(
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
                    remainder=remainder,
                    failed_next=failed_next,
                )

        try:
            try:
                # Both limits also bound the second call of a dropped early result.
                async with ceiling_cm, stall_cm:
                    await progress.start("start")
                    try:
                        measurement = await _store()
                        _count_early()
                    except StaleDigest as stale:
                        _count_early(stale.reason)
                        await _charge_digest()
                        await progress.report("early_digest_dropped")
                        if await may_call_again(
                            sm,
                            user_id=job["userId"],
                            session_id=job["sessionId"],
                            project=project,
                            turns=turns,
                            bucket_day=bucket_day,
                            spend_cap=float(cfg["dailyDigestSpendCapUsd"]),
                        ):
                            # The second call reads the facts itself, so it cannot be dropped.
                            meter, prefetched = SpendMeter(), None
                            measurement = await _store()
                        else:
                            capped = True
            except (MemoryGateDiscard, SourceErasedError) as exc:
                erased = isinstance(exc, SourceErasedError)
                _count_early("source_erased" if erased else "consent_discard")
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

        try:
            await _charge_digest()
        except asyncio.CancelledError:
            # A discarded digest and a job at the cap still hold their claim. A stored digest left
            # it, and another worker can hold the job now.
            if discarded is not None or capped:
                with contextlib.suppress(Exception):
                    await consolidation_jobs.release(sm, job["id"], reason="cancelled")
            raise
        if capped:
            await consolidation_jobs.release(
                sm, job["id"], reason="budget_cap", defer_sec=_seconds_until_next_utc_day()
            )
            return False
        if isinstance(discarded, SourceErasedError):
            logger.info(
                f"[MemoryConsolidation] digest discarded, a source was erased "
                f"(session_id={job['sessionId']})"
            )
            await consolidation_jobs.release(sm, job["id"], reason="cancelled")
            return False
        if discarded is not None and discarded.project_off:
            await consolidation_jobs.release(
                sm, job["id"], reason="gate_off", defer_sec=gate_defer_sec, project=project
            )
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
    results: EarlyResults,
) -> list[bool]:
    """Apply the jobs of one user strictly in claim order, with their digest calls overlapped.

    The call of the job that is applied and the calls of the next ``lookahead - 1`` jobs may run
    together. The job in front runs its own call inline, under the semaphore, unless an earlier
    window already started it. The calls ahead hold no semaphore slot. Each one holds a database
    session for its known-facts read only. They share the batch-wide *prefetch_slots*. Each store
    step runs only after the store step of the previous job. A call ahead whose known facts
    changed is dropped and made again, so the stored result equals the sequential run.

    Before each prefetch the group reads the memory gate of its user again, because a prefetch
    sends the transcript to the provider ahead of the check of its own job. The latch closes, and
    no prefetch starts for the rest of the group, when that read says off or fails, when a
    prefetch raises, or when a job returns False. Calls already in flight finish, and every later
    job runs its own call inline like a sequential job.
    """
    prefetches: dict[int, _DigestPrefetch] = {}
    closed = False

    def _note_outcome(task: asyncio.Task[_DigestResult | None]) -> None:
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
        prefetch = _start_digest_prefetch(item, limiter, prefetch_slots, sm, results)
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

    With ``consolidationLookahead`` above 1 and a user that holds 2 or more jobs, the users run
    as concurrent groups and each group applies its jobs in order (``_process_user_group``).
    Every other batch takes the unchanged path below."""
    semaphore = asyncio.Semaphore(max(1, int(cfg["consolidationMaxConcurrency"])))
    limiter = limiter_for(_digest_rate_limit(cfg))
    lookahead = _lookahead_for(cfg)
    groups = _user_groups(runnable)
    if lookahead > 1 and len(groups) < len(runnable):
        # Every job after the first of a group is itself a prefetch, so one user needs
        # `lookahead` slots to keep `lookahead` calls in flight.
        prefetch_slots = asyncio.Semaphore(lookahead)
        results = EarlyResults()
        try:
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
                        results=results,
                    )
                    for group in groups
                )
            )
        finally:
            results.log()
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
        triggers=RunTriggers(cutoff_iso, chunk_turns, window_chars),
        synthesis_on=synthesis_on,
    )
    if fault_alerts:
        await _emit_consolidation_fault_alerts(sm, fault_alerts, bucket_day=bucket_day)
    if not runnable:
        return 0

    return await _execute_consolidation_batch(sm, runnable, cfg=cfg, bucket_day=bucket_day)


def _plan_hooks() -> PlanHooks:
    """The collaborators of a plan from the globals of this module at call time, so that a test
    that patches one of those names reaches every plan."""
    return PlanHooks(
        embed=embed_documents_off_loop,
        get_embedder=get_embedder,
        current_model=current_embedder_model,
        verbatim_match=_verbatim_match,
        adjudicate=adjudicate,
        now_iso=now_iso,
    )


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
    source_session_id: str | None = None,
    origin_class: str | None = None,
    row_extra: dict[str, Any] | None = None,
) -> int:
    """Fold-or-store typed durable claims; return rows changed.

    *event_ts* is the event-time coordinate of the source material these claims were
    distilled from (the LATEST, when several sources merge) — it becomes each new row's
    ``ts``. *tier*/*role*/*importance* select the durable tier: the defaults are the semantic
    fact tier, and `procedure_ingest_kwargs` gives the procedural ones so both tiers share this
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
    offered as a candidate to two claims in one batch is retired at most once.

    All claim texts are embedded in ONE batched call, candidate retrieval is
    the indexed pgvector query rather than an O(n) Python scan, and every surviving row is
    written by one bulk `insert_memories` + `insert_concepts` pair at end of batch. The
    degraded no-embedder path (no model yet, or this claim's embed failed)
    contributes no candidates, so it stores the claim unchanged.

    No transaction is open during the embedding call or the adjudicator call. Every write
    commits on its own, and a failure is logged and swallowed (fail-open per user batch). A
    failure while planning writes nothing and returns 0. A failure while applying returns the
    planned count. A caller that needs one transaction with other writes calls `plan_tiers`
    before it opens the transaction, and `apply_ingest_plan` inside it.

    *source_session_id* names the session the claims were distilled from, or None when they
    come from several. It only labels a batch for a registered ``dedup_labels`` hook, which
    runs only when `apply_ingest_plan` gets a session.
    """
    plan: IngestPlan | None = None
    try:
        plan = await plan_ingest(
            sm,
            user_id=user_id,
            facts=facts,
            event_ts=event_ts,
            project=project,
            tier=tier,
            role=role,
            importance=importance,
            source_session_id=source_session_id,
            origin_class=origin_class,
            row_extra=row_extra,
            hooks=_plan_hooks(),
        )
        return await apply_ingest_plan(sm, plan, source_ids=source_ids)
    except Exception as exc:  # noqa: BLE001
        logger.warn(
            f"[MemoryConsolidation] fact ingestion failed: {scrub_secrets_text(str(exc))}",
            exc_info=True,
        )
    return plan.changed if plan is not None else 0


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
            if not (name := scrub_derived_text(str(entity.get("name") or ""))):
                continue
            kind = scrub_for_storage(str(entity.get("type") or "concept"))
            ids = await upsert_entities(
                s,
                user_id=user_id,
                names=[name],
                ts_iso=ts_iso,
                entity_type="concept" if REDACTED in kind else kind,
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
            source_id, target_id = (
                name_to_id.get(normalize_entity(scrub_derived_text(str(relation.get(end) or ""))))
                for end in ("source", "target")
            )
            if source_id is None or target_id is None or source_id == target_id:
                continue
            kind = scrub_for_storage(str(relation.get("type") or "related_to"))
            await upsert_relation(
                s,
                user_id=user_id,
                source_entity_id=source_id,
                target_entity_id=target_id,
                relation_type="related_to" if REDACTED in kind else kind[:40],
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
    paid: set[int] | None = None,
) -> int:
    """Extract semantic facts from *digests* (grouped per user AND project); return facts
    inserted + reinforced. Does NOT stamp the digests — the tick does, once, after
    the procedural stage has mined the same batch.

    Grouping includes the project because the resulting `ingest_facts` call must be
    project-scoped: called without one, its candidate pool (and therefore every fold and
    every retirement) spanned EVERY project this user has, so one project's claim could
    retire another's — the same leak `get_semantic_facts`' project scope closed on the
    per-session path.

    Each group is planned first, with its `extract_facts`, embedding and adjudicator calls and no
    transaction. Its own short session then writes the plan and commits once — so a mid-group
    failure (any fold, or the final bulk write) rolls back that group's writes atomically while
    leaving sibling groups' already-committed work intact. The existing per-group `try/except`
    still isolates one group's failure from the rest.

    A group whose digests or fold targets changed during a model call stores nothing. So does a
    group whose user or project withdrew the consent. Its digest ids go to *retry*, so the caller
    leaves them for a later run. So do the ids of a group whose user is at a cap
    (``mining_spend``), which makes no call.

    Each group is charged one time for its extraction call (``mining_spend``). *paid* gets the
    digest ids of each group whose model call was paid and whose result is stored.
    """
    if not digests:
        return 0

    by_scope: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
    for digest in digests:
        if digest.get("tier") == "agent_reported" or digest.get("role") == "agent_reported":
            continue
        by_scope.setdefault((digest["userId"], digest.get("project")), []).append(digest)

    changed = 0
    for (user_id, project), scope_digests in by_scope.items():
        source_ids = [d["id"] for d in scope_digests]
        try:
            if await at_a_cap(sm, user_id, resolve_summarizer_for_user):
                if retry is not None:
                    retry.update(source_ids)
                continue
            candidates = await resolve_summarizer_for_user(sm, user_id, "facts")
            if not candidates:
                continue
            texts = [scrub_for_storage(d["content"]) for d in scope_digests]
            # Before the extract call and after it, because the user can withdraw during a call.
            await require_memory_still_on(sm, user_id, project)
            estimate = _estimate_extraction_cost_usd(texts)
            async with charged_group(sm, user_id=user_id, estimate=estimate) as meter:
                facts, served = await _run_with_failover_served(
                    candidates, "facts", lambda s: s.extract_facts(texts)
                )
                meter.served_llm = _is_llm_summarizer(served)
                await require_memory_still_on(sm, user_id, project)
                gate_on = fact_quality_gate_enabled()
                facts = [
                    f
                    for raw in facts
                    if (f := scrub_derived_text(raw)) and _keep_claim(f, gate_on=gate_on)
                ]
                if facts:
                    plans = await plan_tiers(
                        sm,
                        facts=[
                            {"text": fact, "type": "fact", "confidence": _FACT_BASE_CONFIDENCE}
                            for fact in facts
                        ],
                        procedures=[],
                        user_id=user_id,
                        event_ts=max(d["ts"] for d in scope_digests),
                        project=project,
                        hooks=_plan_hooks(),
                    )
                    async with sm() as session:
                        group_changed = sum(
                            [
                                await apply_ingest_plan(
                                    sm, plan, source_ids=source_ids, session=session
                                )
                                for plan in plans
                            ]
                        )
                        await require_memory_on(session, user_id, project)
                        await require_sources(session, user_id, scope_digests)
                        await require_targets(session, user_id)
                        await session.commit()
                    changed += group_changed
                if paid is not None and meter.served_llm:
                    paid.update(source_ids)
        except (MemoryGateDiscard, SourceErasedError) as exc:
            reason = "the consent is gone" if isinstance(exc, MemoryGateDiscard) else "a row changed"
            logger.info(f"[MemoryConsolidation] semantic stage discarded, {reason}")
            if retry is not None:
                retry.update(source_ids)
        except Exception as exc:  # noqa: BLE001
            logger.warn(
                f"[MemoryConsolidation] semantic stage failed for one user: {type(exc).__name__}"
            )
    return changed


async def consolidate_to_procedural(
    sm: async_sessionmaker[AsyncSession],
    digests: list[dict[str, Any]],
    *,
    retry: set[int] | None = None,
    paid: Collection[int] = (),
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

    A group whose user or project withdrew the consent stores nothing, and its digest ids go to
    *retry*.

    A group whose user is at a cap (``mining_spend``) makes no call, and its digest ids go to
    *retry*. A group with an id in *paid* had a paid fact call, so it makes its call also at a cap
    and with an unread spend. Else its digests would lose their procedures, or a later run would
    pay for their facts a second time. Each group is charged one time for its extraction call.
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
        digest_ids = [d["id"] for d in user_digests]
        try:
            paid_group = any(i in paid for i in digest_ids)
            if not paid_group and await at_a_cap(sm, user_id, resolve_summarizer_for_user):
                if retry is not None:
                    retry.update(digest_ids)
                continue
            candidates = await resolve_summarizer_for_user(
                sm, user_id, "procedures", respect_cap=not paid_group
            )
            if not candidates:
                continue
            texts = [scrub_for_storage(d["content"]) for d in user_digests]
            await require_memory_still_on(sm, user_id, project)
            estimate = _estimate_extraction_cost_usd(texts)
            async with charged_group(sm, user_id=user_id, estimate=estimate) as meter:
                procedures, served = await _run_with_failover_served(
                    candidates, "procedures", lambda s: s.extract_procedures(texts)
                )
                meter.served_llm = _is_llm_summarizer(served)
                await require_memory_still_on(sm, user_id, project)
                gate_on = fact_quality_gate_enabled()
                procedures = [
                    p
                    for raw in procedures
                    if (p := scrub_derived_text(raw)) and _keep_claim(p, gate_on=gate_on)
                ]
                # Several digests merge into one procedural row: take the latest event time.
                # `ts` is a fixed-width UTC now_iso() string, so lexicographic max is
                # chronological.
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
                    await require_memory_on(session, user_id, project)
                    await require_sources(session, user_id, user_digests)
                    await session.commit()
                inserted += group_inserted
        except MemoryGateDiscard:
            logger.info("[MemoryConsolidation] procedural stage discarded, the consent is gone")
            if retry is not None:
                retry.update(digest_ids)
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
    """True when a tick would find work: a job that a claim can take, a dead job that is due for a
    revive, a stale claim, a session that went idle, or a live session with a full window of turns.
    It reads five small queries and loads nothing, so a caller can skip the model and the rest of
    the tick when it is False."""
    from ..repositories import consolidation_jobs, consolidation_revive  # noqa: PLC0415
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
        or await consolidation_revive.has_revivable(
            sm, now=now_iso(), revive_max=effective_revive_max(cfg)
        )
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

    from ..repositories.session_memory import stamp_consolidated  # noqa: PLC0415

    consolidated = await consolidate_working_to_episodic(sm)
    _tick_count += 1
    every_n = effective_decay_every_n_ticks()
    if every_n > 0 and _tick_count % every_n == 0:
        await decay_derived_memories(sm)

    try:
        digests = await uncapped_digests(sm, limit=_DIGEST_BATCH)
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

    mined: list[int] = []
    # Both stages of one group before the next one, so that a user passes a cap by the calls of one
    # group at most.
    for group in by_group(digests):
        retry: set[int] = set()
        paid: set[int] = set()
        await consolidate_episodic_to_semantic(sm, group, retry=retry, paid=paid)
        # Neither stage consumes a digest of a skipped group, so a later run mines it again.
        group = [digest for digest in group if digest["id"] not in retry]
        await consolidate_to_procedural(sm, group, retry=retry, paid=paid)
        mined += [digest["id"] for digest in group if digest["id"] not in retry]

    try:
        async with sm() as session:
            await stamp_consolidated(
                session,
                memory_ids=mined,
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
