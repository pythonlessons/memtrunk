"""Background enrichment worker + retention sweep.

Turns captured turns in the capture inbox (`memory_capture_turn`, fed by the
gateway capture, the transcript importer and direct ingest) into embedded, concept-tagged
`session_memory` rows via the on-device model seam (embedder.py) and the
deterministic concept extractor (concepts.py). Mirrors
the gateway's session-content sweeper's worker lifecycle (module-level task,
start/stop, per-iteration exception isolation) — with an added periodic
retention sweep folded into the same tick.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

# Absolute on purpose: relatively importing the top-level metrics module from inside a
# memory/ subpackage can silently resolve to a memory-local `metrics`.
from ..shared.platform import metrics

from ..shared.platform.invalidation import (
    SESSION_CONTENT_DOMAIN,
    publish_invalidation,
    register_handler,
)
from ..shared.platform.locks import try_advisory_lock
from ..shared.platform.logs import logger
from ..shared.platform.periodic import (
    run_periodic,
    start_periodic,
    stop_periodic,
    touch_heartbeat,
)
from ..shared.platform.clock import now_iso
from ..shared.text_scrub import scrub_secrets_text
from ..clients.embedder_client import (
    Embedder,
    EmbedFailureKind,
    current_embedder_model,
    embed_documents_classified,
    get_embedder,
)
from ..repositories import capture_inbox, embed_worker_state, session_memory_archive
from ..repositories.erase_guard import (
    SourceErasedError,
    begin_write,
    require_sources,
    surviving,
    surviving_turns,
)
from ..shared.chunking import chunking_enabled, split_into_chunks
from ..shared.runtime_config import (
    MEMORY_RETENTION_DAYS_MAX,
    bool_setting,
    float_setting,
    get_settings,
    inactive_retention_days,
    int_setting,
    optional_int_setting,
    retention_action,
    server_settings,
)
from .concepts import extract_concepts

_task: asyncio.Task[None] | None = None
_tick_count = 0
_idle_tick_count = 0

# Early-tick nudge for the loop below. Set by _on_session_content_flush when the web process's
# post-commit session_content NOTIFY reaches this process's LISTEN connection, and consumed by
# run_periodic's bounded inter-tick wait. None wherever no enrichment worker runs, which is what
# makes the handler inert on a "web" replica.
_wake: asyncio.Event | None = None

# Floor the nudge may not shorten the inter-tick wait past. Anchored to the recorder's
# usageFlushMs debounce (2 s): one web replica cannot notify faster than that, but N replicas
# can, and with no floor a steady stream would run ticks back-to-back — precisely the extra
# embed concurrency that raises the 503 rate the AIMD controller reacts to by HALVING the batch.
_WAKE_MIN_GAP_SEC = 2.0

# Consecutive re-embed ticks that SELECTED stale rows and wrote none, plus the last
# embed error type seen — the only signal that separates a fail-open sweep grinding
# forever on a batch it can never embed from a converged corpus (both return 0).
_reembed_zero_progress_ticks = 0
_reembed_last_error: str | None = None

# Consecutive enrichment ticks whose row SELECTION raised — either lane — plus the last
# error type seen. The counter the other two below already had and this path did not, which
# is why a memory-pool statement_timeout here was silent: enrich_batch's selection-failure
# handler only warns and returns 0, and a return of 0 is indistinguishable from a drained
# backlog. A DEDICATED counter, never one of the two below: an enrichment-selection stall
# must not be masked by (or misattributed as) a re-embed or chunk-backfill one.
_enrich_selection_stall_ticks = 0
_enrich_selection_last_error: str | None = None

# Consecutive chunk-backfill ticks whose fetch_chunk_stale SELECTION raised, plus the
# last error type seen — a DEDICATED counter, never the re-embed one above, so a
# chunk-backfill stall is never misattributed as (or masked by) a re-embed stall.
# Simpler than the re-embed streak: per-row chunk embed/write failures inside
# _backfill_chunks are already isolated and skip just that row, so only the
# SELECTION query itself can stall the whole backfill.
_chunk_backfill_stall_ticks = 0
_chunk_backfill_last_error: str | None = None

_IMPORTANCE_LENGTH_SCALE = 200.0  # content length (chars) treated as "fully substantial"
_IMPORTANCE_USER_ROLE_BUMP = 0.15
_IMPORTANCE_QUESTION_BUMP = 0.10

# Cross-color advisory-lock key: both blue-green colors run this re-embed
# sweep; without a guard they double-embed the same newest-first stale page — worst right
# after a corpus-NULL re-type migration (whole corpus stale, embedder sidecar saturated).
# Distinct fixed key from the other samplers'. Reuses shared/platform/locks.try_advisory_lock.
_REEMBED_ADVISORY_LOCK_KEY = int.from_bytes(
    hashlib.blake2b(b"memory_reembed", digest_size=8).digest(), "big", signed=True
)

# Shared worker identity: embed_worker_state.workerName AND
# run_periodic's heartbeat label, so the persisted row correlates 1:1 with
# the gateway's worker-heartbeat supervision. The row key itself is owned by the
# repository, so this writer and the web-role reader can't drift apart.
_WORKER_NAME = embed_worker_state.ENRICHMENT_WORKER_NAME
# OOM-safety ceiling on the AIMD enrichment batch: the worst-case embed
# tensor width is this cap x embedder_max_seq_len (256) tokens. Clamps even a
# higher persisted memoryEnrichmentBatchSize down at runtime -- no DB edit
# needed to lower it. Live-tunable (it is the knob that bounds the
# drain rate, so an operator diagnosing a slow backlog must be able to move it),
# but still hard-clamped to _BATCH_HARD_CAP_MAX: raising it past that trades OOM
# risk for throughput on a capped sidecar, which no UI value may do silently.
_BATCH_HARD_CAP_MAX = 64
_BATCH_CLEAN_STREAK_TO_GROW = 3  # consecutive clean batches before an additive-increase step
_BATCH_GROWTH_DIVISOR = 8  # additive-increase step = ceiling // this (min 1)
_BATCH_STATE_WINDOW_SEC = 300  # rolling window span for ratePerMin (5 minutes)

# Live AIMD state shared by enrich_batch and reembed_batch's embed-request size.
# _batch_size None means "not yet loaded this process" — _current_batch_size() lazily
# seeds it from embed_worker_state (or the ceiling, for a fresh row) on first use, so a
# restart resumes at its last, possibly-degraded, size instead of immediately
# re-pressuring the embedder it just backed off from.
_batch_size: int | None = None
_batch_clean_streak = 0
_batch_consecutive_unavailable = 0
_batch_rows_embedded = 0
_batch_window_rows = 0
_batch_window_started_at: str | None = None
_batch_rate_per_min: float | None = None
_batch_last_failure_kind: str | None = None
_batch_last_failure_type: str | None = None
_batch_last_failure_at: str | None = None
_batch_last_ok_at: str | None = None


def _reset_batch_state_for_testing() -> None:
    """Test-only reset of the AIMD live-state globals — mirrors
    embedder_client.reset_models_for_testing()'s role for the embedder/reranker
    singletons, so no test's adaptive-batch-size state bleeds into the next."""
    global _batch_size, _batch_clean_streak, _batch_consecutive_unavailable
    global _batch_rows_embedded, _batch_window_rows, _batch_window_started_at
    global _batch_rate_per_min, _batch_last_failure_kind, _batch_last_failure_type
    global _batch_last_failure_at, _batch_last_ok_at
    _batch_size = None
    _batch_clean_streak = 0
    _batch_consecutive_unavailable = 0
    _batch_rows_embedded = 0
    _batch_window_rows = 0
    _batch_window_started_at = None
    _batch_rate_per_min = None
    _batch_last_failure_kind = None
    _batch_last_failure_type = None
    _batch_last_failure_at = None
    _batch_last_ok_at = None


def memory_enrichment_enabled() -> bool:
    """True when memory enrichment is on (default ON).

    Called before any enrichment/sweep work — fail-open to OFF (the
    conservative default) if settings cannot be read.
    """
    return bool_setting("memoryEnrichmentEnabled")


def backlog_drain_enabled() -> bool:
    """True only when an admin has opted into backlog-drain mode
    (default OFF) — the re-embed sweep then takes its page oldest-first instead
    of newest-first so a never-attempted tail converges.

    Re-read every tick (like every other memory server setting), so toggling it
    takes effect on the next sweep with no restart — which is the only mechanism
    that works: the setting is consumed by the jobs-role process,
    while the PUT that flips it is served by a web-role process that runs no
    sweep of its own. Fail-open to OFF, matching memory_enrichment_enabled.
    """
    return bool_setting("memoryEmbedBacklogDrain")


def effective_throttle_ms() -> int:
    """Duty-cycle pause between per-row embeds — merged "max" so the stricter
    (longer) pause wins regardless of source and a deploy-time floor can't be
    lowered from the UI.

    Public (mirrors effective_rerank_max_chars in retrieval/rerank.py): the
    settings view reports this same effective value next to the raw stored
    one, so it must resolve through one call site, not a duplicated
    int_setting(...) copy.
    """
    return int_setting(
        "memoryEnrichmentThrottleMs",
        env_default=get_settings().memory_enrichment_throttle_ms,
        lo=0,
        hi=10_000,
        merge="max",
    )


def effective_live_share_pct() -> int:
    """Percent of each enrichment batch RESERVED for the priority lane — rows belonging to
    a currently-live session; the remainder is guaranteed to the FIFO backlog.

    The reservation runs one way on purpose. The live lane may never exceed this share, so
    backfill cannot be starved by a busy hour; the backlog may exceed its own share freely,
    because a lane that finds fewer live rows than it reserved hands the slack straight back
    (its unused slots raise the backlog leg's limit in the same tick). hi=90 is the guard
    that keeps the guarantee non-empty at every storable value — 100 would let the lane take
    the whole batch, which is precisely the starvation this split exists to prevent.

    Optional, not plain int_setting: a stored 0 is the operator's real "turn the lane off and
    go back to pure FIFO", not "unset, fall back to the env default", which is exactly what
    int_setting's ``admin or env_default`` would make of it.
    """
    return optional_int_setting(
        "memoryEnrichmentLiveSharePct",
        env_default=get_settings().memory_enrichment_live_share_pct,
        lo=0,
        hi=90,
    )


def effective_min_content_chars() -> int:
    """Shortest captured turn still worth promoting into a memory; 0
    disables the gate entirely (no SQL predicate emitted at all).

    The default matches ``memory.observability.injection_signals._MIN_COMPARABLE_CHARS``
    (20) — the floor the attribution scorer already refuses to compare below. A memory
    under it is unusable BY CONSTRUCTION: it can never be attributed, yet it still occupies
    a recall slot, spends injected characters and an embedding, and lands in the label
    store's unscored bucket forever. Duplicated as a value rather than imported so
    ingestion/ takes no dependency on observability/.

    Optional, not plain int_setting: a stored 0 is the operator's real "keep every turn",
    not "unset, fall back to the env default".
    """
    return optional_int_setting(
        "memoryMinContentChars",
        env_default=get_settings().memory_min_content_chars,
        lo=0,
        hi=1_000,
    )


def effective_live_window_sec() -> int:
    """How recently a session must have captured a turn to count as LIVE for the priority
    lane — the cutoff handed to ``capture_inbox.recently_active_sessions``.

    Both bounds are derived, not preferences. lo=2 is the recorder's usageFlushMs debounce:
    below it a live session's just-captured turn has not been committed yet, so the lane
    would look for rows nobody has written and the knob would silently disable itself. hi=900
    keeps the cutoff inside the window that query was VERIFIED index-served over (an EXPLAIN
    against the deployed table plans ``ts >= :cutoff`` as an Index Scan for seconds-to-minutes
    windows and only degrades to a Seq Scan at a window of days) — an operator must not be
    able to reach the Seq Scan region from the UI, because a whole-table read here lands on
    the memory pool's 5,000 ms statement_timeout, on the worker's own hot path.
    """
    return int_setting(
        "memoryEnrichmentLiveWindowSec",
        env_default=get_settings().memory_enrichment_live_window_sec,
        lo=2,
        hi=900,
    )


def effective_reembed_stall_warn_ticks() -> int:
    """Consecutive zero-progress-tick threshold before a stall warning fires; 0 = never
    warn. Shared deliberately by both _note_reembed_stall and _note_chunk_backfill_stall
    because both gauge the same failure shape, so this is their one resolver —
    call it at each site rather than reading the Settings field directly, or an admin
    override reaches one stall counter and silently not the other.

    Optional, not plain int_setting: a stored 0 is the operator's real "silence the
    warning entirely," not "unset, fall back to the env default" — int_setting's `admin
    or env_default` would treat 0 as falsy and defer to env, undoing the operator's
    choice.
    """
    return optional_int_setting(
        "memoryReembedStallWarnTicks",
        env_default=get_settings().memory_reembed_stall_warn_ticks,
        lo=0,
        hi=1_000_000,
    )


def _effective_batch_hard_cap() -> int:
    """The OOM backstop on the AIMD batch: worst-case embed tensor width
    is this cap x the embedder's max sequence length.

    Operator-tunable (diagnosing a slow backlog and raising the
    drain rate must not require a redeploy), but _BATCH_HARD_CAP_MAX is the
    absolute guard that neither an admin value nor the env default may exceed,
    since raising it past that trades OOM risk for throughput on a capped
    sidecar."""
    return int_setting(
        "memoryEnrichmentBatchHardCap",
        env_default=get_settings().memory_enrichment_batch_hard_cap,
        lo=1,
        hi=_BATCH_HARD_CAP_MAX,
    )


def _effective_batch_ceiling() -> int:
    """Upper bound the AIMD batch size B may grow back to, clamped to the
    effective hard cap above. See runtime_config's module docstring for why this
    knob replaces its env default rather than merging with it."""
    return int_setting(
        "memoryEnrichmentBatchSize",
        env_default=get_settings().memory_enrichment_batch_size,
        lo=1,
        hi=_effective_batch_hard_cap(),
    )


async def _load_batch_state_once(sm: async_sessionmaker[AsyncSession]) -> None:
    """Seed the AIMD live-state globals from embed_worker_state on this
    process's first tick only (idempotent no-op once _batch_size is set) — so a
    restart resumes at the last persisted, possibly-degraded, batch size
    instead of jumping back to the ceiling and immediately re-pressuring an
    embedder it was just backing off from."""
    global _batch_size, _batch_clean_streak, _batch_consecutive_unavailable
    global _batch_rows_embedded, _batch_window_rows, _batch_window_started_at
    global _batch_rate_per_min, _batch_last_ok_at
    global _batch_last_failure_kind, _batch_last_failure_type, _batch_last_failure_at
    if _batch_size is not None:
        return
    ceiling = _effective_batch_ceiling()
    try:
        state = await embed_worker_state.get_state(sm, _WORKER_NAME)
    except Exception as exc:  # noqa: BLE001
        logger.warn(
            "[MemoryEnrichment] worker-state load failed, starting at ceiling: "
            f"{scrub_secrets_text(str(exc))}"
        )
        _batch_size = ceiling
        return
    if state is None:
        _batch_size = ceiling
        return
    _batch_size = min(state.batchSize, ceiling) if state.batchSize is not None else ceiling
    _batch_clean_streak = state.cleanStreak or 0
    _batch_consecutive_unavailable = state.consecutiveUnavailable or 0
    _batch_rows_embedded = state.rowsEmbedded or 0
    _batch_window_rows = state.windowRows or 0
    _batch_window_started_at = state.windowStartedAt
    _batch_rate_per_min = state.ratePerMin
    _batch_last_ok_at = state.lastOkAt
    _batch_last_failure_kind = state.lastFailureKind
    _batch_last_failure_type = state.lastFailureType
    _batch_last_failure_at = state.lastFailureAt


async def _current_batch_size(sm: async_sessionmaker[AsyncSession]) -> int:
    """The live AIMD batch size B — the selection ``limit`` for both
    enrich_batch's get_unenriched and reembed_batch's fetch_embedding_stale.
    Both feed a single unchunked /embed POST, so the selection limit IS the
    embed request size. Clamps down immediately when the ceiling has dropped
    (an admin lowering the limit takes effect the same tick); a raised ceiling
    does NOT jump B back up — growth only happens via the additive-increase
    path in _record_embed_outcome, so B always earns its way back up.
    """
    global _batch_size
    await _load_batch_state_once(sm)
    ceiling = _effective_batch_ceiling()
    size = ceiling if _batch_size is None else min(_batch_size, ceiling)
    _batch_size = size
    return size


def _record_embed_outcome(
    kind: EmbedFailureKind, error_type: str | None, *, shrink: bool = True
) -> None:
    """Apply one embed call's outcome to the AIMD batch size B and stamp
    the failure/success bookkeeping _persist_worker_state will upsert next.
    Precondition: _current_batch_size(sm) must already have run this tick
    (enrich_batch/reembed_batch both call it, for the selection limit, before
    their embed call) — so _batch_size is already seeded.

    - "unavailable" (transport/gateway-5xx/OOM-shaped): halve B
      (multiplicative decrease) — the batch itself may be too large for the
      embedder to survive. Resets the clean streak. With ``shrink=False`` (no embedder exists,
      so the batch size caused nothing) B stays and the failure is still recorded.
    - "rejected" (bad input): leave B unchanged — the failure is
      attributable to the input, not the batch size; halving would misattribute
      it. Still resets the clean streak (this batch was not clean).
    - "none" (clean): after _BATCH_CLEAN_STREAK_TO_GROW consecutive clean
      batches, grow B additively by ceiling // _BATCH_GROWTH_DIVISOR (min 1),
      clamped at the ceiling — earns its way back up slowly rather than
      snapping straight to a ceiling that may be what just OOM'd it.
    """
    global _batch_size, _batch_clean_streak, _batch_consecutive_unavailable
    global _batch_last_failure_kind, _batch_last_failure_type, _batch_last_failure_at
    global _batch_last_ok_at
    size = _batch_size or _effective_batch_ceiling()
    if kind == "unavailable":
        size = max(1, size // 2) if shrink else size
        _batch_clean_streak = 0
        _batch_consecutive_unavailable += 1
        _batch_last_failure_kind = kind
        _batch_last_failure_type = error_type
        _batch_last_failure_at = now_iso()
    elif kind == "rejected":
        _batch_clean_streak = 0
        _batch_last_failure_kind = kind
        _batch_last_failure_type = error_type
        _batch_last_failure_at = now_iso()
    else:
        _batch_clean_streak += 1
        _batch_consecutive_unavailable = 0
        _batch_last_ok_at = now_iso()
        if _batch_clean_streak >= _BATCH_CLEAN_STREAK_TO_GROW:
            ceiling = _effective_batch_ceiling()
            size = min(ceiling, size + max(1, ceiling // _BATCH_GROWTH_DIVISOR))
            _batch_clean_streak = 0
    _batch_size = size


async def _throttle_pause() -> None:
    """Duty-cycle pause between per-row embeds inside one batch (0 = off): caps the
    worker's share of a small host's only core so the proxy keeps serving while a
    backlog drains."""
    throttle_ms = effective_throttle_ms()
    if throttle_ms > 0:
        await asyncio.sleep(throttle_ms / 1000)


def _score_importance(row: dict[str, Any]) -> float:
    """Lightweight deterministic 0..1 importance heuristic.

    Longer content and a user-authored question score higher — a coarse, fast
    proxy for "worth recalling later" pending a learned signal.
    """
    content = row.get("content") or ""
    score = min(len(content) / _IMPORTANCE_LENGTH_SCALE, 1.0) * 0.75
    if row.get("role") == "user":
        score += _IMPORTANCE_USER_ROLE_BUMP
        if "?" in content:
            score += _IMPORTANCE_QUESTION_BUMP
    return min(score, 1.0)


async def _cascade_disabled_pairs(
    sm: async_sessionmaker[AsyncSession], *, min_content_chars: int = 0
) -> set[tuple[str, str]]:
    """The (userId, project) pairs in the unenriched backlog whose inject state resolves OFF
    through the ancestor cascade — the enrichment exclusions ``get_unenriched``'s
    exact-key anti-join cannot see, because a descendant of a disabled root has no row of
    its own.

    Resolved HERE rather than in the repository because the repository
    cannot express the cascade. One query per tick at most, and none at all in the common case:
    with no explicit-OFF key anywhere, nothing can resolve off (the root default is ON), so the
    backlog scan is skipped entirely. With one, the scan reads only the backlog of the users
    that own an explicit-OFF key, and only turns of at least *min_content_chars* (the floor the
    selection applies, so a turn it cannot select needs no exclusion).

    Fails CLOSED: an error propagates. A dropped exclusion would enrich the turns of a project the
    user switched off. The caller holds back the enrichment of the tick instead. A failure that
    repeats shows as a selection stall.
    """
    from ..repositories.session_memory import get_unenriched_project_pairs  # noqa: PLC0415
    from ..repositories.principals import get_inject_scopes_by_user  # noqa: PLC0415
    from ..shared.project_scope import inject_state_for_project  # noqa: PLC0415

    async with sm() as session:
        scopes = await get_inject_scopes_by_user(session)
    if not (off_users := {user_id for user_id, (_on, off) in scopes.items() if off}):
        return set()
    return {
        (user_id, project)
        for user_id, project in await get_unenriched_project_pairs(
            sm, user_ids=off_users, min_content_chars=min_content_chars
        )
        if not inject_state_for_project(project, *scopes[user_id])
    }


def _reset_enrich_selection_stall() -> None:
    """Zero the consecutive enrichment-SELECTION-failure streak: a tick where neither lane's
    query raised, whether or not either found rows (a drained backlog is success, not a
    stall)."""
    global _enrich_selection_stall_ticks, _enrich_selection_last_error
    _enrich_selection_stall_ticks = 0
    _enrich_selection_last_error = None


def _note_enrich_selection_stall(error_type: str) -> None:
    """Count one enrichment tick whose row SELECTION raised, and WARN once the run reaches
    ``memoryReembedStallWarnTicks`` (then on every further multiple, so a permanent stall
    neither spams nor goes quiet) — reusing that threshold rather than adding a fourth
    setting, on the same reading as _note_chunk_backfill_stall: all three gauge
    consecutive ticks a selection query has failed.

    Only the SELECTION is counted here. Everything after it is already isolated — an embed
    failure is classified and fed to the AIMD controller, a per-row error skips its row, and
    a write failure logs — so the selection is the one step whose failure silently returns 0
    for the whole batch."""
    global _enrich_selection_stall_ticks, _enrich_selection_last_error
    _enrich_selection_stall_ticks += 1
    _enrich_selection_last_error = error_type
    threshold = effective_reembed_stall_warn_ticks()
    if threshold > 0 and _enrich_selection_stall_ticks % threshold == 0:
        logger.warn(
            f"[MemoryEnrichment] enrichment failed to select rows for "
            f"{_enrich_selection_stall_ticks} consecutive tick(s); last error: "
            f"{_enrich_selection_last_error}"
        )


def _iso_seconds_ago(seconds: float) -> str:
    """The UTC instant *seconds* ago in the format of ``memory_capture_turn.ts``, so a string
    compare against that column orders by time."""
    return (datetime.now(UTC) - timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


async def _live_session_ids(sm: async_sessionmaker[AsyncSession]) -> list[str]:
    """Sessions that captured a turn within ``effective_live_window_sec()`` — the priority
    lane's input, and the jobs process's only view of who is talking right now (the web
    process's in-memory session state is invisible here, and this stack has no Redis).

    Fail-open to an empty list: with no live set the lane simply contributes nothing and the
    tick degrades to the pure-FIFO behaviour it had before the priority lane. The failure is still
    counted by the caller — a liveness read that raises every tick means the priority lane
    is permanently off, which must not look like "nobody is active"."""
    return await capture_inbox.recently_active_sessions(
        sm, cutoff_iso=_iso_seconds_ago(effective_live_window_sec())
    )


# Rows of a live session that never enrich (turns under the content floor) stay unenriched
# forever, so the lane read them again on every tick. Older rows wait for the backlog leg.
_LANE_ROW_LOOKBACK_SEC = 3600


async def _select_batch_rows(
    sm: async_sessionmaker[AsyncSession], *, batch: int
) -> list[dict[str, Any]] | None:
    """The tick's selection: the priority lane's rows first, then the FIFO backlog filling
    the rest of *batch*. None means the BACKLOG leg raised and there is nothing to enrich
    this tick (the lane alone is not enough to proceed — the backlog leg is the one that
    must keep draining). It also means the inject-cascade exclusions could not be resolved, and
    enrichment then waits: it never selects without them.

    Two queries unioned here rather than one query ordered by liveness, deliberately: a
    computed-boolean ``ORDER BY "sessionId" = ANY(:live) DESC, ts`` has an unindexable
    leading key, so Postgres would materialise and sort the entire unenriched candidate set
    with the LIMIT no longer short-circuiting — straight into the memory pool's 5,000 ms
    statement_timeout, on a path whose handler only warns and returns 0. Each leg keeps its
    own index instead (``ix_memory_capture_turn_sessionId`` for the lane) and Python does the
    union.

    The backlog leg is asked for the FULL batch, not for the lane's leftovers, and the union
    is trimmed afterwards. That keeps its query byte-identical to the pre-lane one — same
    limit, same plan — and it is also the only way the batch stays full: a live session's
    rows satisfy BOTH queries, so on an instance whose whole backlog belongs to the one
    active session a pre-subtracted limit would return nothing but duplicates and land half
    a batch. The de-duplication itself is not defensive for the same reason — without it
    such a row would be enriched twice in one batch.

    The trim is what enforces the reservation: the lane can contribute at most its own cap,
    so the backlog keeps at least ``batch - live_cap`` of the slots whenever it has that many
    distinct rows to offer, no matter how busy the live sessions are.
    """
    from ..repositories.session_memory import (  # noqa: PLC0415
        get_unenriched,
        get_unenriched_for_sessions,
    )

    min_content_chars = effective_min_content_chars()
    try:
        exclude_pairs = await _cascade_disabled_pairs(sm, min_content_chars=min_content_chars)
    except Exception as exc:  # noqa: BLE001 — enrichment waits a tick rather than drop an exclusion
        logger.warn(f"[MemoryEnrichment] inject-cascade resolution failed: {_brief(exc)}")
        _note_enrich_selection_stall(type(exc).__name__)
        return None
    live_rows: list[dict[str, Any]] = []
    stalled = False
    if live_cap := batch * effective_live_share_pct() // 100:
        try:
            live_rows = await get_unenriched_for_sessions(
                sm,
                session_ids=await _live_session_ids(sm),
                limit=live_cap,
                exclude_pairs=exclude_pairs,
                min_content_chars=min_content_chars,
                captured_since=_iso_seconds_ago(_LANE_ROW_LOOKBACK_SEC),
            )
        except Exception as exc:  # noqa: BLE001 — the backlog leg below still drains
            logger.warn(f"[MemoryEnrichment] live-lane fetch failed: {_brief(exc)}")
            _note_enrich_selection_stall(type(exc).__name__)
            stalled = True

    # The tick now issues TWO selection queries, and run_periodic stamps lastTickAt only at
    # tick START, so restamp between the legs. Without it the added query widens
    # the window in which the watchdog can judge a mid-flight tick stale and resurrect the
    # worker, and start_periodic CANCELS the running task when it does.
    touch_heartbeat(_WORKER_NAME)

    try:
        backlog_rows = await get_unenriched(
            sm, limit=batch, exclude_pairs=exclude_pairs, min_content_chars=min_content_chars
        )
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryEnrichment] fetch of unenriched rows failed: {_brief(exc)}")
        _note_enrich_selection_stall(type(exc).__name__)
        return None
    if not stalled:
        _reset_enrich_selection_stall()

    live_ids = {row["id"] for row in live_rows}
    return (live_rows + [row for row in backlog_rows if row["id"] not in live_ids])[:batch]


def _lost_insert_race(exc: Exception) -> bool:
    """True when the unique index on ``sessionContentId`` refused the write. Another process
    enriched the same turns first, and its rows are already stored."""
    return isinstance(exc, IntegrityError) and "sessionContentId" in str(getattr(exc, "orig", exc))


def _brief(exc: Exception) -> str:
    """The error without the SQL text and parameters that SQLAlchemy appends. The parameters carry
    turn text, and the message must stay one line for a hook that prints it to a terminal."""
    cause = getattr(exc, "orig", None) or exc
    return f"{type(cause).__name__}: {cause}"


async def enrich_batch(sm: async_sessionmaker[AsyncSession]) -> int:
    """Enrich up to `memory_enrichment_batch_size` unenriched capture-inbox rows
    into session_memory (+ memory_concept) rows; return the count enriched.

    Rows come from two legs — a live-session priority lane capped at
    ``effective_live_share_pct()`` of the batch, then the FIFO backlog for the rest (see
    :func:`_select_batch_rows`). Everything downstream of the selection is unchanged and
    lane-agnostic: one embed call for the whole batch, one write transaction.

    Fail-open at two levels: the batch's embed call degrades every row to a
    null embedding on failure (matching get_embedder()'s own None-on-failure
    contract — recall just degrades) rather than dropping any of them, while
    any other per-row error skips just that row. A batch-level DB-write failure
    is logged and returns 0 rather than propagating. Directly unit-testable —
    not just reachable through the background loop.
    """
    from ..repositories.session_memory import insert_concepts, insert_memories  # noqa: PLC0415
    from ..repositories.graph import link_mentions, upsert_entities  # noqa: PLC0415
    from ..shared.entities import extract_entity_mentions  # noqa: PLC0415

    rows = await _select_batch_rows(sm, batch=await _current_batch_size(sm))
    if not rows:
        return 0

    embedder = get_embedder()
    contents = [row["content"] or "" for row in rows]
    embeddings, kind, error_type = await embed_documents_classified(
        embedder, contents, log_prefix="MemoryEnrichment:enrich"
    )
    _record_embed_outcome(kind, error_type, shrink=embedder is not None)

    memory_rows: list[dict[str, Any]] = []
    for row, content, embedding in zip(rows, contents, embeddings, strict=True):
        try:
            if embedder is not None:
                await _throttle_pause()
            memory_rows.append(
                {
                    "sessionContentId": row["id"],
                    "userId": row["userId"],
                    "sessionId": row["sessionId"],
                    "ts": row["ts"],
                    "role": row["role"],
                    "content": content,
                    "embedding": embedding,
                    "importance": _score_importance(row),
                    "concepts": extract_concepts(content),
                    "enrichedAt": now_iso(),
                    # Raw turns enter as the short-term working buffer; the
                    # consolidation worker promotes them to 'episodic' once the
                    # session has gone idle.
                    "tier": "working",
                    "project": row.get("project"),
                    # Capture-time provenance, copied verbatim off the source row — the
                    # promotion precondition reads it here, never re-derives it.
                    "originClass": row.get("originClass"),
                    "sessionKind": row.get("sessionKind"),
                    "agentId": row.get("agentId"),
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.warn(f"[MemoryEnrichment] skipping unenrichable row id={row.get('id')}: {exc}")

    if not memory_rows:
        return 0

    try:
        async with sm() as session:
            turns = [(row["userId"], row["sessionContentId"]) for row in memory_rows]
            alive = await surviving_turns(session, turns)
            memory_rows = [row for row in memory_rows if row["sessionContentId"] in alive]
            if not memory_rows:
                return 0
            # auto-stamps embeddingModel with the embedder's reported identity
            ids = await insert_memories(
                session, memory_rows, current_model=current_embedder_model()
            )
            concept_rows = [
                {"memoryId": memory_id, "userId": mem_row["userId"], "concept": concept}
                for memory_id, mem_row in zip(ids, memory_rows, strict=True)
                for concept in mem_row["concepts"]
            ]
            if concept_rows:
                await insert_concepts(session, concept_rows)
            await session.commit()
    except Exception as exc:  # noqa: BLE001
        if _lost_insert_race(exc):
            logger.debug("[MemoryEnrichment] another process stored these turns first")
        else:
            logger.warn(f"[MemoryEnrichment] batch write failed: {_brief(exc)}")
        return 0

    # Deterministic entity mentions feed the memory graph, which exists
    # even with zero LLM involvement. This runs in its
    # OWN transaction, separate from the memories+concepts commit above: a
    # mention failure must never fail the enrichment batch — and now that it's
    # a separate transaction, it genuinely can't, because the batch is already
    # durably committed by the time this runs. Each row's graph work is further
    # isolated by its own savepoint, so one problematic row can't drag down its
    # siblings' entity/mention rows either.
    try:
        async with sm() as session:
            await begin_write(session)
            stored = [{**row, "id": i} for i, row in zip(ids, memory_rows, strict=True)]
            alive = set()
            for user_id in {row["userId"] for row in stored}:
                owned = [row for row in stored if row["userId"] == user_id]
                alive |= await surviving(session, user_id, owned)
            for memory_id, mem_row in zip(ids, memory_rows, strict=True):
                if memory_id not in alive:
                    continue
                names = extract_entity_mentions(mem_row["content"])
                if not names:
                    continue
                try:
                    async with session.begin_nested():
                        entity_ids = await upsert_entities(
                            session,
                            user_id=mem_row["userId"],
                            names=names,
                            ts_iso=mem_row["ts"],
                        )
                        await link_mentions(
                            session,
                            user_id=mem_row["userId"],
                            entity_ids=list(entity_ids.values()),
                            memory_id=memory_id,
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warn(
                        f"[MemoryEnrichment] entity-mention pass failed for "
                        f"memory id={memory_id}: {_brief(exc)}"
                    )
            await session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryEnrichment] entity-mention pass failed: {_brief(exc)}")

    return len(ids)


async def enrich_until_idle(
    sm: async_sessionmaker[AsyncSession],
    *,
    max_batches: int | None,
    max_seconds: float | None = None,
) -> int:
    """Enrich batches until the capture inbox has no turn left to enrich, *max_batches* batches
    ran (None: no cap) or *max_seconds* passed (None: no limit). Return the number of turns
    enriched.

    The time is checked before each batch, so a batch that started always finishes. A batch that
    enriches nothing ends the loop. That is an empty inbox, a failed write, or a sibling process
    that enriched the same turns first. The caller checks that enrichment is on."""
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    total = 0
    for _ in itertools.count() if max_batches is None else range(max_batches):
        if deadline is not None and time.monotonic() >= deadline:
            break
        if not (enriched := await enrich_batch(sm)):
            break
        total += enriched
    return total


def _reset_reembed_stall() -> None:
    """Zero the consecutive-zero-progress run: a tick that wrote at least one row, or
    one that selected nothing at all (a converged corpus is success, not a stall)."""
    global _reembed_zero_progress_ticks, _reembed_last_error
    _reembed_zero_progress_ticks = 0
    _reembed_last_error = None


def _note_reembed_stall(error_type: str | None, rows: list[dict[str, Any]] | None = None) -> None:
    """Count one zero-progress re-embed tick and WARN once the run reaches
    ``memory_reembed_stall_warn_ticks`` (then on every further multiple, so a
    permanent stall neither spams nor goes quiet). Without this the sweep's
    fail-open 0-returns are indistinguishable from a converged corpus and a batch
    that can never be embedded stalls the whole sweep silently.

    *rows* is the batch the tick selected; its id range goes in the warn so an operator
    can inspect the stuck rows directly. None when selection itself failed and there is
    no range to name. The span is taken as min..max rather than first..last because the
    page arrives newest-first or oldest-first depending on the backlog-drain gate."""
    global _reembed_zero_progress_ticks, _reembed_last_error
    _reembed_zero_progress_ticks += 1
    if error_type:
        _reembed_last_error = error_type
    threshold = effective_reembed_stall_warn_ticks()
    if threshold > 0 and _reembed_zero_progress_ticks % threshold == 0:
        ids = [row["id"] for row in rows or []]
        span = f"ids {min(ids)}..{max(ids)}" if ids else "row ids unknown"
        logger.warn(
            f"[MemoryEnrichment] re-embed sweep wrote nothing for "
            f"{_reembed_zero_progress_ticks} consecutive tick(s) ({span}); last embed "
            f"error: {_reembed_last_error or 'none'}"
        )


async def _reembed_rows_individually(
    embedder: Embedder, rows: list[dict[str, Any]]
) -> tuple[list[tuple[int, str, list[float]]], list[tuple[int, str, str]]]:
    """Per-row fallback for a batch the embedder REJECTED: embed each row alone so one
    unembeddable row cannot hold its batch-mates hostage — the stall this exists for
    is a batch that fails as a unit, is re-selected every tick, and writes nothing
    forever. Returns ``(updates, failures)`` for one write pass.

    A solo rejection quarantines just that row. A solo *unavailable* means the
    embedder went down mid-fallback: the remaining rows are abandoned untouched
    rather than hammered one-by-one, and charging them an attempt would back off the
    whole corpus over an outage they had no part in.
    """
    updates: list[tuple[int, str, list[float]]] = []
    failures: list[tuple[int, str, str]] = []
    for index, row in enumerate(rows):
        vectors, kind, error_type = await embed_documents_classified(
            embedder, [row["content"]], log_prefix="MemoryEnrichment:reembed-solo"
        )
        if kind == "unavailable":
            logger.warn(
                f"[MemoryEnrichment] embedder unavailable mid-fallback "
                f"({error_type or 'no embedder'}); abandoning {len(rows) - index} row(s) this tick"
            )
            break
        vector = vectors[0] if vectors else None
        if vector is None:
            failures.append((row["id"], row["content"], error_type or "unknown"))
        else:
            updates.append((row["id"], row["content"], vector))
        await _throttle_pause()
    return updates, failures


async def _write_reembed_results(
    sm: async_sessionmaker[AsyncSession],
    *,
    model: str,
    updates: list[tuple[int, str, list[float]]],
    failures: list[tuple[int, str, str]],
) -> int:
    """Persist one re-embed batch's outcomes in a single transaction — fresh vectors
    (which also clear any prior quarantine) plus per-row failure backoff — and return
    the number of rows RE-EMBEDDED (a quarantine write is not progress). A write
    failure logs and returns 0: this sweep must never raise into its worker."""
    from ..repositories.session_memory import (  # noqa: PLC0415
        mark_embed_failure,
        update_embedding,
    )

    if not updates and not failures:
        return 0
    settings = get_settings()
    backoff_base = float_setting(
        "memoryEmbedFailureBackoffBaseSec",
        env_default=settings.memory_embed_failure_backoff_base_sec,
        lo=1.0,
        hi=86_400.0,
    )
    backoff_max = float_setting(
        "memoryEmbedFailureBackoffMaxSec",
        env_default=settings.memory_embed_failure_backoff_max_sec,
        lo=1.0,
        hi=604_800.0,
    )
    try:
        async with sm() as session:
            for memory_id, content, embedding in updates:
                await update_embedding(
                    session,
                    memory_id=memory_id,
                    content=content,
                    embedding=embedding,
                    embedding_model=model,
                )
            for memory_id, content, error_type in failures:
                await mark_embed_failure(
                    session,
                    memory_id=memory_id,
                    content=content,
                    error_type=error_type,
                    backoff_base=backoff_base,
                    backoff_max=backoff_max,
                )
            await session.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryEnrichment] re-embed batch write failed: {exc}")
        return 0
    return len(updates)


async def _embed_chunk_texts(embedder: Embedder, texts: list[str]) -> list[list[float]] | None:
    """Embed *texts* respecting the effective batch hard cap per HTTP call (one long
    memory can produce more chunks than a single /embed request may carry); returns
    None the moment any sub-batch embeds anything less than cleanly. Chunk rows are
    only ever written as one complete, freshly-embedded set for a memory — never a
    partial one — so a dirty sub-batch abandons the whole memory for this tick."""
    cap = _effective_batch_hard_cap()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), cap):
        group = texts[start : start + cap]
        group_vectors, kind, _error_type = await embed_documents_classified(
            embedder, group, log_prefix="MemoryEnrichment:chunk"
        )
        if kind != "none":
            return None
        for vector in group_vectors:
            if vector is None:
                return None
            vectors.append(vector)
    return vectors


def _reset_chunk_backfill_stall() -> None:
    """Zero the consecutive chunk-backfill SELECTION-failure streak: a tick whose
    fetch_chunk_stale call did not raise, whether or not it found any rows (a
    converged corpus — nothing left to chunk — is success, not a stall)."""
    global _chunk_backfill_stall_ticks, _chunk_backfill_last_error
    _chunk_backfill_stall_ticks = 0
    _chunk_backfill_last_error = None


def _note_chunk_backfill_stall(error_type: str) -> None:
    """Count one chunk-backfill tick whose fetch_chunk_stale SELECTION raised, and WARN
    once the run reaches ``memory_reembed_stall_warn_ticks`` (then on every further
    multiple) — reusing the re-embed sweep's threshold rather than adding a dedicated
    setting, since both gauge the same failure shape: consecutive ticks a full-corpus
    selection query has failed. A DEDICATED counter (never _reembed_zero_progress_ticks
    above) so a chunk-backfill stall is never misattributed as, or masked by, a
    re-embed stall."""
    global _chunk_backfill_stall_ticks, _chunk_backfill_last_error
    _chunk_backfill_stall_ticks += 1
    _chunk_backfill_last_error = error_type
    threshold = effective_reembed_stall_warn_ticks()
    if threshold > 0 and _chunk_backfill_stall_ticks % threshold == 0:
        logger.warn(
            f"[MemoryEnrichment] chunk backfill failed to select rows for "
            f"{_chunk_backfill_stall_ticks} consecutive tick(s); last error: "
            f"{_chunk_backfill_last_error}"
        )


async def _backfill_chunks(
    sm: async_sessionmaker[AsyncSession], *, embedder: Embedder, model: str
) -> int:
    """Additive per-turn embedding chunk backfill, folded onto the tail of
    reembed_batch's tick when chunking_enabled(). Selects LONG session_memory rows
    whose parent embedding is already current but which still lack current-model
    chunk rows (fetch_chunk_stale), splits each into overlapping windows
    (split_into_chunks), embeds the chunk texts, and replaces that memory's chunk
    rows (replace_chunks). Returns the count of memories chunked this tick.

    Deliberately isolated from the embed re-embed flow above it: a chunk-embed or
    chunk-write failure skips just that one memory — it stays without current
    chunks and is re-selected next tick — and touches NONE of the parent row's own
    embed-attempt/backoff/stall bookkeeping. Chunks are a derived,
    best-effort artifact of an already-successfully-embedded parent, never a
    reason to charge or quarantine it.
    """
    from ..repositories.session_memory import fetch_chunk_stale, replace_chunks  # noqa: PLC0415

    settings = get_settings()
    try:
        rows = await fetch_chunk_stale(
            sm,
            embedding_model=model,
            min_content_chars=int_setting(
                "memoryChunkMinContentChars",
                env_default=settings.memory_chunk_min_content_chars,
                lo=1,
                hi=100_000,
            ),
            limit=await _current_batch_size(sm),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryEnrichment] stale-chunk fetch failed: {exc}")
        _note_chunk_backfill_stall(type(exc).__name__)
        return 0
    _reset_chunk_backfill_stall()
    if not rows:
        return 0

    target_chars = int_setting(
        "memoryChunkTargetChars", env_default=settings.memory_chunk_target_chars, lo=1, hi=100_000
    )
    overlap_chars = int_setting(
        "memoryChunkOverlapChars", env_default=settings.memory_chunk_overlap_chars, lo=0, hi=10_000
    )
    chunked = 0
    for row in rows:
        texts = split_into_chunks(
            row["content"] or "", target_chars=target_chars, overlap_chars=overlap_chars
        )
        if not texts:
            continue
        vectors = await _embed_chunk_texts(embedder, texts)
        if vectors is None:
            logger.debug(
                f"[MemoryEnrichment] chunk embed failed for memory id={row['id']}, "
                "retrying next tick"
            )
            continue
        try:
            async with sm() as session:
                await require_sources(session, row["userId"], [row])
                await replace_chunks(
                    session,
                    memory_id=row["id"],
                    chunks=[
                        (index, text, vector)
                        for index, (text, vector) in enumerate(zip(texts, vectors, strict=True))
                    ],
                    embedding_model=model,
                    user_id=row["userId"],
                    project=row.get("project"),
                )
                await session.commit()
            chunked += 1
        except SourceErasedError:
            logger.debug(f"[MemoryEnrichment] chunks discarded, memory id={row['id']} was erased")
        except Exception as exc:  # noqa: BLE001
            logger.warn(f"[MemoryEnrichment] chunk write failed for memory id={row['id']}: {exc}")
    return chunked


async def reembed_batch(
    sm: async_sessionmaker[AsyncSession], *, chunk_backfill: bool = True
) -> int:
    """Re-embed up to one batch of rows whose vector was produced by a DIFFERENT
    embedder than the currently-configured one (or whose embed failed — NULL
    model); return the count restamped.

    The safe-model-switch seam: after MEMORY_EMBEDDING_MODEL changes,
    dense search ignores old-geometry vectors (see dense_search) and this sweep
    converges the corpus onto the new model in the background — newest rows
    first, throttled and off-loop exactly like enrich_batch, no purge, no
    downtime. A no-op (one cheap indexed query) when the corpus is already
    uniform.

    With the ``memoryEmbedBacklogDrain`` admin setting on, that one page
    is taken oldest-first instead, so an accumulated never-attempted tail drains
    (newest-first starves it whenever fresh eligible rows keep arriving). Nothing
    else differs — same predicate, same adaptive batch size, so drain mode cannot
    widen the embed request.

    Fail-open, and failure-attributing — a batch embed is all-or-nothing,
    so one row the embedder refuses used to fail its whole batch, which was then
    re-selected every tick forever, writing nothing and warning nobody:

      - the embedder REFUSED the batch -> retry each row alone, so the batch-mates
        converge and only genuinely-unembeddable rows are quarantined with
        exponential backoff (``mark_embed_failure``; a later success clears it).
      - the embedder was UNAVAILABLE -> charge nothing at all and retry next tick;
        an outage must never back off the corpus.
      - a run of ticks that select rows but write none WARNS (``_note_reembed_stall``)
        instead of looking exactly like a converged corpus.

    Per-turn embedding chunking (gated by ``chunking_enabled()``, default
    ON): once the tick above completes, an additive pass (``_backfill_chunks``)
    backfills session_memory_chunk rows for already-current-model LONG memories
    that still lack them. Fully isolated from everything above — a chunk failure
    skips just that memory and never touches this function's own
    embed-attempt/backoff/stall bookkeeping. ``chunk_backfill=False`` skips that pass, so a short-lived
    command does not scan the whole corpus.
    """
    from ..repositories.session_memory import fetch_embedding_stale  # noqa: PLC0415

    embedder = get_embedder()
    if embedder is None:
        # No embedder configured/constructed this process — the same invisible-
        # stall risk as a permanently-failing selection query (the except block
        # below): count it, or a sweep with no embedder at all goes silent forever.
        _note_reembed_stall("no_embedder_registered")
        return 0
    # The "current" model is whatever the embedder last reported (via a
    # /embed response or the cached /healthz probe), not gateway config. None means
    # the embedder hasn't been reached yet this process — skip the tick; the health
    # sampler populates it shortly and the next tick converges.
    model = current_embedder_model()
    if model is None:
        _note_reembed_stall("embedder_model_unreached")
        return 0

    async with try_advisory_lock(_REEMBED_ADVISORY_LOCK_KEY) as acquired:
        if not acquired:
            # Deliberately NOT a stall: this fires on every normal blue/green deploy
            # overlap when the other color holds the lock, not just a genuine stuck
            # sweep — counting it here would WARN on every routine deploy.
            logger.debug("[MemoryEnrichment] another color holds the re-embed lock, skipping tick")
            return 0
        try:
            rows = await fetch_embedding_stale(
                sm,
                embedding_model=model,
                limit=await _current_batch_size(sm),
                oldest_first=backlog_drain_enabled(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warn(f"[MemoryEnrichment] stale-embedding fetch failed: {exc}")
            # A permanently-failing selection query stalls the sweep exactly like an
            # unembeddable batch does — count it, or it goes invisible the same way.
            _note_reembed_stall(type(exc).__name__)
            return 0
        written = 0
        if not rows:
            _reset_reembed_stall()
        else:
            vectors, kind, error_type = await embed_documents_classified(
                embedder, [row["content"] for row in rows], log_prefix="MemoryEnrichment:reembed"
            )
            _record_embed_outcome(kind, error_type)
            if kind == "unavailable":
                _note_reembed_stall(error_type, rows)
                return 0

            updates: list[tuple[int, str, list[float]]] = []
            failures: list[tuple[int, str, str]] = []
            if kind == "rejected":
                updates, failures = await _reembed_rows_individually(embedder, rows)
            else:
                for row, vector in zip(rows, vectors, strict=True):
                    if vector is not None:
                        updates.append((row["id"], row["content"], vector))
                    await _throttle_pause()

            written = await _write_reembed_results(
                sm, model=model, updates=updates, failures=failures
            )
            if written:
                _reset_reembed_stall()
                logger.info(f"[MemoryEnrichment] re-embedded {written} row(s) onto {model}")
            else:
                _note_reembed_stall(error_type, rows)

        # Runs whether or not this tick had embedding-stale rows — the steady state
        # once the corpus is embed-converged is exactly "no rows", and that must not
        # starve the chunk backfill. Gated to 1 tick in memoryChunkBackfillEveryNTicks
        # (default 6): fetch_chunk_stale is a full-corpus scan just like the retention
        # sweep's, which already needed the same cadence treatment for the same reason.
        # _tick_count here is the PREVIOUS tick's value — this function's
        # caller (run_memory_enrichment_tick) only increments it after reembed_batch
        # returns — while the sweep's own gate further down reads it POST-increment.
        # Writing k for the post-increment tick number: this gate fires at k ≡ 1 (mod
        # every_n) and the sweep fires at k ≡ 0 (mod memorySweepEveryNTicks). At the
        # shipped defaults (6, 60) those never coincide, because 60 is an exact
        # multiple of 6 — every sweep tick is therefore also ≡ 0 (mod 6), which can
        # never equal 1 (mod 6). That non-collision is a property of this default
        # pair, not a general guarantee across arbitrary live retuning of either
        # cadence — an admin who moves one knob without checking the other can
        # reintroduce a shared tick. Using "== 0" here rather than an asymmetric
        # "== 1" also keeps cadence=1 meaning "every tick" for both knobs, since x % 1
        # is always 0.
        every_n = int_setting(
            "memoryChunkBackfillEveryNTicks",
            env_default=get_settings().memory_chunk_backfill_every_n_ticks,
            lo=1,
            hi=10_000,
        )
        if chunk_backfill and chunking_enabled() and _tick_count % every_n == 0:
            chunked = await _backfill_chunks(sm, embedder=embedder, model=model)
            if chunked:
                logger.debug(f"[MemoryEnrichment] chunk-backfilled {chunked} memory row(s)")

        return written


_INBOX_SWEEP_BATCH = 1000
_INBOX_SWEEP_MAX_BATCHES = 50
_CAPTURE_RETENTION_DAYS_MAX = 365


async def _sweep_capture_inbox(sm: async_sessionmaker[AsyncSession]) -> int:
    """Delete inbox turns older than ``memoryCaptureRetentionDays``, never a ``retentionExempt`` one.

    Age-only on purpose: gating on "already enriched" would let the inbox grow without bound
    whenever enrichment is switched off. For the same reason ``run_memory_enrichment_tick``
    reaches it on its own cadence even while enrichment is disabled (the recorder pushes every
    admitted turn whether or not enrichment is enabled); with enrichment on it rides in
    ``run_memory_sweep``. One commit per batch so an interrupted sweep keeps its progress; the
    remainder is the next sweep's. An invalid stored window skips the sweep, never widens it
    to "now".
    """
    days = server_settings().get("memoryCaptureRetentionDays")
    if type(days) is not int or not 1 <= days <= _CAPTURE_RETENTION_DAYS_MAX:
        shown = days if isinstance(days, int | float) else type(days).__name__
        logger.warn(
            f"[MemoryEnrichment] capture-inbox sweep skipped: memoryCaptureRetentionDays={shown} "
            f"is not an int in [1, {_CAPTURE_RETENTION_DAYS_MAX}]"
        )
        return 0
    cutoff_iso = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    total = 0
    for _ in range(_INBOX_SWEEP_MAX_BATCHES):
        async with sm() as session:
            deleted = await capture_inbox.delete_old(session, cutoff_iso, limit=_INBOX_SWEEP_BATCH)
            await session.commit()
        total += deleted
        if deleted < _INBOX_SWEEP_BATCH:
            break
    return total


_SWEEP_BATCH = 2000
_SWEEP_MAX_BATCHES = 100
_SWEEP_MAX_SECONDS = 60.0


@dataclass(slots=True)
class _SweepBudget:
    """What one retention sweep may still spend: batches and wall-clock time, shared by every
    scope the sweep visits."""

    batches: int
    deadline: float

    def take(self) -> bool:
        """Spend one batch. False once no batch is left or the deadline has passed."""
        if self.batches <= 0 or time.monotonic() >= self.deadline:
            return False
        self.batches -= 1
        return True


async def _drain_batches(
    sm: async_sessionmaker[AsyncSession],
    budget: _SweepBudget,
    delete_batch: Callable[[AsyncSession], Awaitable[int]],
) -> tuple[int, bool]:
    """Run *delete_batch* in one committed session per batch while *budget* lasts.

    Return the rows deleted and whether the work is drained. A batch that deletes fewer than
    ``_SWEEP_BATCH`` rows drained it. A budget that ran out first leaves it undrained. A commit
    per batch keeps each statement short of the memory pool's statement timeout and keeps the
    progress of an interrupted sweep. The heartbeat restamp keeps the watchdog from judging a
    long sweep a stalled tick.
    """
    total = 0
    while budget.take():
        async with sm() as session:
            deleted = await delete_batch(session)
            await session.commit()
        total += deleted
        touch_heartbeat(_WORKER_NAME)
        if deleted < _SWEEP_BATCH:
            return total, True
    return total, False


async def _sweep_archive(sm: async_sessionmaker[AsyncSession]) -> int:
    """Delete archive rows older than ``memoryInactiveRetentionDays``. 0 days keeps them.

    The age is the time since archiving, not the age of the memory. The sweep runs under every
    retention action, so an admin who switches back to ``delete`` still ages out what the
    archive holds. It shares the batch size and the budget limits of the memory sweep, and the
    next sweep continues from what is left.
    """
    if not (days := inactive_retention_days()):
        return 0
    cutoff_iso = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    deleted, _drained = await _drain_batches(
        sm,
        _SweepBudget(_SWEEP_MAX_BATCHES, time.monotonic() + _SWEEP_MAX_SECONDS),
        partial(
            session_memory_archive.delete_older_than, cutoff_iso=cutoff_iso, limit=_SWEEP_BATCH
        ),
    )
    return deleted


async def run_memory_sweep(sm: async_sessionmaker[AsyncSession]) -> int:
    """Retention sweep over VERBATIM memory rows; returns the deleted count.

    Also sweeps the capture inbox and the archive first (their own windows, not counted in the
    return value). With ``memoryRetentionAction`` set to ``retain-inactive`` each deleted row
    first goes to the archive in the same transaction.

    An archive sweep error does not skip the live-memory sweep. The error is raised after that
    sweep, so the tick still fails in ``run_periodic`` and the failure counter keeps rising.
    """
    await _sweep_capture_inbox(sm)
    archive_error: Exception | None = None
    try:
        await _sweep_archive(sm)
    except Exception as exc:  # noqa: BLE001 - re-raised below, once the live sweep has run
        archive_error = exc
    deleted = await _sweep_live_memory(sm)
    if archive_error is not None:
        raise archive_error
    return deleted


async def _sweep_live_memory(sm: async_sessionmaker[AsyncSession]) -> int:
    """Delete expired VERBATIM memory rows, archiving each first when the action asks for it.

    Default mode "active-days" — each (user, project) scope's retention
    clock ticks only on days that scope had captured activity, so dormancy never
    consumes the window; "calendar-days" restores the legacy wall-clock sweep.
    Both modes: derived/knowledge tiers are never touched, and rows recalled
    within the window survive (access grace via lastAccessedAt).

    The sweep deletes in committed batches of ``_SWEEP_BATCH`` rows. It stops after
    ``_SWEEP_MAX_BATCHES`` batches or ``_SWEEP_MAX_SECONDS`` seconds, and the next sweep
    continues from what is left.
    """
    from ..repositories.session_memory import (  # noqa: PLC0415
        activity_cutoffs,
        delete_expired_in_scope,
        delete_old,
    )

    server = server_settings()
    days = server.get("memoryRetentionDays")
    # Rows stored before the PUT bound existed may hold 0, a negative, None or junk: 0 or a
    # negative window makes the cutoff "now" or later and deletes every sweepable row.
    if type(days) is not int or not 1 <= days <= MEMORY_RETENTION_DAYS_MAX:
        shown = days if isinstance(days, int | float) else type(days).__name__
        logger.warn(
            f"[MemoryEnrichment] retention sweep skipped: memoryRetentionDays={shown} is not an "
            f"int in [1, {MEMORY_RETENTION_DAYS_MAX}]; re-save a valid value to resume sweeping"
        )
        return 0
    # Access grace: anything recalled within the window survives the
    # sweep regardless of creation date — recency of USE, not of writing.
    grace_iso = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    mode = server.get("memoryRetentionMode")
    if mode is None:
        mode = "active-days"
    if mode not in ("active-days", "calendar-days"):
        logger.warn(
            "[MemoryEnrichment] retention sweep skipped: memoryRetentionMode is not active-days "
            "or calendar-days; re-save a valid value to resume sweeping"
        )
        return 0
    # Digest-gated expiry: with consolidation ON, a verbatim
    # turn may only expire once its session's digest exists — forgetting is
    # compression, never loss. With consolidation OFF the gate would mean
    # nothing ever expires, so it tracks the consolidation switch.
    require_digest = server.get("memoryConsolidationEnabled") is True
    archive = retention_action() == "retain-inactive"
    budget = _SweepBudget(_SWEEP_MAX_BATCHES, time.monotonic() + _SWEEP_MAX_SECONDS)
    deleted, drained = 0, True
    if mode == "calendar-days":
        deleted, drained = await _drain_batches(
            sm,
            budget,
            partial(
                delete_old,
                cutoff_iso=grace_iso,
                limit=_SWEEP_BATCH,
                grace_cutoff_iso=grace_iso,
                require_digest=require_digest,
                archive=archive,
            ),
        )
    else:
        # active-days (default): per-scope cutoffs that only advance on
        # days the scope was actually used — dormant projects keep memory. The cutoffs come
        # from one read, because that read groups every sweepable row. The read has no limit, so
        # only the statement timeout bounds it.
        async with sm() as session:
            cutoffs = await activity_cutoffs(session, active_days=days)
        for user_id, project, cutoff_iso in cutoffs:
            scope_deleted, drained = await _drain_batches(
                sm,
                budget,
                partial(
                    delete_expired_in_scope,
                    user_id=user_id,
                    project=project,
                    cutoff_iso=cutoff_iso,
                    limit=_SWEEP_BATCH,
                    grace_cutoff_iso=grace_iso,
                    require_digest=require_digest,
                    archive=archive,
                ),
            )
            deleted += scope_deleted
            if not drained:
                break
    if not drained:
        logger.info(
            f"[MemoryEnrichment] retention sweep stopped at its budget after {deleted} row(s); "
            "the next sweep continues"
        )
    return deleted


async def _persist_worker_state(sm: async_sessionmaker[AsyncSession], rows_embedded: int) -> None:
    """Upsert this tick's AIMD/throughput snapshot into embed_worker_state,
    the cross-process channel the web-role Memory settings page reads. Jobs and web
    are separate containers, so the in-process gauges set below are invisible there.

    Rolls the rolling-rate window every _BATCH_STATE_WINDOW_SEC (5 minutes): a
    fresh/short window is left unpublished (ratePerMin omitted from this tick's
    upsert) rather than published as a misleadingly skewed rate from too few
    samples. The upsert itself is wrapped so a DB failure degrades to a log line —
    worker-state visibility must never break the tick it describes; the in-process
    metric recording above it cannot raise (metrics.py swallows its own errors).
    """
    global _batch_rows_embedded, _batch_window_rows, _batch_window_started_at, _batch_rate_per_min
    await _load_batch_state_once(sm)
    batch_size = _batch_size or 0
    now = now_iso()
    _batch_rows_embedded += rows_embedded
    _batch_window_rows += rows_embedded
    window_started_at = _batch_window_started_at or now
    _batch_window_started_at = window_started_at

    window_start = datetime.fromisoformat(window_started_at.replace("Z", "+00:00"))
    elapsed_sec = (datetime.now(UTC) - window_start).total_seconds()
    if elapsed_sec >= _BATCH_STATE_WINDOW_SEC:
        _batch_rate_per_min = round(_batch_window_rows / (elapsed_sec / 60), 2)
        _batch_window_rows = 0
        _batch_window_started_at = now

    fields: dict[str, Any] = {
        "batchSize": batch_size,
        "batchCeiling": _effective_batch_ceiling(),
        "rowsEmbedded": _batch_rows_embedded,
        "windowRows": _batch_window_rows,
        "windowStartedAt": _batch_window_started_at,
        "consecutiveUnavailable": _batch_consecutive_unavailable,
        "cleanStreak": _batch_clean_streak,
        "updatedAt": now,
    }
    if _batch_rate_per_min is not None:
        fields["ratePerMin"] = _batch_rate_per_min
    if _batch_last_failure_kind is not None:
        fields["lastFailureKind"] = _batch_last_failure_kind
        fields["lastFailureType"] = _batch_last_failure_type
        fields["lastFailureAt"] = _batch_last_failure_at
    if _batch_last_ok_at is not None:
        fields["lastOkAt"] = _batch_last_ok_at

    metrics.record_embed_rows(rows_embedded)
    metrics.set_embed_batch_size(batch_size)
    if _batch_rate_per_min is not None:
        metrics.set_embed_rate_per_minute(_batch_rate_per_min)

    try:
        await embed_worker_state.upsert_state(sm, _WORKER_NAME, **fields)
    except Exception as exc:  # noqa: BLE001
        logger.warn(
            f"[MemoryEnrichment] worker-state upsert failed: {scrub_secrets_text(str(exc))}"
        )


def _sweep_every_n_ticks() -> int:
    return int_setting(
        "memorySweepEveryNTicks",
        env_default=get_settings().memory_sweep_every_n_ticks,
        lo=1,
        hi=10_000,
    )


async def run_memory_enrichment_tick(sm: async_sessionmaker[AsyncSession]) -> None:
    """One full tick of background work: enrich a batch, re-embed a batch,
    persist the AIMD/throughput snapshot, then periodically
    sweep.

    Gated on memory_enrichment_enabled() — no enrichment, re-embed or retention work when the
    admin has not opted in — except the capture-inbox retention sweep: the inbox fills whether
    or not enrichment is on, so a disabled tick still sweeps it every ``memorySweepEveryNTicks``
    ticks (enabled ticks reach it through ``run_memory_sweep``). Like every memory worker this
    runs only in the process holding the memory singleton lock, and not at all when
    ``MEMORY_ENRICHMENT_INTERVAL_SEC <= 0`` disables the loop. A public, directly-callable
    "one tick" function (mirrors session_content_sweeper's run_session_content_sweep()
    testability convention) that the shared `run_periodic` loop invokes on an interval.
    """
    global _tick_count, _idle_tick_count
    sweep_every_n = _sweep_every_n_ticks()
    if not memory_enrichment_enabled():
        _idle_tick_count += 1
        if _idle_tick_count % sweep_every_n == 0:
            try:
                await _sweep_capture_inbox(sm)
            except Exception as exc:  # noqa: BLE001
                logger.warn(
                    f"[MemoryEnrichment] capture-inbox sweep failed: {scrub_secrets_text(str(exc))}"
                )
        return

    enriched = await enrich_batch(sm)
    reembedded = await reembed_batch(sm)
    await _persist_worker_state(sm, enriched + reembedded)
    _tick_count += 1
    if _tick_count % sweep_every_n == 0:
        await run_memory_sweep(sm)


async def _tick() -> None:
    from ..shared.platform.engine import get_memory_sessionmaker  # noqa: PLC0415

    await run_memory_enrichment_tick(get_memory_sessionmaker())


async def _on_session_content_flush() -> None:
    """Nudge the enrichment loop after a session-content flush commits in ANY process.

    Registered as the ``session_content`` cache-invalidation handler, so it is invoked with NO
    arguments — ``_dispatch_notify`` parses the payload's ``key`` and then drops it. Nothing is
    lost by that: the nudge only says "new rows committed somewhere", and WHICH rows is what the
    woken tick's own SELECT answers. Reads ``_wake`` at call time rather than closing over it,
    so a watchdog resurrection (which builds a fresh Event) is always the one that gets set.
    """
    wake_enrichment()


def wake_enrichment() -> None:
    """Nudge this process's enrichment loop early; a no-op where no worker holds a ``_wake``."""
    if _wake is not None:
        _wake.set()


async def announce_new_turns() -> None:
    """Tell every enrichment worker that turns committed to the inbox: this process directly,
    which also covers ``role=all`` where the NOTIFY below is a no-op, and the others by NOTIFY.
    Strictly after the commit, so a woken tick can see the rows."""
    wake_enrichment()
    await publish_invalidation(SESSION_CONTENT_DOMAIN)


def register_enrichment_wake() -> None:
    """Subscribe this process to the post-commit session-content NOTIFY.

    Called from the lifespan for EVERY role, not only ``jobs``: the LISTEN connection runs on
    ``web`` too, and ``_dispatch_notify`` warns once per NOTIFY for a domain with no handler —
    at the usageFlushMs debounce that would be a WARN every couple of seconds on every web
    replica. Registering everywhere keeps the handler present and simply inert where no
    enrichment worker holds a ``_wake``.
    """
    register_handler(SESSION_CONTENT_DOMAIN, _on_session_content_flush)


def start_memory_enrichment() -> None:
    global _task, _tick_count, _idle_tick_count, _wake
    # Raw env, deliberately unresolved: <= 0 disables the worker entirely, and the
    # live resolver's lo=1 clamp would silently override that documented contract.
    if get_settings().memory_enrichment_interval_sec <= 0:
        return
    _tick_count = 0
    _idle_tick_count = 0
    _wake = asyncio.Event()
    loop = run_periodic(
        _tick,
        lambda: int_setting(
            "memoryEnrichmentIntervalSec",
            env_default=get_settings().memory_enrichment_interval_sec,
            lo=1,
            hi=86_400,
        ),
        label=_WORKER_NAME,
        fail_verb="tick failed",
        wake=_wake,
        wake_min_gap=_WAKE_MIN_GAP_SEC,
    )
    _task = start_periodic(_task, loop, start_log="[MemoryEnrichment] background worker started")


async def stop_memory_enrichment() -> None:
    global _task, _wake
    await stop_periodic(_task)
    _task = None
    # Drop the Event with the task that consumed it, so a NOTIFY arriving after shutdown
    # sets nothing rather than arming an Event no loop will ever wait on again.
    _wake = None


__all__ = [
    "memory_enrichment_enabled",
    "backlog_drain_enabled",
    "effective_live_share_pct",
    "effective_live_window_sec",
    "effective_throttle_ms",
    "enrich_batch",
    "reembed_batch",
    "run_memory_sweep",
    "run_memory_enrichment_tick",
    "register_enrichment_wake",
    "start_memory_enrichment",
    "stop_memory_enrichment",
]
