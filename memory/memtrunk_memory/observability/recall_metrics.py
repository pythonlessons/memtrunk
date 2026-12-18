"""In-process memory-pipeline speed metrics (for the Memory page).

A tiny fixed-size ring buffer of recent recall/injection timings — including
``record_recall_stages``' per-stage decomposition of each recall, so the UI can
attribute the cost instead of only reporting it — enough for the Observability
UI's "memory speed statistics" without a new table or any hot-path I/O.
Process-local by design (per-color in a blue-green deploy) AND
tenant-local: every buffer is keyed by user id and every read takes the subject's
id, because the samples carry raw query heads and project paths — one tenant's
snapshot must never surface another's. Durable latency history is the eval
harness's job, not the proxy's.

The ring buffers stay in memory and reset when the service restarts. That includes the last 50
probable misses. The monotonic totals (``totalRecalls``, ``totalProbableMisses``) are the one
exception. ``recall_totals`` keeps them and writes them to the database in batches.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from ..shared.models import MemoryRecallTotal
from ..shared.request_context import is_no_persist, persistence_guard
from ..shared.platform.clock import now_iso
from ..shared.recall_timing import STAGES, RecallStageTimings
from . import recall_totals

_MAX_SAMPLES = 100
_MAX_MISSES = 50
_MAX_DENSE_LEGS = 100
_MAX_POOL_FETCHES = 100
_MAX_STAGE_SPLITS = 100
# A dense leg returning less than this fraction of the rows it asked for is starved:
# pgvector's HNSW filters on "userId" AFTER the index scan, so an under-tuned scan
# hands recall a fraction of the candidate pool it thinks it fused.
#
# CAVEAT — the denominator is the REQUESTED limit, not the number of rows the tenant
# could possibly have matched, so `starvedCount` over-reports for a tenant whose
# embedded corpus is smaller than memory_recall_candidates: such a tenant can never
# fill the pool and reads as permanently starved. Read it as "the dense leg did not
# fill its pool", and disambiguate against the same page's tier counts / embedding
# backlog (a tenant with < limit embedded rows explains its own ratio). Not corrected
# here on purpose: the honest denominator is the count of the tenant's embedded rows
# ELIGIBLE for that query's tier/project scope, which only the dense query itself
# knows — a tenant-total COUNT is an upper bound that would still misread every
# project-scoped recall, it would cost a DB round trip, and taken at snapshot time it
# would apply today's corpus size to samples up to _MAX_DENSE_LEGS recalls old. All
# three failure modes UNDER-report, and a false all-clear on a go/no-go signal is
# worse than a false alarm. `maxRowsReturned` below is the free discriminator: pinned
# below the limit across every sample = small corpus; mixed = real starvation.
_DENSE_STARVED_BELOW = 0.9
# Total retention is bounded (the proxy runs on a small host): at most this many
# tenants hold buffers, oldest-inserted evicted first (dict insertion order).
_MAX_TENANTS = 32
# Re-query gap that counts as "the user immediately asked again" (the open-source
# agentmemory project's retrieval-miss heuristic).
_MISS_WINDOW_S = 30.0

_recalls: dict[str, deque[dict[str, Any]]] = {}
_misses: dict[str, deque[dict[str, Any]]] = {}
_dense_legs: dict[str, deque[dict[str, Any]]] = {}
_pool_fetches: dict[str, deque[dict[str, Any]]] = {}
_stage_splits: dict[str, deque[dict[str, Any]]] = {}
# Per-tenant COUNT, not a ring buffer: this signal answers "how often does the
# eager-recall latch land on a fruitless recall", which is a rate. A bounded deque would
# saturate at its maxlen and under-report precisely the sessions hitting it hardest, and a
# per-sample row carries nothing a timestamp list would make actionable. Same _MAX_TENANTS
# ceiling and oldest-inserted eviction as the buffers above, so it is a scalar per tenant
# rather than a second buffer.
_empty_recall_latches: dict[str, int] = {}
# Last recall per (user, project): (monotonic_ts, result_id_set, query_head).
_last_recall: dict[tuple[str, str], tuple[float, frozenset[int], str]] = {}
_LAST_RECALL_CAP = 512


def _tenant_buffer(
    buffers: dict[str, deque[dict[str, Any]]], user_id: str, maxlen: int
) -> deque[dict[str, Any]]:
    """Get-or-create *user_id*'s ring buffer, evicting the oldest tenant at the cap."""
    if (existing := buffers.get(user_id)) is not None:
        return existing
    if len(buffers) >= _MAX_TENANTS:
        buffers.pop(next(iter(buffers)), None)
    buffers[user_id] = buffer = deque[dict[str, Any]](maxlen=maxlen)
    return buffer


def _tenant_rows(buffers: dict[str, deque[dict[str, Any]]], user_id: str) -> list[dict[str, Any]]:
    """Snapshot *user_id*'s rows — a read never creates (or evicts) a tenant slot."""
    return list(buffers[user_id]) if user_id in buffers else []


@persistence_guard
def record_recall(
    *, user_id: str, duration_ms: float, rows: int, injected_chars: int, project: str | None
) -> None:
    """Record one recall timing for *user_id* and count it in the totals. Never raises."""
    try:
        recall_totals.count_recall(user_id)
        _tenant_buffer(_recalls, user_id, _MAX_SAMPLES).append(
            {
                "ts": now_iso(),
                "durationMs": round(duration_ms, 1),
                "rows": rows,
                "injectedChars": injected_chars,
                "project": project,
            }
        )
    except Exception:  # noqa: BLE001 — metrics must never break the proxy
        pass


def record_dense_leg(*, user_id: str, rows_returned: int, limit_requested: int) -> None:
    """Record how much of the dense leg's requested candidate pool it actually got
    back for *user_id* (filtered-HNSW starvation is invisible otherwise, and
    invisible to the eval harness by construction: one synthetic user per question
    makes the ``"userId"`` filter non-selective). Never raises."""
    try:
        _tenant_buffer(_dense_legs, user_id, _MAX_DENSE_LEGS).append(
            {"ts": now_iso(), "rowsReturned": rows_returned, "limitRequested": limit_requested}
        )
    except Exception:  # noqa: BLE001 — metrics must never break the proxy
        pass


def record_pool_fetch(
    *, user_id: str, ids_requested: int, rows_found: int, rows_reranked: int, backfilled: int
) -> None:
    """Record what the fused-candidate fetch actually yielded for *user_id*: how many
    fused ids were asked for, how many survived ``fetch_memories``' ownership/
    isLatest/tier/project filters, how many reached the cross-encoder, and how many
    of those were backfilled from past the nominal pool head by
    ``memory_recall_overfetch``. Without it, post-fusion attrition is a silent
    set-difference and "how many rows reach the reranker" is a guess. Never raises."""
    try:
        _tenant_buffer(_pool_fetches, user_id, _MAX_POOL_FETCHES).append(
            {
                "ts": now_iso(),
                "idsRequested": ids_requested,
                "rowsFound": rows_found,
                "rowsReranked": rows_reranked,
                "backfilled": backfilled,
            }
        )
    except Exception:  # noqa: BLE001 — metrics must never break the proxy
        pass


def record_empty_recall_latch(*, user_id: str) -> None:
    """Count one eager recall that latched *user_id*'s session while shipping no block —
    an empty result, or one the abstain gate suppressed. Never raises.

    This is the visibility for the latch's one real behavioural cost: that session now runs
    no further eager recall for its whole life. Before the latch covered the empty outcome
    the tree accidentally retried every turn, which masked a cold corpus at the price of a
    full dense+FTS+fusion recall per turn; the design was always one eager recall per
    session, so the retry went away deliberately — this counter is how we see whether the
    mask was load-bearing for anyone.
    """
    try:
        if user_id not in _empty_recall_latches and len(_empty_recall_latches) >= _MAX_TENANTS:
            _empty_recall_latches.pop(next(iter(_empty_recall_latches)), None)
        _empty_recall_latches[user_id] = _empty_recall_latches.get(user_id, 0) + 1
    except Exception:  # noqa: BLE001 — metrics must never break the proxy
        pass


def _camel(snake: str) -> str:
    head, *rest = snake.split("_")
    return head + "".join(part.capitalize() for part in rest)


# recall_timing's snake_case stage names as the camelCase keys this module's snapshots
# use, order preserved so a rendered table reads in pipeline order.
_STAGE_KEYS: tuple[str, ...] = tuple(f"{_camel(name)}Ms" for name in STAGES)


def record_recall_stages(*, user_id: str, timings: RecallStageTimings) -> None:
    """Record one recall's per-stage latency split for *user_id* — the attribution
    a single ``durationMs`` cannot give, so "which stage owns this millisecond" is
    answerable from the running proxy instead of only from the eval harness.

    Pure arithmetic on an object recall() already filled: no DB work, no round
    trip, and the whole body is swallowed on error — recall must never fail for a
    metric. See ``recall_timing`` for why the leg figures oversum
    ``gatherWallMs``."""
    try:
        row = timings.as_row()
        _tenant_buffer(_stage_splits, user_id, _MAX_STAGE_SPLITS).append(
            {
                "ts": now_iso(),
                **{key: row[f"{name}_ms"] for key, name in zip(_STAGE_KEYS, STAGES, strict=True)},
                "denseSkipped": timings.dense_skipped,
                "rerankFailed": timings.rerank_failed,
            }
        )
    except Exception:  # noqa: BLE001 — metrics must never break the proxy
        pass


def note_recall_for_miss_detection(
    *, user_id: str, project: str | None, query: str, result_ids: list[int]
) -> bool:
    """Agentmemory's free online quality signal: the same
    user (same project) issuing a DIFFERENT query within ~30s whose results
    share NOTHING with the previous recall's results is a probable retrieval
    miss (the first answer didn't surface what they wanted, so they rephrased).

    Records the miss into a ring buffer for the Memory page and returns whether
    this call was classified as a probable miss. Never raises.
    """
    if is_no_persist():
        return False
    import time  # noqa: PLC0415

    try:
        key = (user_id, project or "")
        now_mono = time.monotonic()
        ids = frozenset(result_ids)
        head = " ".join(query.split())[:120]
        prev = _last_recall.get(key)
        if len(_last_recall) >= _LAST_RECALL_CAP and key not in _last_recall:
            _last_recall.pop(next(iter(_last_recall)), None)
        _last_recall[key] = (now_mono, ids, head)
        if prev is None:
            return False
        prev_mono, prev_ids, prev_head = prev
        is_miss = (
            (now_mono - prev_mono) <= _MISS_WINDOW_S and head != prev_head and not (ids & prev_ids)
        )
        if is_miss:
            recall_totals.count_probable_miss(user_id)
            _tenant_buffer(_misses, user_id, _MAX_MISSES).append(
                {
                    "ts": now_iso(),
                    "project": project,
                    "previousQuery": prev_head,
                    "query": head,
                }
            )
        return is_miss
    except Exception:  # noqa: BLE001 — metrics must never break the proxy
        return False


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(len(ordered) * pct / 100), len(ordered) - 1)
    return ordered[index]


def recall_metrics_snapshot(
    *, user_id: str, persisted: MemoryRecallTotal | None = None
) -> dict[str, Any]:
    """Aggregate view of *user_id*'s own ring buffers for the Memory page.

    Keyword-only and required so no call site can accidentally reacquire a
    process-wide view. A tenant with nothing recorded gets the same well-formed
    all-zeros shape an empty buffer yields.

    *persisted* is the stored totals row, read from the database by the caller just before this
    call. The totals fields add the unflushed counts of this process to it. Without *persisted*
    they cover this process only.
    """
    samples = _tenant_rows(_recalls, user_id)
    durations = [s["durationMs"] for s in samples]
    return {
        "count": len(samples),
        "p50Ms": round(_percentile(durations, 50), 1),
        "p95Ms": round(_percentile(durations, 95), 1),
        "p99Ms": round(_percentile(durations, 99), 1),
        "avgRows": round(sum(s["rows"] for s in samples) / len(samples), 1) if samples else 0.0,
        "avgInjectedChars": (
            round(sum(s["injectedChars"] for s in samples) / len(samples)) if samples else 0
        ),
        "recent": samples[-20:][::-1],  # newest first
        "probableMisses": _miss_snapshot(user_id),
        **recall_totals.totals(user_id, persisted),
        "denseLeg": _dense_leg_snapshot(user_id),
        "recallPool": _pool_fetch_snapshot(user_id),
        "recallStages": _stage_split_snapshot(user_id),
        # A plain .get, so a read never allocates a tenant slot (same rule as _tenant_rows).
        "emptyRecallLatches": _empty_recall_latches.get(user_id, 0),
    }


def _stage_split_snapshot(user_id: str) -> dict[str, Any]:
    """Where *user_id*'s recall latency actually goes, per stage, as a p50 over the
    recent buffer.

    ``gatherWallMs`` is the ONLY concurrent-block figure additive with the
    sequential stages: ``lexicalMs`` and the three dense sub-stages run inside that
    one ``asyncio.gather`` and are elapsed-in-flight, so they oversum it by
    construction (``recall_timing``'s module docstring has the full identity).

    ``denseSkippedCount``/``rerankFailedCount`` are the fail-open degradations: a
    nonzero count means some of these samples measured a lexical-only or unranked
    pipeline, and the p50s describe that mixture rather than the intended one."""
    samples = _tenant_rows(_stage_splits, user_id)
    return {
        "count": len(samples),
        "p50MsByStage": {
            key: round(_percentile([s[key] for s in samples], 50), 1) for key in _STAGE_KEYS
        },
        "denseSkippedCount": sum(bool(s["denseSkipped"]) for s in samples),
        "rerankFailedCount": sum(bool(s["rerankFailed"]) for s in samples),
        "recent": samples[-10:][::-1],
    }


def _dense_leg_snapshot(user_id: str) -> dict[str, Any]:
    samples = _tenant_rows(_dense_legs, user_id)
    ratios = [s["rowsReturned"] / s["limitRequested"] for s in samples if s["limitRequested"] > 0]
    return {
        "count": len(samples),
        "avgFillRatio": round(sum(ratios) / len(ratios), 3) if ratios else 0.0,
        # Over-reports for a tenant whose embedded corpus is smaller than the
        # requested limit — see _DENSE_STARVED_BELOW's caveat, and maxRowsReturned.
        "starvedCount": sum(ratio < _DENSE_STARVED_BELOW for ratio in ratios),
        "starvedBelowRatio": _DENSE_STARVED_BELOW,
        "maxRowsReturned": max((s["rowsReturned"] for s in samples), default=0),
        "recent": samples[-10:][::-1],
    }


def _pool_fetch_snapshot(user_id: str) -> dict[str, Any]:
    """How much of the fused candidate pool survives the fetch filters, and how much
    of the loss ``memory_recall_overfetch`` wins back.

    ``backfilledRows`` is structurally 0 for a temporal-window recall: that branch
    fetches its own ``memory_temporal_pool`` depth and never reads past it, so no row
    can arrive from behind the pool head."""
    samples = _tenant_rows(_pool_fetches, user_id)
    dropped = [s["idsRequested"] - s["rowsFound"] for s in samples]
    return {
        "count": len(samples),
        "avgDropped": round(sum(dropped) / len(samples), 2) if samples else 0.0,
        "avgRowsReranked": (
            round(sum(s["rowsReranked"] for s in samples) / len(samples), 2) if samples else 0.0
        ),
        "backfilledRows": sum(s["backfilled"] for s in samples),
        "recent": samples[-10:][::-1],
    }


def _miss_snapshot(user_id: str) -> dict[str, Any]:
    misses = _tenant_rows(_misses, user_id)
    by_project: dict[str, int] = {}
    for m in misses:
        by_project[m["project"] or "(none)"] = by_project.get(m["project"] or "(none)", 0) + 1
    return {
        "count": len(misses),
        "byProject": by_project,
        "recent": misses[-10:][::-1],
    }


def reset_for_testing() -> None:
    _recalls.clear()
    _misses.clear()
    _dense_legs.clear()
    _pool_fetches.clear()
    _stage_splits.clear()
    _empty_recall_latches.clear()
    _last_recall.clear()
    recall_totals.reset_for_testing()


__all__ = [
    "record_recall",
    "record_dense_leg",
    "record_empty_recall_latch",
    "record_pool_fetch",
    "record_recall_stages",
    "note_recall_for_miss_detection",
    "recall_metrics_snapshot",
    "reset_for_testing",
]
