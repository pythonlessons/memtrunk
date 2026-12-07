"""Per-stage latency decomposition for ``recall.py::recall``.

recall() was already timed end-to-end in two places — the eval harness's
boundary (``recall_ms`` / ``latency_ms``) and ``metrics.record_recall`` — but one
number cannot say WHICH stage a millisecond belongs to, so every optimization
argument about the recall pipeline rested on a model of the cost split rather
than a measurement of it. This module is that measurement: a per-call
accumulator recall() fills as it walks its stages, read by the eval harness (a
``recall_stages`` block per question row) and by
``memory/observability/recall_metrics.py``'s
tenant-keyed ring buffer (the Memory page).

Two hard contracts, both because recall is awaited inline on the proxy hot path
under a fail-open deadline:

- **Nothing here raises into recall().** ``stage()`` swallows its own
  bookkeeping errors (the timed block's own exception still propagates
  untouched), and with no collector active every call is a no-op.
- **Nothing here does I/O.** It is ``perf_counter()`` arithmetic into a dict —
  no DB work, no round trip, no allocation past one small object per recall.

CONCURRENCY SEMANTICS — read this before summing anything. recall() runs its
lexical leg and its dense leg inside ONE ``asyncio.gather``, so each leg's
figure is ELAPSED-IN-FLIGHT: from the start of its await to its completion,
INCLUDING time the leg sat descheduled while its sibling ran. Per-leg figures
therefore sum to MORE than the concurrent block really took, which is why that
block's own wall time is recorded separately as ``gather_wall``. Only
``gather_wall`` is additive with the sequential stages after it:

    total ~= gather_wall + concept + fusion + fetch_memories + rerank
             + reselect_embeddings + finalize + session_vote + temporal_boost

``lexical`` / ``query_embed`` / ``dense_parent`` / ``dense_chunk`` decompose what
happened INSIDE ``gather_wall`` and must never be added to that identity. The
three dense sub-stages are sequential within their own leg, so they do sum to
roughly the dense leg's own in-flight time.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

# The whole recall() call, so a reader can see how much of it the named stages
# actually account for.
TOTAL = "total"
# Wall time of the lexical-plus-dense `asyncio.gather` — the only concurrent-block
# figure additive with SEQUENTIAL_STAGES.
GATHER_WALL = "gather_wall"
# Elapsed-in-flight inside that gather: `lexical` alongside the three dense
# sub-stages, which are sequential within the dense leg.
CONCURRENT_STAGES = ("lexical", "query_embed", "dense_parent", "dense_chunk")
# Everything after the gather, in execution order.
SEQUENTIAL_STAGES = (
    "concept",
    "fusion",
    "fetch_memories",
    "rerank",
    "reselect_embeddings",
    "finalize",
    "session_vote",
    "temporal_boost",
)
STAGES = (TOTAL, GATHER_WALL, *CONCURRENT_STAGES, *SEQUENTIAL_STAGES)
# Stages that ``execute_mcp_recall`` times outside ``recall()``: the gate scoring and the rendering
# of the block. They stay out of ``STAGES``, so the service snapshot and ``as_row`` keep their keys.
GATE_SCORE = "gate_score"
RENDER = "render"
MCP_STAGES = (GATE_SCORE, RENDER)


class RecallStageTimings:
    """One recall() call's per-stage durations in milliseconds, plus the two
    fail-open degradations that silently change what a measurement MEANS.

    ``add`` accumulates rather than overwrites: a stage entered twice in one call
    reads as its total, never as its last visit.
    """

    __slots__ = ("durations", "dense_skipped", "rerank_failed")

    def __init__(self) -> None:
        self.durations: dict[str, float] = {}
        self.dense_skipped = False
        self.rerank_failed = False

    def add(self, stage_name: str, duration_ms: float) -> None:
        self.durations[stage_name] = self.durations.get(stage_name, 0.0) + duration_ms

    def as_row(self) -> dict[str, Any]:
        """snake_case shape for the eval harness's JSONL rows — every stage in
        ``STAGES`` always present (0.0 for one that didn't run this call, which
        is also its honest contribution) so a results file aggregates without
        per-row key checks."""
        return {
            **{f"{name}_ms": round(self.durations.get(name, 0.0), 2) for name in STAGES},
            "dense_skipped": self.dense_skipped,
            "rerank_failed": self.rerank_failed,
        }

    def as_ms(self) -> dict[str, float]:
        """Every stage of ``STAGES`` and ``MCP_STAGES`` to its milliseconds, to a microsecond.

        A stage that did not run reads 0.0. The keys carry no unit suffix."""
        return {name: round(self.durations.get(name, 0.0), 3) for name in (*STAGES, *MCP_STAGES)}


_current: ContextVar[RecallStageTimings | None] = ContextVar("recall_stage_timings", default=None)


@contextmanager
def collect_stages() -> Iterator[RecallStageTimings]:
    """Yield the collector every ``stage()`` inside this block records into,
    creating one unless an enclosing block already did — in which case both see
    the same object, which is how a caller that opens this around ``recall()``
    (the eval harness) reads recall()'s own split without recall() growing a
    parameter for it.

    Reuse also means a nested recall (the eval harness's evidence-loop hops)
    accumulates into whichever collector is outermost; wrap the one call whose
    split you want to read.
    """
    if (existing := _current.get()) is not None:
        yield existing
        return
    timings = RecallStageTimings()
    token = _current.set(timings)
    try:
        yield timings
    finally:
        _current.reset(token)


@contextmanager
def stage(stage_name: str) -> Iterator[None]:
    """Accumulate the wrapped block's elapsed time into the active collector's
    *stage_name*; a no-op when no collector is active. Records on the way out
    even when the block raises (the partial cost is real, and the rerank stage's
    fail-open path depends on it), and never lets its own bookkeeping surface as
    an exception."""
    if (timings := _current.get()) is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        try:
            timings.add(stage_name, (time.perf_counter() - started) * 1000)
        except Exception:  # noqa: BLE001 — instrumentation must never break recall
            pass


def mark_degraded(*, dense_skipped: bool = False, rerank_failed: bool = False) -> None:
    """Flag a fail-open degradation on the active collector: the dense stream was
    skipped (no embedder, or the query embed failed) or the cross-encoder rerank
    returned the unranked fused order (a reranker over
    ``embedder/_MAX_DOCS_PER_RERANK`` 422s, among other causes).

    Both are logged at warn level and nothing diffs logs, so an eval arm can run
    to completion looking clean while measuring a lexical-only or unranked
    pipeline. As a per-call flag on the row instead, such an arm is visibly
    invalid. Sticky (never cleared) and never raises."""
    try:
        if (timings := _current.get()) is None:
            return
        timings.dense_skipped = timings.dense_skipped or dense_skipped
        timings.rerank_failed = timings.rerank_failed or rerank_failed
    except Exception:  # noqa: BLE001 — instrumentation must never break recall
        pass


__all__ = [
    "TOTAL",
    "GATHER_WALL",
    "CONCURRENT_STAGES",
    "SEQUENTIAL_STAGES",
    "STAGES",
    "GATE_SCORE",
    "RENDER",
    "MCP_STAGES",
    "RecallStageTimings",
    "collect_stages",
    "stage",
    "mark_degraded",
]
