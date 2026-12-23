"""Per-stage latency decomposition for ``recall.py::recall``, and one log line for each recall.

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
  untouched), and with no collector active ``stage()`` reads no clock.
- **Nothing here does I/O beyond one log call.** It is ``perf_counter()`` arithmetic
  into a dict — no DB work and no round trip. ``recall_line`` logs once per request.

COLLECTORS. Each ``recall()`` records into its own collector (``collect_recall``), so
the ring buffer gets one split per call. ``recall_line`` sits on each entry point and
collects the whole request. A collector adds its numbers to the enclosing one on the
way out, so a caller of ``collect_stages()`` reads the sum of all calls inside it.

THE LINE is ``[memory] recall timing <entry> name=number ...``. It holds numbers and a
fixed label only: no query, memory text, user, session, project or error text. It is
written when a ``recall()`` ran, or when the request failed, hit its deadline, got no place in
time or was cancelled.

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

``pool_wait`` and ``executor_wait`` happen INSIDE other stages. Never add them to a
sum. Concurrent calls each add their own wait, so a wait can exceed ``request``.

``place_wait`` is the wait of a ``recall()`` for its place (``recall_places``). It passes before the
search starts, so ``total`` does not hold it.
"""

from __future__ import annotations

import asyncio
import functools
import time
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, TypeVar, cast

from .platform.logs import logger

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
# Stages that only the log line reads. They stay out of ``STAGES`` for the same reason.
REQUEST = "request"
SCOPE = "scope"
SELECT = "select"
POOL_WAIT = "pool_wait"
EXECUTOR_WAIT = "executor_wait"
PLACE_WAIT = "place_wait"
# The fields of the log line, in their fixed order.
LINE_STAGES = (
    REQUEST,
    SCOPE,
    *STAGES,
    *MCP_STAGES,
    SELECT,
    POOL_WAIT,
    EXECUTOR_WAIT,
    PLACE_WAIT,
)
# Line name to collector attribute. No line name holds "failed" or "skipped", so a log search for
# either word does not find a healthy recall.
LINE_NUMBERS = {
    "recalls": "recalls",
    "pool_checkouts": "pool_checkouts",
    "rows": "rows",
    "dense_skip": "dense_skipped",
    "rerank_fail": "rerank_failed",
    "fail": "failed",
    "deadline": "deadline",
    "cancel": "cancelled",
    "busy": "busy",
}

Entry = Literal["block", "hop", "mcp", "admin", "recall"]

_T = TypeVar("_T")
_AsyncFunc = TypeVar("_AsyncFunc", bound=Callable[..., Coroutine[Any, Any, Any]])


class RecallStageTimings:
    """The per-stage durations in milliseconds, the counts and the outcome flags of one collector.

    ``add`` accumulates rather than overwrites: a stage entered twice in one call
    reads as its total, never as its last visit.
    """

    __slots__ = ("durations", *LINE_NUMBERS.values())

    def __init__(self) -> None:
        self.durations: dict[str, float] = {}
        self.recalls = 0
        self.pool_checkouts = 0
        self.rows = 0
        self.dense_skipped = False
        self.rerank_failed = False
        self.failed = False
        self.deadline = False
        self.cancelled = False
        self.busy = False

    def add(self, stage_name: str, duration_ms: float) -> None:
        self.durations[stage_name] = self.durations.get(stage_name, 0.0) + duration_ms

    def absorb(self, inner: RecallStageTimings) -> None:
        """Add the durations and counts of *inner* to this collector, and keep each set flag."""
        for stage_name, duration_ms in inner.durations.items():
            self.add(stage_name, duration_ms)
        self.recalls += inner.recalls
        self.pool_checkouts += inner.pool_checkouts
        self.rows += inner.rows
        self.dense_skipped |= inner.dense_skipped
        self.rerank_failed |= inner.rerank_failed
        self.failed |= inner.failed
        self.deadline |= inner.deadline
        self.cancelled |= inner.cancelled
        self.busy |= inner.busy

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
_in_line: ContextVar[bool] = ContextVar("recall_in_line", default=False)


@contextmanager
def _activate(timings: RecallStageTimings) -> Iterator[None]:
    token = _current.set(timings)
    try:
        yield
    finally:
        _current.reset(token)


def _absorb(outer: RecallStageTimings | None, inner: RecallStageTimings) -> None:
    if outer is None:
        return
    try:
        outer.absorb(inner)
    except Exception:  # noqa: BLE001 — instrumentation must never break recall
        pass


@contextmanager
def collect_stages() -> Iterator[RecallStageTimings]:
    """Yield the collector every ``stage()`` inside this block records into,
    creating one unless an enclosing block already did. A caller that opens this
    around ``recall()`` (the eval harness) reads recall()'s split without recall()
    growing a parameter for it.

    A ``recall()`` inside the block adds its numbers when it ends, so several calls
    read as their sum. Wrap the one call whose split you want to read.
    """
    if (existing := _current.get()) is not None:
        yield existing
        return
    timings = RecallStageTimings()
    with _activate(timings):
        yield timings


@contextmanager
def collect_recall() -> Iterator[RecallStageTimings]:
    """Yield a new collector for one ``recall()``, and add it to the enclosing one on the way out,
    also after an error or a cancel."""
    outer = _current.get()
    timings = RecallStageTimings()
    timings.recalls = 1
    try:
        with _activate(timings):
            yield timings
    finally:
        _absorb(outer, timings)


@contextmanager
def recall_line(entry: Entry) -> Iterator[None]:
    """Log one timing line for the recalls of this block. A block inside another one does nothing."""
    if _in_line.get():
        yield
        return
    outer = _current.get()
    timings = RecallStageTimings()
    marker = _in_line.set(True)
    started = time.perf_counter()
    try:
        with _activate(timings):
            yield
    except asyncio.CancelledError:
        timings.cancelled = True
        raise
    except Exception:
        timings.failed = True
        raise
    finally:
        _in_line.reset(marker)
        try:
            timings.add(REQUEST, (time.perf_counter() - started) * 1000)
            _absorb(outer, timings)
            stopped = timings.deadline or timings.cancelled or timings.busy
            if timings.recalls or timings.failed or stopped:
                logger.info(_render_line(entry, timings))
        except Exception:  # noqa: BLE001 — instrumentation must never break recall
            pass


def _render_line(entry: Entry, timings: RecallStageTimings) -> str:
    durations = (f"{name}_ms={timings.durations.get(name, 0.0):.2f}" for name in LINE_STAGES)
    numbers = (f"{name}={int(getattr(timings, attr))}" for name, attr in LINE_NUMBERS.items())
    return " ".join(["[memory] recall timing", entry, *durations, *numbers])


def lined(entry: Entry) -> Callable[[_AsyncFunc], _AsyncFunc]:
    """Run the decorated coroutine function inside ``recall_line(entry)``."""

    def decorate(func: _AsyncFunc) -> _AsyncFunc:
        @functools.wraps(func)
        async def run(*args: Any, **kwargs: Any) -> Any:
            with recall_line(entry):
                return await func(*args, **kwargs)

        return cast(_AsyncFunc, run)

    return decorate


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


@contextmanager
def queue_wait(call: Callable[[], _T]) -> Iterator[Callable[[], _T]]:
    """Yield *call* for a thread pool, and record the time until it starts as ``EXECUTOR_WAIT``.

    The collector is written when the block ends, on the caller's thread. A call that never
    started, for example after a cancel, waited for the whole block. With no open collector,
    *call* comes back unchanged."""
    if (timings := _current.get()) is None:
        yield call
        return
    started: float | None = None

    def start() -> _T:
        nonlocal started
        started = time.perf_counter()
        return call()

    submitted = time.perf_counter()
    try:
        yield start
    finally:
        try:
            began = time.perf_counter() if started is None else started
            timings.add(EXECUTOR_WAIT, (began - submitted) * 1000)
        except Exception:  # noqa: BLE001 — instrumentation must never break recall
            pass


def count_pool_checkout() -> None:
    """Count one connection that the pool handed out. A no-op when no collector is active."""
    try:
        if (timings := _current.get()) is not None:
            timings.pool_checkouts += 1
    except Exception:  # noqa: BLE001 — instrumentation must never break recall
        pass


def mark_outcome(*, failed: bool = False, deadline: bool = False, busy: bool = False) -> None:
    """Flag on the active collector that a recall failed, hit its deadline or got no place in
    time. Sticky."""
    try:
        if (timings := _current.get()) is None:
            return
        timings.failed = timings.failed or failed
        timings.deadline = timings.deadline or deadline
        timings.busy = timings.busy or busy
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
    "REQUEST",
    "SCOPE",
    "SELECT",
    "POOL_WAIT",
    "EXECUTOR_WAIT",
    "PLACE_WAIT",
    "LINE_STAGES",
    "LINE_NUMBERS",
    "Entry",
    "RecallStageTimings",
    "collect_stages",
    "collect_recall",
    "recall_line",
    "lined",
    "stage",
    "queue_wait",
    "count_pool_checkout",
    "mark_outcome",
    "mark_degraded",
]
