"""Bounded worker pool for the embedder service.

N dedicated worker threads (`embedder_workers`) share ONE in-process ONNX model
instance — ONNX releases the GIL during inference, so the threads truly run in
parallel. A `ThreadPoolExecutor` provides the threads; a lock-guarded in-flight
counter bounds the total accepted work to `workers + max_queue`. A request that
would exceed that is rejected with `QueueFull` (the app maps it to a 503) rather
than queued unboundedly, so a burst can't grow latency without limit or pin
every core. This replaces the old per-request `asyncio.to_thread` on the default
unbounded threadpool.

Each call also carries a required `op` label (e.g. "embed", "rerank") used to
track per-op count, queue-wait/exec latency percentiles, and last-completion
time for `/stats` (a self-report; rate derivation is a later sampler's job).
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, TypeVar

_T = TypeVar("_T")
_HISTORY_SIZE = 256


class QueueFull(Exception):
    """Raised when the pool is at capacity (running + queued) — signals a 503."""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Nearest-rank percentile of pre-sorted values. Caller guarantees non-empty."""
    n = len(sorted_vals)
    return sorted_vals[min(int(pct / 100 * n), n - 1)]


@dataclass(slots=True)
class _OpStats:
    count: int = 0
    queue_wait_ms: deque[float] = field(default_factory=lambda: deque(maxlen=_HISTORY_SIZE))
    exec_ms: deque[float] = field(default_factory=lambda: deque(maxlen=_HISTORY_SIZE))
    last_at: str | None = None


class WorkerPool:
    def __init__(self, workers: int, max_queue: int) -> None:
        self._workers = max(1, workers)
        # Total in-flight allowed = running workers + bounded backlog.
        self._capacity = self._workers + max(0, max_queue)
        self._executor = ThreadPoolExecutor(
            max_workers=self._workers, thread_name_prefix="embed-worker"
        )
        self._lock = threading.Lock()
        self._inflight = 0
        self._rejected = 0
        self._op_stats: dict[str, _OpStats] = {}

    async def run(self, fn: Callable[..., _T], *args: Any, op: str) -> _T:
        """Run `fn(*args)` on a worker thread, awaiting the result. Raises
        `QueueFull` immediately (no wait) when the pool is at capacity.

        Records `op`'s queue-wait/exec timing only after `fn` completes
        successfully — a rejected or failed call contributes no sample.
        """
        with self._lock:
            if self._inflight >= self._capacity:
                self._rejected += 1
                raise QueueFull
            self._inflight += 1
        submitted_at = time.perf_counter()

        def _timed() -> _T:
            started_at = time.perf_counter()
            result = fn(*args)
            queue_wait_ms = (started_at - submitted_at) * 1000
            exec_ms = (time.perf_counter() - started_at) * 1000
            self._record(op, queue_wait_ms, exec_ms)
            return result

        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._executor, _timed)
        finally:
            with self._lock:
                self._inflight -= 1

    def _record(self, op: str, queue_wait_ms: float, exec_ms: float) -> None:
        with self._lock:
            stats = self._op_stats.setdefault(op, _OpStats())
            stats.count += 1
            stats.queue_wait_ms.append(queue_wait_ms)
            stats.exec_ms.append(exec_ms)
            stats.last_at = _now_iso()

    def stats(self) -> dict[str, int]:
        with self._lock:
            inflight = self._inflight
            rejected = self._rejected
        return {
            "workers": self._workers,
            "capacity": self._capacity,
            "inflight": inflight,
            "rejected": rejected,
        }

    def metrics(self) -> dict[str, dict[str, Any]]:
        """Per-op count, queue-wait/exec percentiles, and last-completion time.

        Cumulative counters and gauges only — no derived rates; a later sampler
        computes those. Only ops with at least one successful run appear;
        the caller fills in the rest for ops it knows about but haven't run yet.
        """
        with self._lock:
            snapshot = {
                op: (s.count, sorted(s.queue_wait_ms), sorted(s.exec_ms), s.last_at)
                for op, s in self._op_stats.items()
            }
        return {
            op: {
                "count": count,
                "queueWaitMsP50": _percentile(queue_wait_ms, 50),
                "queueWaitMsP95": _percentile(queue_wait_ms, 95),
                "execMsP50": _percentile(exec_ms, 50),
                "execMsP95": _percentile(exec_ms, 95),
                "lastAt": last_at,
            }
            for op, (count, queue_wait_ms, exec_ms, last_at) in snapshot.items()
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
