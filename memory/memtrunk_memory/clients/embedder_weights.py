"""MemTrunk-original: per-endpoint adaptive routing weight derived from real call
latency. In-memory only, per-process/per-worker -- resets on restart,
independent under blue-green and multi-worker topology (same
characteristic as the host application's circuit breaker and in-flight tracker). Tracks
REAL embed/rerank call duration -- distinct from embedder_health.latencyMs (the
/healthz idle-probe round-trip).

Thread-safety note: unlike the host application's circuit breaker's lock-free design (safe
there only because its callers never yield mid-check under asyncio), _EndpointPool.call()
below runs inside the dedicated ThreadPoolExecutor -- up to
memory_recall_executor_workers REAL OS threads can call record_call_latency()
concurrently on this module's single shared state. A lost update here would
silently corrupt the routing signal, a correctness bug, not a style nit -- hence
the threading.Lock, mirroring the host application's in-flight tracker's own precedent.
"""

from __future__ import annotations

import threading

from ..shared.runtime_config import float_setting, get_settings

_lock = threading.Lock()
_ema_latency_sec: dict[str, float] = {}

_DEFAULT_WEIGHT = 1.0
_MIN_LATENCY_SEC = 0.001
_MAX_ADAPTIVE_WEIGHT = 1000.0


def effective_embedder_adaptive_weight_smoothing() -> float:
    """EMA smoothing factor (alpha) for record_call_latency's blend below —
    admin-tunable via the memoryEmbedderAdaptiveWeightSmoothing knob, env default
    Settings.memory_embedder_adaptive_weight_smoothing."""
    return float_setting(
        "memoryEmbedderAdaptiveWeightSmoothing",
        env_default=get_settings().memory_embedder_adaptive_weight_smoothing,
        lo=0.01,
        hi=1.0,
    )


def record_call_latency(url: str, elapsed_sec: float) -> None:
    """Fold one real embed/rerank call's wall-clock duration into *url*'s latency
    EMA. Called ONLY on the success path of _EndpointPool.call — a
    failed attempt must never feed the adaptive-weight signal, or a slow-to-fail
    endpoint would look artificially fast. The first observation seeds the EMA
    directly; every later one blends at the live smoothing factor."""
    if elapsed_sec < 0:
        return
    alpha = effective_embedder_adaptive_weight_smoothing()
    with _lock:
        prior = _ema_latency_sec.get(url)
        _ema_latency_sec[url] = (
            elapsed_sec if prior is None else alpha * elapsed_sec + (1 - alpha) * prior
        )


def adaptive_weight(url: str) -> float:
    """Routing weight for *url* derived from its observed latency EMA — a faster
    endpoint draws a proportionally larger share of weighted-random selections
    (1 / latency, so the same rough order of magnitude as a typical human-chosen
    pinned weight for realistic embed-call latencies). Neutral (_DEFAULT_WEIGHT)
    before any observation exists — a starting point, not a guarantee of an even
    split: a fast-answering sibling's adaptive weight (up to _MAX_ADAPTIVE_WEIGHT,
    reached at sub-millisecond latency) can quickly outweigh an unobserved
    endpoint's neutral default many times over, so traffic can skew toward
    whichever endpoint answered first rather than staying evenly split."""
    with _lock:
        ema = _ema_latency_sec.get(url)
    if ema is None:
        return _DEFAULT_WEIGHT
    return min(_MAX_ADAPTIVE_WEIGHT, 1.0 / max(ema, _MIN_LATENCY_SEC))


def reset_weights_for_testing() -> None:
    """Clear all EMA state — test isolation, mirrors reset_models_for_testing()."""
    with _lock:
        _ema_latency_sec.clear()


__all__ = [
    "adaptive_weight",
    "effective_embedder_adaptive_weight_smoothing",
    "record_call_latency",
    "reset_weights_for_testing",
]
