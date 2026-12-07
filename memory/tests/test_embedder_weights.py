"""Tests for the adaptive per-endpoint routing weight
(memory/clients/embedder_weights.py): the latency EMA, the derived
adaptive_weight(), the admin-tunable smoothing factor, and concurrent-access
safety under real OS threads (mirrors _EndpointPool.call's dedicated
executor, where up to memory_recall_executor_workers real threads can call
record_call_latency() on this shared module state at once)."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tests.settings_support import reset_settings_caches
from memtrunk_memory.clients import embedder_weights


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    reset_settings_caches()
    embedder_weights.reset_weights_for_testing()
    yield
    embedder_weights.reset_weights_for_testing()
    reset_settings_caches()


class TestAdaptiveWeight:
    def test_defaults_to_neutral_before_any_observation(self):
        assert embedder_weights.adaptive_weight("http://never-called") == 1.0

    def test_a_fast_endpoint_gets_a_larger_weight_than_a_slow_one(self):
        embedder_weights.record_call_latency("http://fast", 0.01)
        embedder_weights.record_call_latency("http://slow", 1.0)
        fast = embedder_weights.adaptive_weight("http://fast")
        slow = embedder_weights.adaptive_weight("http://slow")
        assert fast > slow

    def test_weight_is_capped_at_the_maximum(self):
        embedder_weights.record_call_latency("http://instant", 0.0)
        assert embedder_weights.adaptive_weight("http://instant") == pytest.approx(1000.0)


class TestRecordCallLatencyEma:
    def test_first_observation_seeds_the_ema_directly(self, monkeypatch):
        monkeypatch.setattr(
            embedder_weights, "effective_embedder_adaptive_weight_smoothing", lambda: 0.2
        )
        embedder_weights.record_call_latency("http://a", 0.5)
        assert embedder_weights.adaptive_weight("http://a") == pytest.approx(1.0 / 0.5)

    def test_subsequent_observation_blends_at_the_live_smoothing_factor(self, monkeypatch):
        monkeypatch.setattr(
            embedder_weights, "effective_embedder_adaptive_weight_smoothing", lambda: 0.5
        )
        embedder_weights.record_call_latency("http://a", 1.0)  # seeds EMA = 1.0
        embedder_weights.record_call_latency("http://a", 0.0)  # 0.5*0.0 + 0.5*1.0 = 0.5
        assert embedder_weights.adaptive_weight("http://a") == pytest.approx(1.0 / 0.5)

    def test_negative_elapsed_is_ignored_and_never_recorded(self):
        embedder_weights.record_call_latency("http://a", -1.0)
        assert embedder_weights.adaptive_weight("http://a") == 1.0  # still neutral

    def test_reset_for_testing_clears_all_state(self):
        embedder_weights.record_call_latency("http://a", 0.01)
        assert embedder_weights.adaptive_weight("http://a") != 1.0
        embedder_weights.reset_weights_for_testing()
        assert embedder_weights.adaptive_weight("http://a") == 1.0


class _ConcurrencyProbe:
    """Counts how many threads are simultaneously inside the widened window
    _WidenedDict.get() below brackets."""

    def __init__(self) -> None:
        self._probe_lock = threading.Lock()
        self._current = 0
        self.max_seen = 0

    def enter(self) -> None:
        with self._probe_lock:
            self._current += 1
            self.max_seen = max(self.max_seen, self._current)

    def exit(self) -> None:
        with self._probe_lock:
            self._current -= 1


class _WidenedDict(dict):
    """Drop-in for embedder_weights._ema_latency_sec that widens the
    lock-protected critical section with a real sleep inside get() -- while
    _lock is correctly held around this call (record_call_latency's only dict
    access under the lock is exactly this .get(), then a __setitem__), no
    other thread can enter this window no matter how wide it is; if the lock
    were broken, threads would pile up inside it, which the probe observes
    directly."""

    def __init__(self, probe: _ConcurrencyProbe) -> None:
        super().__init__()
        self._probe = probe

    def get(self, key: Any, default: Any = None) -> Any:
        self._probe.enter()
        try:
            time.sleep(0.005)
            return super().get(key, default)
        finally:
            self._probe.exit()


class TestConcurrentAccess:
    """Mirrors the host application's in-flight tracker's threading.Lock precedent this
    module follows — a lost update here would silently corrupt the routing
    signal, a real correctness bug rather than a style nit (see the module
    docstring's contrast with the host circuit breaker's lock-free design)."""

    def test_record_call_latency_serializes_under_real_thread_concurrency(self, monkeypatch):
        """Proves embedder_weights._lock actually serializes access to the
        shared EMA state -- not just that the final value looks plausible (an
        EMA has no conserved quantity a lost update would visibly violate in
        the outcome alone; a prior version of this test asserting only
        `adaptive_weight(url) > 0` passed even with the lock replaced by a
        no-op, since the real critical section is far shorter than the OS
        thread-switch interval and no real preemption ever landed inside it).

        Widens the lock-protected critical section with a real sleep injected
        into the dict get() call inside it, then counts how many threads are
        ever simultaneously inside that window -- a correct lock forces that
        count to 1 regardless of how wide the window is; a broken lock lets
        threads pile up inside it, which test_the_concurrency_probe_actually_
        detects_a_broken_lock below confirms this same setup would catch.
        """
        embedder_weights.reset_weights_for_testing()
        probe = _ConcurrencyProbe()
        monkeypatch.setattr(embedder_weights, "_ema_latency_sec", _WidenedDict(probe))

        def _call(i: int) -> None:
            embedder_weights.record_call_latency("http://concurrency-probe", 0.05 + i * 0.001)

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(_call, range(64)))

        assert probe.max_seen == 1, (
            f"expected the lock to serialize every access to the widened window, "
            f"but {probe.max_seen} threads were inside it at once"
        )

    def test_the_concurrency_probe_actually_detects_a_broken_lock(self, monkeypatch):
        """Anti-vacuity companion (this project's own testing convention: a
        detector must be proven to fire): neutralizes the real lock and
        confirms the probe above WOULD go red -- proving the prior test can
        actually detect the regression it claims to guard against, rather
        than passing regardless of whether the lock does anything."""
        embedder_weights.reset_weights_for_testing()
        probe = _ConcurrencyProbe()
        monkeypatch.setattr(embedder_weights, "_ema_latency_sec", _WidenedDict(probe))
        monkeypatch.setattr(embedder_weights, "_lock", contextlib.nullcontext())

        def _call(i: int) -> None:
            embedder_weights.record_call_latency("http://concurrency-probe", 0.05 + i * 0.001)

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(_call, range(64)))

        assert probe.max_seen > 1, (
            "expected overlapping access once the lock is neutralized -- if this "
            "assertion fails, the probe above cannot actually detect a broken lock"
        )

    def test_concurrent_writes_to_different_urls_are_independent(self):
        results: dict[str, float] = {}
        results_lock = threading.Lock()

        def _record(url: str) -> None:
            for _ in range(100):
                embedder_weights.record_call_latency(url, 0.02)
            with results_lock:
                results[url] = embedder_weights.adaptive_weight(url)

        urls = [f"http://ep-{i}" for i in range(8)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_record, urls))

        assert len(results) == len(urls)
        assert all(weight > 0 for weight in results.values())


class TestEffectiveSmoothingFactor:
    async def _set_admin(self, **settings: float) -> None:
        from memtrunk_memory.shared.knob_store import set_knobs

        await set_knobs(settings)

    def test_defaults_to_the_env_value_when_unset(self, monkeypatch):
        monkeypatch.setenv("MEMORY_EMBEDDER_ADAPTIVE_WEIGHT_SMOOTHING", "0.35")
        reset_settings_caches()
        smoothing = embedder_weights.effective_embedder_adaptive_weight_smoothing()
        assert smoothing == pytest.approx(0.35)

    def test_admin_override_wins_over_the_env_default(self, db_engine, monkeypatch):
        monkeypatch.setenv("MEMORY_EMBEDDER_ADAPTIVE_WEIGHT_SMOOTHING", "0.35")
        reset_settings_caches()
        asyncio.run(self._set_admin(memoryEmbedderAdaptiveWeightSmoothing=0.9))
        smoothing = embedder_weights.effective_embedder_adaptive_weight_smoothing()
        assert smoothing == pytest.approx(0.9)

    def test_clamps_an_out_of_range_admin_value_below_the_floor(self, db_engine):
        asyncio.run(self._set_admin(memoryEmbedderAdaptiveWeightSmoothing=-5.0))
        assert embedder_weights.effective_embedder_adaptive_weight_smoothing() == 0.01

    def test_clamps_an_out_of_range_admin_value_above_the_ceiling(self, db_engine):
        asyncio.run(self._set_admin(memoryEmbedderAdaptiveWeightSmoothing=5.0))
        assert embedder_weights.effective_embedder_adaptive_weight_smoothing() == 1.0
