"""Call-start rate ceiling for the consolidation worker's digest LLM calls.

``consolidationMaxRequestsPerMinute`` spaces consecutive digest CALL-STARTS at least
``60 / max_rpm`` seconds apart, process-wide. Every attempt is paced, including a failover
retry onto the next candidate summarizer (``_run_with_failover``) — a retry costs the
upstream exactly as much as a first attempt, so exempting them would burst precisely when
the upstream is already refusing work.

POLARITY — and it is the OPPOSITE of the sibling spend knob, so read this before changing
either. Here ``<= 0`` and ``None`` both mean **UNLIMITED**: no pacing at all.
``dailyDigestSpendCapUsd`` reads a stored ``0`` as "unset, inherit the default", and a
spend cap of 0 would conceptually mean "spend nothing", i.e. fully blocked. The two zeros
therefore mean opposite things, which has already confused an admin reading the two knobs
side by side. Do not harmonise one to the other without moving BOTH the resolver and the
Pydantic bound (``ge=0.0`` here exists so a 0 meaning "unlimited" is accepted, not 422'd).

Ceiling only, never a floor: it delays call-starts, so the worker can run slower than
``max_rpm`` but never faster.
"""

from __future__ import annotations

import asyncio
import time

__all__ = ["RateLimiter", "limiter_for", "reset_for_testing"]


def _interval_for(max_rpm: float | None) -> float:
    return 60.0 / max_rpm if max_rpm is not None and max_rpm > 0 else 0.0


class RateLimiter:
    """Serializes digest call-starts so consecutive ones begin ``min_interval_seconds``
    apart. Reserves each slot under a lock *before* sleeping, so N concurrent waiters
    queue at distinct slots instead of all waking on the same one.

    A ``max_rpm`` of ``None`` or ``<= 0`` disables pacing entirely — ``acquire()`` then
    returns immediately without even taking the lock, which is what makes an unlimited
    instance stateless and free to share.
    """

    def __init__(self, max_rpm: float | None = None) -> None:
        self._min_interval = _interval_for(max_rpm)
        self._next_allowed = 0.0
        self._lock = asyncio.Lock()

    @property
    def min_interval_seconds(self) -> float:
        return self._min_interval

    async def acquire(self) -> float:
        """Block until the next digest call-start is allowed; return seconds waited."""
        if self._min_interval <= 0.0:
            return 0.0
        async with self._lock:
            now = time.monotonic()
            start = max(now, self._next_allowed)
            self._next_allowed = start + self._min_interval
            wait = start - now
        if wait <= 0.0:
            return 0.0
        await asyncio.sleep(wait)
        return wait


_limiter = RateLimiter()
_configured_max_rpm: float | None = None


def limiter_for(max_rpm: float | None) -> RateLimiter:
    """The process-wide digest limiter, rebuilt whenever *max_rpm* differs from the rate
    the live instance was built with.

    ``consolidationMaxRequestsPerMinute`` is admin-editable and re-read every tick, so the
    tick body calls this ONCE per tick — never once per item, where every call would see
    the same value and only the first could ever rebuild anyway.

    A rebuild RESETS the pacing clock, deliberately: ``_next_allowed`` was reserved under
    the old interval, and carrying it into a newly-raised rate would hold the first call of
    the new rate back for a gap the operator just removed. Passing the unchanged value is
    free — the live instance is returned untouched, so pacing state survives across ticks.
    """
    global _limiter, _configured_max_rpm
    if max_rpm != _configured_max_rpm:
        _limiter, _configured_max_rpm = RateLimiter(max_rpm), max_rpm
    return _limiter


def reset_for_testing() -> None:
    """Drop the process-wide limiter back to unlimited (conftest's autouse isolation).

    Without this every test that drives a real consolidation tick would inherit both the
    shipped 60 rpm pacing and the previous test's reserved ``_next_allowed`` slot, so a
    multi-session tick would sleep for real and a later test's FIRST digest could block on
    a slot reserved by an earlier one.
    """
    global _limiter, _configured_max_rpm
    _limiter, _configured_max_rpm = RateLimiter(), None
