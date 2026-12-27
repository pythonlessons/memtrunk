"""In-process TTL cache for the GLOBAL enrichment backlog count (UI page-load perf).

enrichment_backlog (repositories/stats.py) is a global
worker-pipeline metric — not scoped to any one user. It counts the backlog that the
enrichment worker can select, not every captured turn: turns under the content floor, turns of a
project with memory off and turns of a user whose memory is off do not count. Called
from GET /api/memory/overview on every page load, recomputing that count per
request is wasted work: the backlog only moves as fast as the enrichment worker's
tick, so a short TTL cache serves every request inside one window from memory. A turn that
retention would delete again does not count either.
"""

from __future__ import annotations

import asyncio
import time
from typing import Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.retention_skip import deleted_by_retention
from ..repositories.stats import enrichment_backlog
from .enrichment import _cascade_disabled_pairs, effective_min_content_chars

_TTL_SECONDS: Final[float] = 60.0

_cached_value: int | None = None
_cached_at: float = 0.0
_lock = asyncio.Lock()


async def get_enrichment_backlog(sm: async_sessionmaker[AsyncSession]) -> int:
    """Cached global enrichment backlog count, recomputed at most once per TTL.

    A plain time-guarded check first (the fast path — no lock on a hit), then a
    lock-guarded re-check-and-recompute on a miss so concurrent overview requests
    racing a cold/expired cache recompute the count once, not once each
    (thundering-herd guard).
    """
    global _cached_value, _cached_at
    if _cached_value is not None and time.monotonic() - _cached_at < _TTL_SECONDS:
        return _cached_value
    async with _lock:
        if _cached_value is not None and time.monotonic() - _cached_at < _TTL_SECONDS:
            return _cached_value
        floor = effective_min_content_chars()
        pairs = await _cascade_disabled_pairs(sm, min_content_chars=floor)
        skip = await deleted_by_retention(sm)
        _cached_value = await enrichment_backlog(
            sm, exclude_pairs=pairs, min_content_chars=floor, skip=skip
        )
        _cached_at = time.monotonic()
        return _cached_value


def reset_for_testing() -> None:
    """Clear the cached value so the next call recomputes (test isolation)."""
    global _cached_value, _cached_at
    _cached_value = None
    _cached_at = 0.0


__all__ = ["get_enrichment_backlog", "reset_for_testing"]
