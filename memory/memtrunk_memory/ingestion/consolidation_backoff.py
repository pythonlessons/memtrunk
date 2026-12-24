"""How long a digest job waits after a release, and which failures count as the same streak."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import asyncpg.exceptions
import sqlalchemy.exc

from ..repositories.consolidation_jobs import PAID_DEFER_REASONS
from .summarizer import SummarizerUnavailableError


def _seconds_until_next_utc_day(now: datetime | None = None) -> float:
    """Seconds from *now* (default: the real current UTC time) until the next UTC midnight —
    the ``release()`` defer for a budget-cap-hit skip: the daily spend bucket
    (``digest_spend``, keyed by UTC calendar date) can't free up before its day rolls, so any
    shorter defer would just re-hit the same cap on the next tick. Accepts an explicit *now*
    so the boundary math is unit-testable without freezing the wall clock."""
    now = now or datetime.now(UTC)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (tomorrow - now).total_seconds()


def _fault_defer_sec(deferrals: int, gate_defer_sec: float, max_defer_sec: float) -> float:
    """Exponential backoff for a fault-kind ``release()``: ``min(gate_defer_sec
    * 2**deferrals, max_defer_sec)``, the same shape as ``fail()``'s own attempt backoff. *deferrals*
    is the job's CURRENT (pre-release) count, so a persisting infra fault backs off across ticks
    instead of hammering the same short cadence forever; a deliberate release (gate_off/budget_cap)
    does not call this and keeps today's fixed cadence unchanged."""
    return min(gate_defer_sec * (2**deferrals), max_defer_sec)


def _unavailable_defer_sec(
    exc: SummarizerUnavailableError, deferrals: int, gate_defer_sec: float, max_defer_sec: float
) -> float:
    """Backoff for a ``summarizer_unavailable`` release: the server's own retry hint when it gave
    one (the gateway's daily spend cap names its reset), clamped to the same
    [``gate_defer_sec``, ``max_defer_sec``] window as every fault release so a hint can neither
    hammer the tick nor park the item past its bound. Monthly and token caps name no reset, so
    they take the ordinary exponential backoff."""
    if (hint := exc.retry_after_s) is None:
        return _fault_defer_sec(deferrals, gate_defer_sec, max_defer_sec)
    return min(max(hint, gate_defer_sec), max_defer_sec)


def _defer_streak(job: dict[str, Any], reason: str) -> int:
    """The job's pre-release consecutive-deferral count FOR *reason*. The reasons of
    ``PAID_DEFER_REASONS`` share one count, as ``release()`` stores it.

    ``deferrals`` is a per-reason streak that ``release()`` resets to 1 whenever the
    reason changes, so it is only meaningful paired with the ``lastDeferReason`` it was
    counted for: a job parked on 9 ``gate_off`` deferrals is at streak 0 for its first
    fault, not 9 — otherwise that first fault would jump straight to the backoff clamp
    and trip the recurring-fault alert on a single occurrence."""
    same_streak = PAID_DEFER_REASONS if reason in PAID_DEFER_REASONS else (reason,)
    return job["deferrals"] if job["lastDeferReason"] in same_streak else 0


def _is_connection_lost(exc: Exception) -> bool:
    """The asyncpg#1299 shape: a mid-operation connection loss surfaces as a bare
    ``sqlalchemy.exc.DBAPIError`` (asyncpg's ``_asyncpg_error_translate`` table has no
    mapping for ``ConnectionDoesNotExistError`` or its ``PostgresConnectionError``
    parent, so no more specific ``sqlalchemy.exc`` subclass ever applies) wrapping an
    ``asyncpg.exceptions.ConnectionDoesNotExistError`` as its ``.orig.__cause__``.
    Mirrors the host's request-path classification verbatim — kept
    local rather than shared, since this package may not import the host's utilities and
    a new cross-package leaf wasn't judged worth it for a two-call-site check.
    Deliberately narrow: a broad ``isinstance(exc, DBAPIError)`` would hide a genuine
    data-integrity bug behind indefinite fault-kind deferral instead of fixing this one."""
    return isinstance(exc, sqlalchemy.exc.DBAPIError) and isinstance(
        getattr(getattr(exc, "orig", None), "__cause__", None),
        asyncpg.exceptions.ConnectionDoesNotExistError,
    )
