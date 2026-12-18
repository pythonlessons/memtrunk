"""Monotonic per-user recall totals: the denominator behind the probable-miss count.

The ring buffers of ``recall_metrics`` hold at most 100 recalls and 50 misses, so they cannot give
a rate. This module counts every recall and every probable miss of one user without a limit. A
count is two integer additions on the hot path and no I/O.

The counts survive a restart. A background loop (``start_flush``) writes the counts of this
process to ``memory_recall_total`` every ``_FLUSH_INTERVAL_SEC`` seconds and once more at
shutdown. Each write adds a delta with one atomic upsert, so concurrent workers never lose or
double a count. ``totals`` returns the stored value that the caller read from the database plus
the delta that this process has not written yet.

What still resets or lags:

* A crash loses the delta of at most one interval.
* A reader sees the unflushed delta of its own process only. The delta of another worker appears
  after that worker flushes, so a total lags by at most one interval.
* A flush that fails keeps its delta and joins the next flush. A flush that dies after the commit
  and before the reply can count that delta twice. The window is one round trip.
* The caller reads the stored value first and the local delta second. A flush that lands between
  the two reads makes the total too low for one read. The total is too high only if a read sees
  the committed row before the flush task handles the commit reply. That window is one round trip.
* The ring of the last 50 probable misses stays in memory. It resets on restart.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import recall_total
from ..shared.models import MemoryRecallTotal
from ..shared.platform.clock import now_iso
from ..shared.platform.logs import logger

_FLUSH_INTERVAL_SEC = 10.0


@dataclass(slots=True)
class _Delta:
    """The counts of one user that this process has not written to the database yet."""

    since: str
    recalls: int = 0
    misses: int = 0


_pending: dict[str, _Delta] = {}
_in_flight: dict[str, _Delta] = {}
_flush_task: asyncio.Task[None] | None = None
_flush_stop: asyncio.Event | None = None
_flush_sm: async_sessionmaker[AsyncSession] | None = None


def _delta(user_id: str) -> _Delta:
    if (delta := _pending.get(user_id)) is None:
        _pending[user_id] = delta = _Delta(since=now_iso())
    return delta


def count_recall(user_id: str) -> None:
    """Count one recall of *user_id* that ran the recall pipeline."""
    _delta(user_id).recalls += 1


def count_probable_miss(user_id: str) -> None:
    """Count one probable retrieval miss of *user_id*."""
    _delta(user_id).misses += 1


def totals(user_id: str, persisted: MemoryRecallTotal | None = None) -> dict[str, Any]:
    """The totals fields of one recall-metrics snapshot.

    *persisted* is the stored row that the caller read from the database just before. Without it
    the totals cover this process only. ``totalsSince`` is None while nothing has been counted
    for *user_id*.
    """
    recalls, misses, since = (
        (persisted.totalRecalls, persisted.totalProbableMisses, persisted.since)
        if persisted
        else (0, 0, None)
    )
    for unflushed in (_in_flight, _pending):
        if delta := unflushed.get(user_id):
            recalls, misses, since = (
                recalls + delta.recalls,
                misses + delta.misses,
                since or delta.since,
            )
    return {"totalRecalls": recalls, "totalProbableMisses": misses, "totalsSince": since}


def _requeue() -> None:
    """Return the in-flight deltas to the pending ones. The in-flight delta is the older one."""
    for user_id, delta in _in_flight.items():
        if (newer := _pending.get(user_id)) is None:
            _pending[user_id] = delta
            continue
        newer.recalls += delta.recalls
        newer.misses += delta.misses
        newer.since = delta.since
    _in_flight.clear()


async def flush_totals(sm: async_sessionmaker[AsyncSession]) -> None:
    """Write every unflushed delta to the database in one transaction, then forget it.

    The in-flight deltas are forgotten right after the commit returns, before the session closes.
    A read in the close gap therefore never counts a committed delta twice. A count that arrives
    while the write runs stays pending for the next flush. A write that fails returns its deltas
    to the pending set, so the next flush retries them. A flush that starts while another one runs
    does nothing. The background loop is the only caller in production.
    """
    if _in_flight or not _pending:
        return
    _in_flight.update(_pending)
    _pending.clear()
    try:
        async with sm() as session:
            await recall_total.add_totals(
                session, [(uid, d.recalls, d.misses, d.since) for uid, d in _in_flight.items()]
            )
            await session.commit()
            _in_flight.clear()
    except Exception as exc:  # noqa: BLE001 - the deltas return to pending and the next flush retries
        logger.warn(f"[RecallTotals] flush failed ({type(exc).__name__}), will retry")
    finally:
        _requeue()


async def _flush_loop(sm: async_sessionmaker[AsyncSession], stop: asyncio.Event) -> None:
    while True:
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), _FLUSH_INTERVAL_SEC)
            return
        await flush_totals(sm)


def start_flush(sm: async_sessionmaker[AsyncSession]) -> None:
    """Flush the counts of this process through *sm* every ``_FLUSH_INTERVAL_SEC`` seconds.

    Call from the running event loop. A second call while the loop runs does nothing.
    """
    global _flush_task, _flush_stop, _flush_sm
    if _flush_task is not None:
        return
    _flush_sm, _flush_stop = sm, asyncio.Event()
    _flush_task = asyncio.create_task(_flush_loop(sm, _flush_stop))


async def stop_flush() -> None:
    """Stop the loop and write what is still pending.

    The loop is never cancelled, so a flush that runs finishes first. Counts that the final flush
    cannot write are logged and dropped. A process that never started the loop makes this a no-op.
    """
    global _flush_task, _flush_stop, _flush_sm
    task, stop, sm = _flush_task, _flush_stop, _flush_sm
    if task is None or stop is None or sm is None or stop.is_set():
        return
    stop.set()
    try:
        await asyncio.wait({task})
        await flush_totals(sm)
        if _pending:
            logger.warn(f"[RecallTotals] dropped unwritten counts of {len(_pending)} user(s)")
            _pending.clear()
    finally:
        _flush_task, _flush_stop, _flush_sm = None, None, None


def reset_for_testing() -> None:
    global _flush_task, _flush_stop, _flush_sm
    if _flush_task is not None and not _flush_task.done():
        with suppress(RuntimeError):  # the loop of the task is already closed
            _flush_task.cancel()
    _flush_task, _flush_stop, _flush_sm = None, None, None
    _pending.clear()
    _in_flight.clear()
