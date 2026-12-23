"""Repository for DigestSpendDaily rows (per-(userId, UTC-day) LLM-digest spend budget).

The durable, cross-instance spend counter behind the
consolidation worker's per-user daily digest budget. ``get_daily_cost`` is the
pre-flight read (raises on a DB error so the caller can fail toward NOT spending);
``add_daily_cost`` upsert-increments the estimated cost of the paid calls of one operation
into its (userId, bucketDay) bucket, also when that operation stored nothing. Rows hold only a running $ estimate + a count —
never prompt/credential content.

``reserve_daily_cost`` / ``adjust_daily_cost`` are the transaction components of the
durable attempt fence: the reserve is ONE guarded upsert, so the cap check and
the increment cannot be separated by a concurrent writer, and both run on the caller's
session so they commit or roll back with the fence row they belong to.

By default every ``add_daily_cost`` writes through. A worker process calls ``start_buffering``.
Then a charge only adds to an in-process total, and a background loop upserts each
(userId, bucketDay) row once per interval. A charge made inside a long caller transaction no
longer holds the shared row lock until that transaction commits. The reads
(``get_daily_cost`` and the guard of ``reserve_daily_cost``) count the buffered total, so a cap
check sees every charge of this process. All buffer state is touched from one event loop, with
no ``await`` between a read and its write, so it needs no lock.

A charge on a session from ``charging_session`` does not join the transaction of that session. It
waits in an in-process total until the session closes, and then it goes the way of a charge with
no session. So a rollback keeps the charge. The cap reads count it while it waits.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager, suppress
from typing import Any

from sqlalchemy import case, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform import clock
from ..shared.models import DigestSpendDaily
from ..shared.platform.logs import logger

_FLUSH_INTERVAL_SEC = 5.0

_buffering = False
_pending: dict[tuple[str, str], tuple[float, int]] = {}
_flush_sm: async_sessionmaker[AsyncSession] | None = None
_flush_task: asyncio.Task[None] | None = None
_flush_stop: asyncio.Event | None = None
# The charges of the open charging sessions. Each one stays here until its write ends.
_deferred: dict[tuple[str, str], tuple[float, int]] = {}
# The key of ``session.info`` that marks a charging session.
_HELD = "digest_spend_held"

_Charges = list[tuple[tuple[str, str], float]]


def _buffered_cost(user_id: str, bucket_day: str) -> float:
    key = (user_id, bucket_day)
    return _pending.get(key, (0.0, 0))[0] + _deferred.get(key, (0.0, 0))[0]


def _add(
    totals: dict[tuple[str, str], tuple[float, int]], key: tuple[str, str], cost: float
) -> None:
    total, count = totals.get(key, (0.0, 0))
    totals[key] = (total + cost, count + 1)


def _release(key: tuple[str, str], cost: float) -> None:
    total, count = _deferred[key]
    if count > 1:
        _deferred[key] = (total - cost, count - 1)
    else:
        del _deferred[key]


class SpendBucketMissingError(LookupError):
    """A settle found no bucket row to correct: the reservation it must adjust is gone."""


async def get_daily_cost(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    bucket_day: str,
    session: AsyncSession | None = None,
) -> float:
    """Return *user_id*'s accumulated estimated digest spend for *bucket_day* (0.0 if none).

    Includes spend that this process still buffers or holds for a charging session, so a cap
    check sees every charge made here whether or not it has reached the database. These totals
    are read before the database. A write that lands between the two reads can only make the
    result too high, never too low.

    Raises on a DB error — the worker's budget gate treats any lookup failure as
    over-cap (skip, never spend), so this must surface rather than silently return 0.

    *session*: when given, the read runs on it directly instead of opening a
    separate one — required whenever a caller (e.g. the adjudicator) is invoked while
    mid-transaction on a shared session; see `session_memory.get_semantic_facts`'
    docstring for why this is a correctness requirement under the SQLite test engine.
    """
    buffered = _buffered_cost(user_id, bucket_day)
    stmt = select(DigestSpendDaily.costUsd).where(
        DigestSpendDaily.userId == user_id, DigestSpendDaily.bucketDay == bucket_day
    )
    if session is not None:
        cost = await session.scalar(stmt)
    else:
        async with sm() as owned:
            cost = await owned.scalar(stmt)
    return float(cost or 0.0) + buffered


async def _upsert(
    session: AsyncSession, user_id: str, bucket_day: str, cost_usd: float, digest_count: int
) -> None:
    insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
    stmt = insert(DigestSpendDaily).values(
        userId=user_id,
        bucketDay=bucket_day,
        costUsd=cost_usd,
        digestCount=digest_count,
        updatedAt=clock.now_iso(),
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=[DigestSpendDaily.userId, DigestSpendDaily.bucketDay],
        set_={
            "costUsd": DigestSpendDaily.costUsd + stmt.excluded["costUsd"],
            "digestCount": DigestSpendDaily.digestCount + stmt.excluded["digestCount"],
            "updatedAt": stmt.excluded["updatedAt"],
        },
    )
    await session.execute(stmt)


async def add_daily_cost(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    bucket_day: str,
    cost_usd: float,
    session: AsyncSession | None = None,
) -> None:
    """Upsert-increment the estimated cost of one operation into its (userId, bucketDay)
    bucket (costUsd += cost, digestCount += 1), mirroring compression_estimate.record_estimate.
    The operation can be a digest, a failed digest or one synthesis or adjudicator call.

    While buffering is on (`start_buffering`) the charge only joins the in-process total. The
    call returns at once and touches neither the database nor *session*. `flush_pending` writes it.

    *session*: when given (and buffering is off), the upsert flushes onto it and the CALLER
    commits, joining the caller's shared transaction (see `get_daily_cost`'s docstring for why).
    When omitted (default), unchanged: its own session + commit. A session from
    `charging_session` is different: the call does not touch the database, and the charge is
    written after that session closes.
    """
    key = (user_id, bucket_day)
    if _buffering:
        _add(_pending, key, cost_usd)
        return
    if session is not None:
        if (held := session.info.get(_HELD)) is None:
            await _upsert(session, user_id, bucket_day, cost_usd, 1)
        else:
            held.append((key, cost_usd))
            _add(_deferred, key, cost_usd)
        return
    async with sm() as owned:
        await _upsert(owned, user_id, bucket_day, cost_usd, 1)
        await owned.commit()


async def _write_held(sm: async_sessionmaker[AsyncSession], held: _Charges) -> None:
    try:
        while held:
            (user_id, bucket_day), cost = held[0]
            try:
                await add_daily_cost(sm, user_id=user_id, bucket_day=bucket_day, cost_usd=cost)
            except Exception as exc:  # noqa: BLE001 - a charge failure must not fail the caller
                logger.warn(f"[DigestSpend] spend accounting failed: {type(exc).__name__}")
            finally:
                _release(*held.pop(0))
    finally:
        # A cancel ends the loop early. The charges that it did not reach leave the total too.
        while held:
            _release(*held.pop(0))


async def finish_despite_cancel(write: Coroutine[Any, Any, None]) -> None:
    """Run *write* to its end, also when the caller is cancelled. The cancel then goes on.

    Use it for a charge, which a cancel must not remove. A second cancel ends the write.
    """
    task = asyncio.ensure_future(write)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await task
        except Exception as exc:  # noqa: BLE001 - a failed write must not replace the cancel
            logger.warn(f"[DigestSpend] spend accounting failed: {type(exc).__name__}")
        raise


@asynccontextmanager
async def charging_session(sm: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    """A session like ``sm()`` whose charges a rollback cannot remove.

    Use it for a write transaction that makes a paid call. ``add_daily_cost`` on this session
    keeps the charge in the process. The charge is written after the session closes, after a
    commit, a rollback or a cancel. So the write needs no second connection while the transaction
    is open, which on SQLite would wait for the write lock of the first one.
    """
    held: _Charges = []
    try:
        async with sm() as session:
            session.info[_HELD] = held
            yield session
    finally:
        if held:
            await finish_despite_cancel(_write_held(sm, held))


async def flush_pending(sm: async_sessionmaker[AsyncSession]) -> None:
    """Upsert every buffered (userId, bucketDay) total on its own session, in sorted key order.

    A key whose write fails stays buffered and the next flush retries it, so spend is not dropped.
    A charge that lands while a key is being written stays buffered for the next flush. Only one
    flush may run at a time. The background loop is the only caller, and `stop_buffering` waits for
    it to finish first.
    """
    failed = 0
    for key in sorted(_pending):
        cost, count = _pending[key]
        try:
            async with sm() as session:
                await _upsert(session, *key, cost, count)
                await session.commit()
        except Exception:  # noqa: BLE001 - keep the spend buffered and retry on the next flush
            failed += 1
            continue
        if (left := _pending[key][1] - count) > 0:
            _pending[key] = (_pending[key][0] - cost, left)
        else:
            del _pending[key]
    if failed:
        logger.warn(f"[DigestSpend] flush failed for {failed} bucket(s), will retry")


async def _flush_loop(sm: async_sessionmaker[AsyncSession], stop: asyncio.Event) -> None:
    while True:
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), _FLUSH_INTERVAL_SEC)
            return
        await flush_pending(sm)


def start_buffering(sm: async_sessionmaker[AsyncSession]) -> None:
    """Buffer charges in this process and flush them through *sm* every `_FLUSH_INTERVAL_SEC`.

    Call from the running event loop. A second call while buffering is a no-op.
    """
    global _buffering, _flush_sm, _flush_task, _flush_stop
    if _flush_task is not None:
        return
    _buffering, _flush_sm, _flush_stop = True, sm, asyncio.Event()
    _flush_task = asyncio.create_task(_flush_loop(sm, _flush_stop))


async def stop_buffering() -> None:
    """Stop the flush loop, return to write-through and flush what is still buffered.

    Call after every worker that charges has stopped. The loop is never cancelled. A flush that
    already runs finishes first, so a committed batch is never written twice. A charge made after
    the loop has ended writes through. Spend that the final flush cannot write is logged and
    discarded. A process that never started buffering makes this call a no-op. A cancelled stop
    skips the final flush and loses the buffered spend.

    The references stay set until the final flush ends. So `start_buffering` is a no-op while a
    stop runs, and a second concurrent stop returns at once.
    """
    global _buffering, _flush_sm, _flush_task, _flush_stop
    task, stop, sm = _flush_task, _flush_stop, _flush_sm
    if task is None or stop is None or sm is None:
        _buffering = False
        return
    if stop.is_set():
        return
    stop.set()
    try:
        await asyncio.wait({task})
        if not task.cancelled():
            task.exception()
        _buffering = False
        await flush_pending(sm)
        if _pending:
            logger.warn(f"[DigestSpend] discarded unwritten spend for {len(_pending)} bucket(s)")
            _pending.clear()
    finally:
        _buffering = False
        _flush_sm, _flush_task, _flush_stop = None, None, None


def reserve_statement(
    insert: Any, *, user_id: str, bucket_day: str, amount_usd: float, limit_usd: float
) -> Any:
    """The guarded reserve upsert; *insert* is the dialect's ``insert`` construct."""
    stmt = insert(DigestSpendDaily).values(
        userId=user_id,
        bucketDay=bucket_day,
        costUsd=amount_usd,
        digestCount=1,
        updatedAt=clock.now_iso(),
    )
    return stmt.on_conflict_do_update(
        index_elements=[DigestSpendDaily.userId, DigestSpendDaily.bucketDay],
        set_={
            "costUsd": DigestSpendDaily.costUsd + stmt.excluded["costUsd"],
            "digestCount": DigestSpendDaily.digestCount + stmt.excluded["digestCount"],
            "updatedAt": stmt.excluded["updatedAt"],
        },
        where=DigestSpendDaily.costUsd + stmt.excluded["costUsd"] <= limit_usd,
    ).returning(DigestSpendDaily.costUsd)


async def reserve_daily_cost(
    session: AsyncSession, *, user_id: str, bucket_day: str, amount_usd: float, limit_usd: float
) -> bool:
    """Atomically add *amount_usd* to the bucket only if the result stays <= *limit_usd*.

    One ``INSERT ... ON CONFLICT DO UPDATE ... WHERE`` statement: the guard is evaluated
    against the row version the update would overwrite, so concurrent reservers can never
    both pass on a stale read. The insert (no existing row) path has no WHERE, so it is
    guarded here by ``amount_usd <= limit_usd``. Returns False, writing nothing, when the
    cap would be exceeded; the caller owns the transaction and rolls back around a refusal.

    Spend that this process still buffers counts against the cap, and the statement guard is
    ``committed + amount <= limit - buffered``. The buffer is read before the statement runs. A
    flush that lands in between counts that spend twice, so the guard can only be too strict.
    A charge that joins the buffer while the statement runs is not seen by this reserve.
    """
    available_usd = limit_usd - _buffered_cost(user_id, bucket_day)
    if amount_usd > available_usd:
        return False
    insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
    stmt = reserve_statement(
        insert,
        user_id=user_id,
        bucket_day=bucket_day,
        amount_usd=amount_usd,
        limit_usd=available_usd,
    )
    return (await session.execute(stmt)).first() is not None


async def adjust_daily_cost(
    session: AsyncSession, *, user_id: str, bucket_day: str, delta_usd: float
) -> None:
    """Apply a signed correction to an existing bucket, clamped at zero.

    Raises ``SpendBucketMissingError`` when the bucket row does not exist — a settle whose
    reservation row vanished must roll back, never silently skip the correction.
    """
    adjusted = DigestSpendDaily.costUsd + delta_usd
    result = await session.execute(
        update(DigestSpendDaily)
        .where(DigestSpendDaily.userId == user_id, DigestSpendDaily.bucketDay == bucket_day)
        .values(costUsd=case((adjusted < 0, 0.0), else_=adjusted), updatedAt=clock.now_iso())
        .returning(DigestSpendDaily.userId)
    )
    if result.first() is None:
        raise SpendBucketMissingError(bucket_day)


__all__ = [
    "SpendBucketMissingError",
    "adjust_daily_cost",
    "add_daily_cost",
    "charging_session",
    "finish_despite_cancel",
    "flush_pending",
    "get_daily_cost",
    "reserve_daily_cost",
    "reserve_statement",
    "start_buffering",
    "stop_buffering",
]
