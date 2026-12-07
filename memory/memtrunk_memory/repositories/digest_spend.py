"""Repository for DigestSpendDaily rows (per-(userId, UTC-day) LLM-digest spend budget).

The durable, cross-instance spend counter behind the
consolidation worker's per-user daily digest budget. ``get_daily_cost`` is the
pre-flight read (raises on a DB error so the caller can fail toward NOT spending);
``add_daily_cost`` upsert-increments the estimated cost of one successful LLM digest
into its (userId, bucketDay) bucket. Rows hold only a running $ estimate + a count —
never prompt/credential content.

``reserve_daily_cost`` / ``adjust_daily_cost`` are the transaction components of the
durable attempt fence: the reserve is ONE guarded upsert, so the cap check and
the increment cannot be separated by a concurrent writer, and both run on the caller's
session so they commit or roll back with the fence row they belong to.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import case, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform import clock
from ..shared.models import DigestSpendDaily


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

    Raises on a DB error — the worker's budget gate treats any lookup failure as
    over-cap (skip, never spend), so this must surface rather than silently return 0.

    *session*: when given, the read runs on it directly instead of opening a
    separate one — required whenever a caller (e.g. the adjudicator) is invoked while
    mid-transaction on a shared session; see `session_memory.get_semantic_facts`'
    docstring for why this is a correctness requirement under the SQLite test engine.
    """
    stmt = select(DigestSpendDaily.costUsd).where(
        DigestSpendDaily.userId == user_id, DigestSpendDaily.bucketDay == bucket_day
    )
    if session is not None:
        cost = await session.scalar(stmt)
    else:
        async with sm() as owned:
            cost = await owned.scalar(stmt)
    return float(cost or 0.0)


async def add_daily_cost(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    bucket_day: str,
    cost_usd: float,
    session: AsyncSession | None = None,
) -> None:
    """Upsert-increment one successful digest's estimated cost into its (userId, bucketDay)
    bucket (costUsd += cost, digestCount += 1), mirroring compression_estimate.record_estimate.

    *session*: when given, the upsert flushes onto it and the CALLER commits,
    joining the caller's shared transaction (see `get_daily_cost`'s docstring for why).
    When omitted (default), unchanged: its own session + commit.
    """

    async def _write(s: AsyncSession) -> None:
        insert = pg_insert if s.bind.dialect.name == "postgresql" else sqlite_insert
        stmt = insert(DigestSpendDaily).values(
            userId=user_id,
            bucketDay=bucket_day,
            costUsd=cost_usd,
            digestCount=1,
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
        await s.execute(stmt)

    if session is not None:
        await _write(session)
        return
    async with sm() as owned:
        await _write(owned)
        await owned.commit()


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
    """
    if amount_usd > limit_usd:
        return False
    insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
    stmt = reserve_statement(
        insert, user_id=user_id, bucket_day=bucket_day, amount_usd=amount_usd, limit_usd=limit_usd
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
    "get_daily_cost",
    "reserve_daily_cost",
    "reserve_statement",
]
