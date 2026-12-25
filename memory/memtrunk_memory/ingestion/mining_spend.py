"""The daily spend of the mining stage, which extracts facts and procedures from old digests.

Each group of one user and one project records its extraction calls in its own meter and is charged
one time, after the calls. The adjudicator of the plans charges its own calls under its own meter.
So the meter of the group takes an adjudicator call only when a cancel ends that call.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import digest_spend, session_memory
from ..shared.platform.logs import logger
from .adjudicator import effective_daily_digest_cap_usd
from .spend_meter import SpendMeter, spend_meter_scope


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


async def at_daily_cap(sm: async_sessionmaker[AsyncSession], user_id: str) -> bool:
    """Whether *user_id* may make no paid call now. A failed read counts as at the cap."""
    try:
        spent = await digest_spend.get_daily_cost(sm, user_id=user_id, bucket_day=_today())
    except Exception as exc:  # noqa: BLE001 - err toward NOT spending
        logger.warn(f"[MemoryConsolidation] budget lookup failed: {type(exc).__name__}")
        return True
    return spent >= effective_daily_digest_cap_usd()


async def uncapped_digests(
    sm: async_sessionmaker[AsyncSession], *, limit: int
) -> list[dict[str, Any]]:
    """The oldest unconsumed digests of users below the daily cap, at most *limit*.

    A user at the cap keeps the digests for a later run. They take no place in the batch, so they do
    not hold back the digests of other users."""
    capped: set[str] = set()
    while digests := await session_memory.get_unconsumed_digests(
        sm, limit=limit, without_users=capped
    ):
        users = {digest["userId"] for digest in digests}
        if not (over := {user_id for user_id in users if await at_daily_cap(sm, user_id)}):
            break
        capped |= over
    return digests


@asynccontextmanager
async def charged_group(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, estimate: float
) -> AsyncIterator[SpendMeter]:
    """Record the calls of one group in a new meter and add their cost to the daily spend at the
    end, also when the context ends with an error or a cancel. The caller sets ``served_llm``. A
    group with no paid call adds nothing."""
    meter = SpendMeter()
    try:
        with spend_meter_scope(meter):
            yield meter
    finally:
        if (cost := meter.charge(estimate, llm_served=bool(meter.served_llm))) > 0:
            try:
                await digest_spend.finish_despite_cancel(
                    digest_spend.add_daily_cost(
                        sm, user_id=user_id, bucket_day=_today(), cost_usd=cost
                    )
                )
            except Exception as exc:  # noqa: BLE001 - a charge failure must not change the outcome
                logger.warn(f"[MemoryConsolidation] spend accounting failed: {type(exc).__name__}")
