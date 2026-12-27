"""The daily spend of the retro dedup sweep (``dedup_sweep.py``): its cap, its read and its
charge."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform.logs import logger
from ..shared.runtime_config import get_settings, optional_float_setting

# Charged per adjudicated cluster into the sweep's own bucket. Deliberately the
# adjudicator's own unpriced-model floor rather than a token estimate: it can only
# OVER-charge, and over-charging a destructive sweep's budget stops it sooner.
_ESTIMATED_COST_PER_CLUSTER_USD = 0.005


def effective_sweep_spend_cap_usd() -> float:
    return optional_float_setting(
        "memoryDedupSweepDailySpendCapUsd",
        env_default=get_settings().memory_dedup_sweep_daily_spend_cap_usd,
        lo=0.0,
        hi=1_000_000.0,
    )


async def _sweep_spend(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, bucket_day: str
) -> float:
    """Today's accrued sweep spend, or the cap itself on a lookup failure — err toward NOT
    spending, exactly as the daily digest gate does."""
    from ..repositories import digest_spend  # noqa: PLC0415

    try:
        return await digest_spend.get_daily_cost(sm, user_id=user_id, bucket_day=bucket_day)
    except Exception as exc:  # noqa: BLE001 — a budget outage must never authorize spend
        logger.warn(f"[MemoryDedupSweep] budget lookup failed: {type(exc).__name__}")
        return effective_sweep_spend_cap_usd()


async def _charge_sweep(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    bucket_day: str,
    clusters: int,
    spent: float,
) -> float:
    """Accrue this invocation's adjudication estimate and return the new running total.

    Charged whether or not the reply was usable — a prompt that reliably fails still spent
    tokens, and charging only successes would leave that unbounded.
    """
    from ..repositories import digest_spend  # noqa: PLC0415

    cost = _ESTIMATED_COST_PER_CLUSTER_USD * clusters
    try:
        await digest_spend.add_daily_cost(sm, user_id=user_id, bucket_day=bucket_day, cost_usd=cost)
    except Exception as exc:  # noqa: BLE001 — accounting must not decide the verdicts
        logger.warn(f"[MemoryDedupSweep] spend accounting failed: {type(exc).__name__}")
    return spent + cost
