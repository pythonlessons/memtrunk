"""A dead digest job gets a limited number of later chances.

A dead job becomes claimable again when its delay is over. The delay is the base times 2 to the
power of the earlier revives, at most ``MAX_DELAY_SEC``. A revived job gets one attempt, so its
next counted failure ends it at once. After ``consolidationDeadReviveMax`` revives the job stays
dead until an admin requeues it. An admin requeue, new turns for a finished job and a success set
the count to 0. A success of another project than the failing one keeps it (``project_run.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import consolidation_revive
from ..shared.platform.logs import logger

# The most revives of one tick, the oldest death first.
REVIVES_PER_TICK: Final = 20
_MAX_REVIVES_CEILING: Final = 50
_BACKOFF_RANGE: Final = (60.0, 86_400.0)


def effective_revive_max(cfg: Mapping[str, Any]) -> int:
    """``consolidationDeadReviveMax`` from 0 to 50. 0 turns the revive off."""
    return max(0, min(_MAX_REVIVES_CEILING, int(cfg["consolidationDeadReviveMax"])))


def effective_revive_backoff_sec(cfg: Mapping[str, Any]) -> float:
    """``consolidationDeadReviveBackoffSec`` from 60 to 86400."""
    low, high = _BACKOFF_RANGE
    return max(low, min(high, float(cfg["consolidationDeadReviveBackoffSec"])))


async def revive_due_jobs(
    sm: async_sessionmaker[AsyncSession], cfg: Mapping[str, Any], *, now: str
) -> None:
    """Revive the due dead jobs of this tick. A failure is logged, and the tick goes on."""
    try:
        revived = await consolidation_revive.revive_dead(
            sm, now=now, revive_max=effective_revive_max(cfg), limit=REVIVES_PER_TICK
        )
    except Exception as exc:  # noqa: BLE001 - a revive must not stop the tick
        logger.warn(f"[MemoryConsolidation] dead-letter revive failed: {type(exc).__name__}")
        return
    if revived:
        logger.info(f"[MemoryConsolidation] revived {revived} dead job(s)")


def dead_letter_notice(job: Mapping[str, Any], *, revive_max: int) -> tuple[str, str] | None:
    """The dedupe key and the last sentence of the alert for a job that just died, or None.

    One alert tells the first death. One more tells that no automatic chance is left. The deaths
    between them raise none.
    """
    key = f"consolidation_dead_letter:{job['sessionId']}"
    if not (revived := job.get("reviveCount", 0)):
        if not revive_max:
            return key, "An admin can requeue it."
        return key, f"The service tries it again automatically, at most {revive_max} more time(s)."
    if revived < revive_max:
        return None
    return f"{key}:final", "No automatic retry is left. An admin can requeue it."
