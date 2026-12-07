"""Repository for EmbedWorkerState (adaptive embed-batch AIMD state + throughput
window per embed worker).

Cross-process observability channel (web/jobs split): the jobs-role
enrichment tick is the sole writer (``upsert_state``, called every tick on the
memory sessionmaker it already holds); the web-role API reads the row
(``get_state``) for the Memory settings page's embedder throughput block — the
same DB-row pattern as EmbedderHealth/WorkerHeartbeat rather than a new
cross-process mechanism.
"""

from __future__ import annotations

from typing import Any, Final

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import EmbedWorkerState

# The one worker that writes this table today (the enrichment tick) — shared so the
# jobs-role writer and the web-role reader can never drift to different row keys.
ENRICHMENT_WORKER_NAME: Final[str] = "MemoryEnrichment"


async def upsert_state(
    sm: async_sessionmaker[AsyncSession], worker_name: str, **fields: Any
) -> None:
    """Partial UPSERT of the one row for *worker_name*.

    Only the columns present in **fields are written on conflict — a clean tick
    can omit lastFailureKind/lastFailureType/lastFailureAt so the most-recent
    failure record for troubleshooting survives (persist-until-overwritten,
    mirroring EmbedderHealth.lastError / ConsolidationJob.lastError), and a
    failing tick can likewise pass failure fields without resetting
    cleanStreak/lastOkAt.
    """
    async with sm() as session:
        insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
        stmt = insert(EmbedWorkerState).values(workerName=worker_name, **fields)
        stmt = stmt.on_conflict_do_update(
            index_elements=[EmbedWorkerState.workerName],
            set_={col: stmt.excluded[col] for col in fields},
        )
        await session.execute(stmt)
        await session.commit()


async def get_state(
    sm: async_sessionmaker[AsyncSession],
    worker_name: str,
    *,
    session: AsyncSession | None = None,
) -> EmbedWorkerState | None:
    """Return *worker_name*'s state row, or None if it has never ticked.

    *session*, when given, reuses the caller's checkout instead of opening another
    (same optional-session shape as ``stats.embed_backlog``) — the embed
    metrics view pairs the two reads on ONE memory-pool connection.
    """
    if session is not None:
        return await session.get(EmbedWorkerState, worker_name)
    async with sm() as owned:
        return await owned.get(EmbedWorkerState, worker_name)


__all__ = ["upsert_state", "get_state", "ENRICHMENT_WORKER_NAME"]
