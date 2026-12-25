"""The progress heartbeat write of an in-flight consolidation claim.

``consolidation_jobs`` re-exports ``upsert_progress``.
"""

from __future__ import annotations

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import ConsolidationJobProgress

# Heartbeat UPSERT: every column except the jobId PK is overwritten from
# excluded — a progress report always replaces the prior one (mirrors
# embedder_health.upsert_by_url's full-overwrite shape, never UsageStat's additive one).
_PROGRESS_UPSERT_COLS = ("claimedBy", "heartbeatAt", "phase", "units", "updatedAt")


async def upsert_progress(
    sm: async_sessionmaker[AsyncSession],
    job_id: int,
    *,
    claimed_by: str | None,
    phase: str | None,
    units: int,
    now: str,
) -> None:
    """UPSERT the in-flight progress heartbeat for *job_id*.

    Full overwrite on the ``jobId`` PK (``SET col = excluded.col``, not additive — the
    caller owns the unit count), so it is idempotent: the worker writes the row once at
    item start with ``units=0`` and refreshes it per completed unit of work thereafter.

    Uses its OWN short session and commits it, never the caller's write
    transaction: a heartbeat must land (and be readable by another process) while that
    transaction is still open, and must survive its rollback — a heartbeat enrolled in the
    digest transaction would be invisible exactly when the reaper needs it and would
    disappear on the failure it is meant to explain. Writing a table the digest
    transaction never touches is what makes that safe (see
    :class:`~memtrunk_memory.shared.models.ConsolidationJobProgress`).
    """
    values = {
        "jobId": job_id,
        "claimedBy": claimed_by,
        "heartbeatAt": now,
        "phase": phase,
        "units": units,
        "updatedAt": now,
    }
    async with sm() as session:
        insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
        stmt = insert(ConsolidationJobProgress).values(**values)
        stmt = stmt.on_conflict_do_update(
            index_elements=[ConsolidationJobProgress.jobId],
            set_={col: stmt.excluded[col] for col in _PROGRESS_UPSERT_COLS},
        )
        await session.execute(stmt)
        await session.commit()
