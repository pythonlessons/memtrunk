"""The terms that match one consolidation claim, and the writes of the progress rows.

``consolidation_jobs`` uses ``_own_claim`` and ``delete_unclaimed_progress``, and re-exports
``ClaimLost`` and ``upsert_progress``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import ColumnElement, String, delete, literal, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import ConsolidationJob, ConsolidationJobProgress

# Heartbeat UPSERT: every column except the jobId PK is overwritten from
# excluded — a progress report always replaces the prior one (mirrors
# embedder_health.upsert_by_url's full-overwrite shape, never UsageStat's additive one).
_PROGRESS_UPSERT_COLS = ("claimedBy", "heartbeatAt", "phase", "units", "updatedAt")


class ClaimLost(Exception):
    """The caller lost the claim of the job, so its completion transaction must not commit."""


def _own_claim(job: Mapping[str, Any]) -> tuple[ColumnElement[bool], ...]:
    """The terms that match the claim in *job*, not a later claim of the row. ``claimedBy``
    names a process, not a claim, so ``claimedAt`` must match too."""
    return (
        ConsolidationJob.id == job["id"],
        ConsolidationJob.status == "claimed",
        ConsolidationJob.claimedBy == job["claimedBy"],
        ConsolidationJob.claimedAt == job["claimedAt"],
    )


async def upsert_progress(
    sm: async_sessionmaker[AsyncSession],
    job: Mapping[str, Any],
    *,
    phase: str | None,
    units: int,
    now: str,
) -> None:
    """UPSERT the in-flight progress heartbeat of the claim in *job*, a row of ``claim_batch``.

    Only that claim writes: the job is ``claimed``, with the ``claimedBy`` and ``claimedAt`` of
    *job*. A caller that lost its claim changes nothing.

    Full overwrite on the ``jobId`` PK (``SET col = excluded.col``, not additive — the
    caller owns the unit count), so it is idempotent: the worker writes the row once at
    item start with ``units=0`` and refreshes it per completed unit of work thereafter.

    Uses its OWN short session and commits it, never the caller's write
    transaction: a heartbeat must land (and be readable by another process) while that
    transaction is still open, and must survive its rollback — a heartbeat enrolled in the
    digest transaction would be invisible exactly when the reaper needs it and would
    disappear on the failure it is meant to explain.

    On PostgreSQL the claim check takes ``FOR SHARE SKIP LOCKED`` on the job row. No release
    and new claim can then commit before the heartbeat does. It never waits for that row:
    ``complete`` holds it until the digest commits, while the digest still reports. A heartbeat
    that meets any other writer of the row is skipped. ``_ItemProgress`` counts it as a write, so
    the next write comes one interval later.
    """
    claim = (
        select(
            ConsolidationJob.id,
            ConsolidationJob.claimedBy,
            literal(now),
            literal(phase, String),
            literal(units),
            literal(now),
        )
        .where(*_own_claim(job))
        .with_for_update(read=True, skip_locked=True)
    )
    own_row = select(ConsolidationJobProgress.jobId).where(
        ConsolidationJobProgress.jobId == job["id"]
    )
    async with sm() as session:
        # An erase deletes the progress row and then the job row. Lock the rows in that order,
        # or the two transactions can deadlock.
        await session.execute(own_row.with_for_update())
        insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
        stmt = insert(ConsolidationJobProgress).from_select(
            ["jobId", *_PROGRESS_UPSERT_COLS], claim
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[ConsolidationJobProgress.jobId],
            set_={col: stmt.excluded[col] for col in _PROGRESS_UPSERT_COLS},
        )
        await session.execute(stmt)
        await session.commit()


async def delete_unclaimed_progress(
    session: AsyncSession, job_ids: Sequence[int], *terms: ColumnElement[bool]
) -> None:
    """DELETE the progress rows of *job_ids* that match *terms* and whose job is not ``claimed``.
    The caller commits.

    A job that a worker claims again after the caller read *job_ids* keeps its row. On PostgreSQL
    the delete skips a held progress row, because an erase locks that row before the job row. So
    this delete never waits for a row lock.
    """
    rows = select(ConsolidationJobProgress.jobId).where(ConsolidationJobProgress.jobId.in_(job_ids))
    await session.execute(
        delete(ConsolidationJobProgress).where(
            ConsolidationJobProgress.jobId.in_(
                rows.with_for_update(skip_locked=True).correlate(None)
            ),
            ConsolidationJobProgress.jobId.not_in(
                select(ConsolidationJob.id).where(ConsolidationJob.status == "claimed")
            ),
            *terms,
        )
    )
