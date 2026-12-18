"""Repository for MemoryRecallTotal rows: the monotonic recall totals of one user.

``add_totals`` is the only writer. It adds a delta to the stored total in one
``INSERT ... ON CONFLICT DO UPDATE`` statement, so two processes that write the same user never
lose or double a count. ``get_totals`` is the read of the admin overview. A row holds only
counts and the time when counting started, never a query or a project.
"""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryRecallTotal
from ..shared.platform import clock


async def add_totals(session: AsyncSession, deltas: Iterable[tuple[str, int, int, str]]) -> None:
    """Add ``(userId, recalls, misses, since)`` deltas to the stored totals. The caller commits.

    A new row takes *since* of the delta. An existing row keeps its own *since*, so the start time
    is the first one that any process wrote. The statements run in userId order. Two processes
    that write overlapping users therefore lock rows in one order and cannot deadlock.
    """
    insert = pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
    now = clock.now_iso()
    for user_id, recalls, misses, since in sorted(deltas):
        stmt = insert(MemoryRecallTotal).values(
            userId=user_id,
            totalRecalls=recalls,
            totalProbableMisses=misses,
            since=since,
            updatedAt=now,
        )
        await session.execute(
            stmt.on_conflict_do_update(
                index_elements=[MemoryRecallTotal.userId],
                set_={
                    "totalRecalls": MemoryRecallTotal.totalRecalls + stmt.excluded["totalRecalls"],
                    "totalProbableMisses": MemoryRecallTotal.totalProbableMisses
                    + stmt.excluded["totalProbableMisses"],
                    "updatedAt": stmt.excluded["updatedAt"],
                },
            )
        )


async def get_totals(session: AsyncSession, user_id: str) -> MemoryRecallTotal | None:
    """The stored totals of *user_id*, or None when no process has flushed a count yet."""
    return await session.scalar(
        select(MemoryRecallTotal).where(MemoryRecallTotal.userId == user_id)
    )
