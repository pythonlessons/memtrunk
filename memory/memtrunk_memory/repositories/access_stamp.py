"""The two statements of the daily access write. ``retrieval.access_write`` calls them."""

from __future__ import annotations

from typing import Final

from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import SessionMemory

_SLICE: Final = 50


async def ids_stamped_since(session: AsyncSession, ids: list[int], *, since_iso: str) -> set[int]:
    """The ids of *ids* whose ``lastAccessedAt`` is at or after *since_iso*."""
    stmt = select(SessionMemory.id).where(
        SessionMemory.id.in_(ids), SessionMemory.lastAccessedAt >= since_iso
    )
    return set(await session.scalars(stmt))


async def stamp_ids_older_than(
    session: AsyncSession, ids: list[int], *, since_iso: str, stamp_iso: str
) -> set[int]:
    """Bump the rows of *ids* that have no stamp at or after *since_iso*. Return the written ids.

    The locks are those of ``session_memory.record_access``: on PostgreSQL each slice locks its
    rows in id order and skips a row that another transaction holds. Caller commits.
    """
    stale = or_(SessionMemory.lastAccessedAt.is_(None), SessionMemory.lastAccessedAt < since_iso)
    skip_locked = session.get_bind().dialect.name == "postgresql"
    written: set[int] = set()
    for start in range(0, len(ids), _SLICE):
        chunk = ids[start : start + _SLICE]
        target = (
            (
                SessionMemory.id.in_(
                    select(SessionMemory.id)
                    .where(SessionMemory.id.in_(chunk), stale)
                    .order_by(SessionMemory.id)
                    .with_for_update(skip_locked=True)
                ),
            )
            if skip_locked
            else (SessionMemory.id.in_(chunk), stale)
        )
        stmt = (
            update(SessionMemory)
            .where(*target)
            .values(accessCount=SessionMemory.accessCount + 1, lastAccessedAt=stamp_iso)
            .returning(SessionMemory.id)
        )
        written.update(await session.scalars(stmt))
    return written
