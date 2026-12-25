"""The turns that wait for a digest, by the project that the worker gives them."""

from __future__ import annotations

from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import SessionMemory
from ..shared.project_scope import _NO_PROJECT
from .unread_turns import loose_places


async def count_awaiting_consolidation(session: AsyncSession, user_id: str) -> dict[str, int]:
    """The working turns of *user_id* that no digest has read yet, by project. A turn with no
    project counts under the project that it belongs to (``unread_turns.py``), and under "(none)"
    when it belongs to none. A user with no such turn needs one read."""
    unread = and_(
        SessionMemory.userId == user_id,
        SessionMemory.tier == "working",
        SessionMemory.consolidatedAt.is_(None),
    )
    by_project = (
        select(SessionMemory.project, func.count()).where(unread).group_by(SessionMemory.project)
    )
    rows = await session.execute(by_project)
    counts = {(row[0] or _NO_PROJECT): row[1] for row in rows.all()}
    if not (loose := counts.pop(_NO_PROJECT, 0)):
        return counts
    with_loose = select(SessionMemory.sessionId).where(unread, SessionMemory.project.is_(None))
    sessions = [sid for sid in await session.scalars(with_loose.distinct()) if sid is not None]
    for _, _, placed in await loose_places(session, user_id=user_id, session_ids=sessions):
        if placed is not None:
            counts[placed] = counts.get(placed, 0) + 1
            loose -= 1
    # A turn can arrive between the two reads, so the rest can be negative.
    if loose > 0:
        counts[_NO_PROJECT] = loose
    return counts
