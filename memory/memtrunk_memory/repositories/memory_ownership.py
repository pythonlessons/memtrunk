"""Which memory ids a user owns."""

from __future__ import annotations

from collections.abc import Collection

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import SessionMemory
from .session_memory import not_subagent_hidden


async def owned_ids(session: AsyncSession, user_id: str, ids: Collection[int]) -> list[int]:
    """The ids among *ids* of the rows that *user_id* owns and that a reader may show, lowest
    first. One statement."""
    rows = await session.scalars(
        select(SessionMemory.id)
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.id.in_(ids),
            not_subagent_hidden(user_id),
        )
        .order_by(SessionMemory.id)
    )
    return list(rows)
