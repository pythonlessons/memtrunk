"""Memory's capture inbox: every captured conversation turn memory reads, and its deletions.

``insert_turns`` is idempotent on ``(userId, captureKey)``, so a retried push, a re-import, or a
second replica pushing the same turn is a no-op and never an error. ``delete_old`` is the inbox's
own age retention, independent of the gateway's ``session_content`` window; it never removes a
``retentionExempt`` turn.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from sqlalchemy import CursorResult, delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import MemoryCaptureTurn
from ..shared.capture import CaptureTurn


def _row(turn: CaptureTurn) -> dict[str, Any]:
    return {
        "captureKey": turn.capture_key,
        "ts": turn.ts,
        "userId": turn.user_id,
        "project": turn.project,
        "sessionId": turn.session_id,
        "agentId": turn.agent_id,
        "role": turn.role,
        "content": turn.content,
        "toolUses": turn.tool_uses,
        "sessionKind": turn.session_kind,
        "originClass": turn.origin_class,
        "correlationId": turn.correlation_id,
        "retentionExempt": turn.retention_exempt,
    }


async def insert_turns(session: AsyncSession, turns: Sequence[CaptureTurn]) -> int:
    """Append the turns whose ``(userId, captureKey)`` the inbox does not hold; return how many
    were inserted. Caller commits."""
    if not turns:
        return 0
    insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
    statement = (
        insert(MemoryCaptureTurn)
        .values([_row(turn) for turn in turns])
        .on_conflict_do_nothing(index_elements=["userId", "captureKey"])
    )
    return cast(CursorResult[Any], await session.execute(statement)).rowcount or 0


async def recently_active_sessions(
    sm: async_sessionmaker[AsyncSession], *, cutoff_iso: str
) -> list[str]:
    """Distinct session ids with a captured turn at or after *cutoff_iso*: the jobs process's only
    cross-process view of who is talking right now (``ts >= :cutoff`` rides ``ix_memory_capture_turn_ts``).
    NULL session ids name no session and are dropped."""
    stmt = (
        select(MemoryCaptureTurn.sessionId)
        .where(MemoryCaptureTurn.ts >= cutoff_iso, MemoryCaptureTurn.sessionId.is_not(None))
        .distinct()
    )
    async with sm() as session:
        return cast(list[str], list((await session.scalars(stmt)).all()))


async def delete_old(session: AsyncSession, cutoff_iso: str, *, limit: int) -> int:
    """Delete up to *limit* turns captured before *cutoff_iso*, never a ``retentionExempt`` one;
    return the rowcount. Caller commits."""
    doomed = (
        select(MemoryCaptureTurn.id)
        .where(MemoryCaptureTurn.ts < cutoff_iso, MemoryCaptureTurn.retentionExempt.is_(False))
        .limit(limit)
    )
    result = await session.execute(
        delete(MemoryCaptureTurn).where(MemoryCaptureTurn.id.in_(doomed))
    )
    return cast(CursorResult[Any], result).rowcount or 0


async def delete_by_project(session: AsyncSession, *, user_id: str, project: str) -> int:
    """Hard-delete this user's own inbox turns for one project; return the rowcount. Caller commits."""
    result = await session.execute(
        delete(MemoryCaptureTurn).where(
            MemoryCaptureTurn.userId == user_id, MemoryCaptureTurn.project == project
        )
    )
    return cast(CursorResult[Any], result).rowcount or 0


async def delete_null_project(session: AsyncSession, *, user_id: str) -> int:
    """Hard-delete this user's own inbox turns that have NO project; return the rowcount. Caller commits."""
    result = await session.execute(
        delete(MemoryCaptureTurn).where(
            MemoryCaptureTurn.userId == user_id, MemoryCaptureTurn.project.is_(None)
        )
    )
    return cast(CursorResult[Any], result).rowcount or 0
