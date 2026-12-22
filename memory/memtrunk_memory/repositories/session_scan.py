"""The two enqueue scans: which sessions hold working turns that are due for a digest.

``session_memory`` imports both names, so its callers and the tests use them from there.
"""

from __future__ import annotations

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import SessionMemory


async def get_idle_working_sessions(
    sm: async_sessionmaker[AsyncSession], *, idle_cutoff_iso: str, limit: int = 8
) -> list[tuple[str, str]]:
    """(userId, sessionId) pairs whose working-tier turns have all gone idle.

    A session is idle when its NEWEST unconsolidated working turn is older than
    *idle_cutoff_iso* (ISO string-compare, the codebase's ts idiom). Oldest-idle
    first so a backlog drains deterministically. Sessions with NULL sessionId are
    skipped — there is no episode boundary to digest.
    """
    stmt = (
        select(SessionMemory.userId, SessionMemory.sessionId)
        .where(
            SessionMemory.tier == "working",
            SessionMemory.consolidatedAt.is_(None),
            SessionMemory.sessionId.is_not(None),
        )
        .group_by(SessionMemory.userId, SessionMemory.sessionId)
        .having(func.max(SessionMemory.ts) < idle_cutoff_iso)
        .order_by(func.max(SessionMemory.ts).asc())
        .limit(limit)
    )
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return [(row.userId, row.sessionId) for row in rows]


async def get_material_working_sessions(
    sm: async_sessionmaker[AsyncSession], *, min_turns: int, min_chars: int, limit: int = 8
) -> list[tuple[str, str]]:
    """(userId, sessionId) pairs already carrying a full digest window of UNCONSOLIDATED
    working material — eligible NOW, without waiting for the session to go idle.

    The companion to :func:`get_idle_working_sessions`, which by construction can never
    return the session a user is actively working in (its ``HAVING max(ts) < cutoff`` is
    exactly "nothing happened here for ``memoryConsolidationIdleSec``"), so a live session
    accumulated an entirely undigested history no recall could reach. Same predicate, same
    grouping, same enqueue path — only the HAVING differs, so this leg inherits the queue's
    idempotent upsert, per-user round-robin fairness, backoff and dead-lettering unchanged.

    TWO thresholds, whichever trips first. *min_turns* is the primary one and the caller
    passes ``digestChunkTurns``: at or under that count the summarizer makes ONE LLM call,
    so a window costs exactly what the same turns would have cost inside the idle pass's
    map-reduce — the incremental trigger is LLM-cost-neutral by construction, not by
    estimate. *min_chars* is a PATHOLOGY GUARD, not the normal path: turn content is capped
    per row at ``session_content_max_bytes`` (64 KiB), so a handful of outsized turns can
    weigh more than a whole ordinary window, and the count leg alone would hand the
    summarizer a transcript no context can hold. It is sized to fire on roughly the heaviest
    tenth of full windows and never on the ordinary ones — see
    ``consolidation.effective_consolidation_window_chars``.

    Both thresholds are positive; the whole leg (not just the char half) is gated OFF at the
    call site by ``memoryConsolidationWindowChars = 0``, which restores idle-only draining.
    Most-recently-active first, so when the scan limit truncates it keeps the sessions that
    are actually growing — the opposite end from the idle sweep's oldest-first backlog
    drain. NULL sessionIds are skipped: no episode boundary to digest.
    """
    stmt = (
        select(SessionMemory.userId, SessionMemory.sessionId)
        .where(
            SessionMemory.tier == "working",
            SessionMemory.consolidatedAt.is_(None),
            SessionMemory.sessionId.is_not(None),
        )
        .group_by(SessionMemory.userId, SessionMemory.sessionId)
        .having(
            or_(
                func.count() >= min_turns,
                func.coalesce(func.sum(func.length(SessionMemory.content)), 0) >= min_chars,
            )
        )
        .order_by(func.max(SessionMemory.ts).desc())
        .limit(limit)
    )
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return [(row.userId, row.sessionId) for row in rows]
