"""Seed and reference reads for the tests that compare the overview backlog counts to the old form.

The old form joined ``SessionMemory`` with a LEFT JOIN and tested the id for NULL. The reference
reads here keep that form on purpose, so a test proves that the NOT EXISTS reads return the same
numbers on the same rows.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memtrunk_memory.repositories import session_memory, stats
from memtrunk_memory.repositories.session_memory import _ARCHIVED_TURN, _unenriched_conditions
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    MemoryPrincipalProject,
    SessionMemory,
    SessionMemoryArchive,
)
from tests.capture_support import insert_capture_turns

FLOOR = 20
_TS = "2026-08-18T00:00:00.000Z"
_LONG = "x" * (FLOOR + 1)
_SHORT = "x" * (FLOOR - 1)

# user, project, content, state of the turn
_TURNS: tuple[tuple[str, str | None, str, str], ...] = (
    ("u1", None, _LONG, "open"),
    ("u1", None, _LONG, "enriched"),
    ("u1", None, _SHORT, "open"),
    ("u1", "/a", _LONG, "open"),
    ("u1", "/a", _LONG, "open"),
    ("u1", "/a", _LONG, "archived"),
    ("u1", "/a", _LONG, "enriched"),
    ("u1", "/off", _LONG, "open"),
    ("u1", "/b", _SHORT, "open"),
    ("u1", "/b", _LONG, "open"),
    ("u2", None, _LONG, "open"),
    ("u2", "/a", _LONG, "open"),
    ("u2", "/a", _LONG, "enriched"),
)


async def seed_mixed_turns(sm: async_sessionmaker[AsyncSession]) -> list[int]:
    """Seed open, enriched and archived turns of two users, and return the turn ids in order."""
    async with sm() as session:
        await insert_capture_turns(
            session,
            [
                {
                    "ts": f"2026-08-18T00:00:{n:02d}.000Z",
                    "userId": user,
                    "sessionId": "s1",
                    "project": project,
                    "role": "assistant",
                    "content": content,
                }
                for n, (user, project, content, _state) in enumerate(_TURNS)
            ],
        )
        session.add(MemoryPrincipalProject(userId="u1", project="/off", injectDisabled=True))
        await session.commit()
        ids = list(
            (
                await session.scalars(select(MemoryCaptureTurn.id).order_by(MemoryCaptureTurn.id))
            ).all()
        )
        for turn_id, (user, project, _content, state) in zip(ids, _TURNS, strict=True):
            if state == "enriched":
                await session_memory.insert_memories(
                    session,
                    [
                        {
                            "sessionContentId": turn_id,
                            "userId": user,
                            "sessionId": "s1",
                            "project": project,
                            "tier": "working",
                            "consolidatedAt": None,
                            "ts": _TS,
                            "role": "user",
                            "content": _LONG,
                            "embedding": None,
                            "importance": None,
                            "concepts": None,
                            "enrichedAt": _TS,
                        }
                    ],
                )
            elif state == "archived":
                session.add(
                    SessionMemoryArchive(
                        memoryId=900 + turn_id,
                        sessionContentId=turn_id,
                        userId=user,
                        project=project,
                        ts=_TS,
                        role="user",
                        tier="working",
                        archivedAt=_TS,
                    )
                )
        await session.commit()
    return ids


async def old_enrichment_backlog(
    sm: async_sessionmaker[AsyncSession], *, exclude_pairs: Any = None, min_content_chars: int = 0
) -> int:
    stmt = (
        select(func.count())
        .select_from(MemoryCaptureTurn)
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(*_unenriched_conditions(exclude_pairs, min_content_chars))
    )
    async with sm() as session:
        return (await session.scalar(stmt)) or 0


async def old_awaiting_embedding_counts(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, min_content_chars: int = 0
) -> dict[str, int]:
    stmt = (
        select(MemoryCaptureTurn.project, func.count())
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(MemoryCaptureTurn.userId == user_id, SessionMemory.id.is_(None), ~_ARCHIVED_TURN)
        .group_by(MemoryCaptureTurn.project)
    )
    if min_content_chars > 0:
        stmt = stmt.where(stats._content_floor(min_content_chars))
    async with sm() as session:
        return {
            (row[0] or stats._NO_PROJECT): row[1] for row in (await session.execute(stmt)).all()
        }
