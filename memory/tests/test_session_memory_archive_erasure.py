"""Erasure is a hard delete and reaches the archive: project, no-project and session erasure."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from memtrunk_memory.repositories import session_erasure, session_memory
from memtrunk_memory.shared.models import SessionMemoryArchive
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_TS = "2026-01-01T00:00:00.000Z"


def _row(
    memory_id: int, user_id: str, *, project: str | None, session_id: str | None
) -> SessionMemoryArchive:
    return SessionMemoryArchive(
        memoryId=memory_id,
        userId=user_id,
        project=project,
        sessionId=session_id,
        ts=_TS,
        role="user",
        tier="working",
        contentZ=b"frame",
        codec="zstd9v1",
        rawBytes=5,
        archivedAt=_TS,
    )


async def _seed() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all(
            [
                _row(1, "a", project="/p", session_id="s1"),
                _row(2, "a", project="/p", session_id="s2"),
                _row(3, "a", project="/q", session_id="s1"),
                _row(4, "a", project=None, session_id="s1"),
                _row(5, "b", project="/p", session_id="s1"),
            ]
        )


async def _surviving() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(SessionMemoryArchive.memoryId)))


async def test_a_project_delete_removes_the_archive_rows_of_that_owner_and_project_only(
    db_engine: Any,
) -> None:
    await _seed()
    async with get_memory_sessionmaker()() as session:
        await session_memory.delete_by_project(session, user_id="a", project="/p")
        await session.commit()
    assert await _surviving() == {3, 4, 5}


async def test_a_no_project_delete_removes_the_null_project_archive_rows_of_that_owner_only(
    db_engine: Any,
) -> None:
    await _seed()
    async with get_memory_sessionmaker()() as session:
        await session_memory.delete_null_project(session, user_id="a")
        await session.commit()
    assert await _surviving() == {1, 2, 3, 5}


async def test_a_session_erasure_removes_the_archive_rows_of_that_session_in_that_project_only(
    db_engine: Any,
) -> None:
    await _seed()
    async with get_memory_sessionmaker()() as session:
        counts = await session_erasure.remove(
            session, user_id="a", project="/p", session_ids=["s1"]
        )
        await session.commit()
    assert counts["session_memory_archive"] == 1
    assert await _surviving() == {2, 3, 4, 5}
