"""The user purge reaches the archive: the owner's inactive copies go and no other owner's stay lost."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from memtrunk_memory.repositories import purge
from memtrunk_memory.shared.models import SessionMemoryArchive
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_TS = "2026-01-01T00:00:00.000Z"


def _row(memory_id: int, user_id: str, *, content: bool) -> SessionMemoryArchive:
    return SessionMemoryArchive(
        memoryId=memory_id,
        userId=user_id,
        ts=_TS,
        role="user",
        tier="working",
        contentZ=b"frame" if content else None,
        codec="zstd9v1" if content else None,
        rawBytes=5 if content else None,
        archivedAt=_TS,
    )


async def _seed() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all(
            [_row(1, "a", content=True), _row(2, "a", content=False), _row(3, "b", content=True)]
        )


async def _surviving() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(SessionMemoryArchive.memoryId)))


def test_the_archive_is_in_the_purge_inventory() -> None:
    assert "session_memory_archive" in purge.PURGE_TABLES


async def test_a_dry_run_counts_the_archive_rows_of_the_owner_and_deletes_none(
    db_engine: Any,
) -> None:
    await _seed()

    report = await purge.purge_user(get_memory_sessionmaker(), "a", dry_run=True)

    assert report.deleted["session_memory_archive"] == 2
    assert await _surviving() == {1, 2, 3}


async def test_the_purge_deletes_the_archive_rows_of_the_owner_with_and_without_content(
    db_engine: Any,
) -> None:
    await _seed()

    report = await purge.purge_user(get_memory_sessionmaker(), "a")

    assert report.failed_table is None
    assert report.deleted["session_memory_archive"] == 2
    assert report.remaining is not None and report.remaining["session_memory_archive"] == 0
    assert await _surviving() == {3}
