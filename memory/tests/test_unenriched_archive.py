"""A capture turn whose memory was archived does not enrich into a second live row."""

from __future__ import annotations

from typing import Any

from memtrunk_memory.repositories import session_memory, stats
from memtrunk_memory.shared.models import SessionMemoryArchive
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.capture_support import capture_turn

_TS = "2026-01-01T00:00:00.000Z"


async def _seed_turns() -> list[int]:
    async with get_memory_sessionmaker()() as session:
        turns = [
            capture_turn(
                ts=_TS, userId="a", project="/p", sessionId="s", role="user", content=f"turn {n}"
            )
            for n in range(3)
        ]
        session.add_all(turns)
        await session.commit()
        return [turn.id for turn in turns]


async def _archive_turn(turn_id: int) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add(
            SessionMemoryArchive(
                memoryId=900 + turn_id,
                sessionContentId=turn_id,
                userId="a",
                project="/p",
                ts=_TS,
                role="user",
                tier="working",
                archivedAt=_TS,
            )
        )
        await session.commit()


async def test_an_archived_turn_leaves_the_enrichment_selection(db_engine: Any) -> None:
    first, second, third = await _seed_turns()
    await _archive_turn(second)

    picked = await session_memory.get_unenriched(get_memory_sessionmaker(), limit=10)

    assert [row["id"] for row in picked] == [first, third]


async def test_an_archived_turn_leaves_the_project_pair_scan(db_engine: Any) -> None:
    turns = await _seed_turns()
    assert await session_memory.get_unenriched_project_pairs(get_memory_sessionmaker()) == [
        ("a", "/p")
    ]
    for turn_id in turns:
        await _archive_turn(turn_id)

    assert await session_memory.get_unenriched_project_pairs(get_memory_sessionmaker()) == []


async def test_an_archived_turn_leaves_the_backlog_counts(db_engine: Any) -> None:
    first, *_rest = await _seed_turns()
    sm = get_memory_sessionmaker()
    assert await stats.enrichment_backlog(sm) == 3

    await _archive_turn(first)

    assert await stats.enrichment_backlog(sm) == 2
    assert dict(await stats.awaiting_embedding_by_project(sm, user_id="a")) == {"/p": 2}


async def test_an_archive_row_without_text_still_covers_its_turn(db_engine: Any) -> None:
    (turn_id, *_rest) = await _seed_turns()
    await _archive_turn(turn_id)

    picked = await session_memory.get_unenriched(get_memory_sessionmaker(), limit=10)

    assert turn_id not in [row["id"] for row in picked]
