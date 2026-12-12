"""Hidden rows of the subagent turn-facts stage: the marker, the turn read by ids and the delete."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select

from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryEntityMention,
    SessionMemory,
    SessionMemoryChunk,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

TS = "2026-01-01T10:00:00.000Z"


def _row(**change: Any) -> SessionMemory:
    return SessionMemory(
        **{
            "userId": "u1",
            "ts": TS,
            "role": "assistant",
            "tier": "working",
            "content": "text",
            "enrichedAt": TS,
        }
        | change
    )


def _hidden(**change: Any) -> SessionMemory:
    marker = {
        "role": "fact",
        "tier": "semantic",
        "isLatest": False,
        "originClass": "agent",
        "sessionKind": "subagent",
        "sourceIds": [10],
    }
    return _row(**marker | change)


async def _store(*rows: SessionMemory) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()
        return [row.id for row in rows]


async def _matching(user_id: str = "u1") -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(
            await session.scalars(
                select(SessionMemory.id).where(repo.subagent_hidden_clause(user_id))
            )
        )


async def test_the_marker_matches_only_a_closed_agent_subagent_derived_row(db_engine):
    hidden, procedural = await _store(_hidden(), _hidden(tier="procedural", role="procedure"))
    live, other_origin, other_kind, working, other_user, superseded = await _store(
        _hidden(isLatest=True),
        _hidden(originClass="user"),
        _hidden(sessionKind="main"),
        _hidden(tier="working"),
        _hidden(userId="u2"),
        _hidden(supersededBy=hidden),
    )
    assert await _matching() == {hidden, procedural}
    assert await _matching("u2") == {other_user}
    assert {live, other_origin, other_kind, working}.isdisjoint(await _matching())
    assert superseded not in await _matching(), "a row that a supersession closed is not hidden"


async def test_a_page_of_hidden_rows_is_bounded_by_id_and_carries_its_lineage(db_engine):
    first, second, third = await _store(_hidden(), _hidden(sourceIds=[11]), _hidden(sourceIds=[12]))
    async with get_memory_sessionmaker()() as session:
        assert await repo.subagent_hidden_rows(
            session, user_id="u1", after_id=first, upto_id=third
        ) == [(second, [11]), (third, [12])]
        assert await repo.max_memory_id(session) == third


async def test_the_delete_takes_marked_rows_with_their_children_and_nothing_else(db_engine):
    hidden, live = await _store(_hidden(), _hidden(isLatest=True))
    async with get_memory_sessionmaker()() as session:
        session.add_all(
            [
                MemoryConcept(memoryId=hidden, userId="u1", concept="c"),
                MemoryConcept(memoryId=live, userId="u1", concept="c"),
            ]
        )
        await session.commit()
        assert (
            await repo.delete_subagent_hidden_rows(session, user_id="u1", ids=[hidden, live]) == 1
        )
        await session.commit()
    async with get_memory_sessionmaker()() as session:
        assert set(await session.scalars(select(SessionMemory.id))) == {live}
        assert set(await session.scalars(select(MemoryConcept.memoryId))) == {live}
        for child in (MemoryEntityMention, SessionMemoryChunk):
            assert await session.scalar(select(func.count()).select_from(child)) == 0


async def test_the_delete_never_removes_another_owners_row(db_engine):
    (foreign,) = await _store(_hidden(userId="u2"))
    async with get_memory_sessionmaker()() as session:
        assert await repo.delete_subagent_hidden_rows(session, user_id="u1", ids=[foreign]) == 0


async def test_the_turn_read_returns_full_content_of_the_owners_assistant_turns(db_engine):
    long_text = "word " * 5000
    (keep, late) = await _store(
        _row(content=long_text, ts="2026-01-01T10:00:00.000Z"),
        _row(ts="2026-01-01T11:00:00.000Z"),
    )
    await _store(
        _row(role="user"),
        _row(tier="semantic"),
        _row(userId="u2"),
    )
    async with get_memory_sessionmaker()() as session:
        rows = await repo.fetch_assistant_turns_by_ids(
            session, user_id="u1", ids=[late, keep, keep, 9999]
        )
        assert [row["id"] for row in rows] == [keep, late]
        assert rows[0]["content"] == long_text
        assert set(rows[0]) == {"id", "ts", "role", "content", "project"}
        assert await repo.existing_assistant_turn_ids(
            session, user_id="u1", ids=[late, keep, 9999]
        ) == {keep, late}


async def test_the_turn_read_binds_the_ids_in_chunks(db_engine):
    count = repo._ID_CHUNK * 2 + 7
    ids = await _store(
        *(_row(ts=f"2026-01-01T10:{i // 60:02d}:{i % 60:02d}.000Z") for i in range(count))
    )
    async with get_memory_sessionmaker()() as session:
        rows = await repo.fetch_assistant_turns_by_ids(session, user_id="u1", ids=ids)
        assert [row["id"] for row in rows] == ids
        assert await repo.existing_assistant_turn_ids(session, user_id="u1", ids=ids) == set(ids)
