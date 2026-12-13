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


async def test_the_turn_read_binds_the_ids_in_chunks(db_engine):
    count = repo._ID_CHUNK * 2 + 7
    ids = await _store(
        *(_row(ts=f"2026-01-01T10:{i // 60:02d}:{i % 60:02d}.000Z") for i in range(count))
    )
    async with get_memory_sessionmaker()() as session:
        rows = await repo.fetch_assistant_turns_by_ids(session, user_id="u1", ids=ids)
        assert [row["id"] for row in rows] == ids


async def _lexical(query: str) -> list[int]:
    sm = get_memory_sessionmaker()
    return [row_id for row_id, _score in await repo.lexical_search(sm, user_id="u1", query=query)]


def _fts_text(word: str, index: int) -> str:
    return f"Notes {index}: the {word} service restarts nightly after the backup job."


COMMON_WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa"


async def test_hidden_rows_do_not_change_the_term_weights_of_the_live_lexical_search(db_engine):
    """Four hidden rows that hold the rare term of a live row must not make that term common.

    A term that at most three rows hold keeps its hit. With the hidden rows counted, five rows
    hold the term, its weight falls below the share of ten common words, and the hit is lost.
    """
    (live,) = await _store(_row(content=_fts_text("quuxflange", 0), role="fact", tier="semantic"))
    await _store(*(_row(content=f"{COMMON_WORDS} filler row {n}") for n in range(6)))
    query = f"quuxflange {COMMON_WORDS}"
    before = await _lexical(query)
    assert live in before

    await _store(*(_hidden(content=_fts_text("quuxflange", n + 1)) for n in range(4)))

    assert await _lexical(query) == before


async def test_a_hidden_row_never_takes_a_slot_of_the_lexical_hits(db_engine):
    await _store(*(_hidden(content=_fts_text("zorbnix", n)) for n in range(5)))
    (live,) = await _store(_row(content=_fts_text("zorbnix", 9), role="fact", tier="semantic"))
    sm = get_memory_sessionmaker()
    found = await repo.lexical_search(sm, user_id="u1", query="zorbnix", limit=1)
    assert [row_id for row_id, _ in found] == [live]


def test_the_raw_sql_marker_repeats_every_term_of_the_orm_marker():
    orm = str(repo.subagent_hidden_clause("u1").compile(compile_kwargs={"literal_binds": True}))
    raw = repo._HIDDEN_MARKER_SQL.format(a="")
    for term in (
        '"isLatest"',
        "\"originClass\" = 'agent'",
        "\"sessionKind\" = 'subagent'",
        '"supersededBy" IS NULL',
        "tier IN ('semantic', 'procedural')",
    ):
        assert term in raw
    assert all(name in orm for name in ("isLatest", "originClass", "sessionKind", "supersededBy"))


async def _shown(user_id: str = "u1") -> set[str]:
    async with get_memory_sessionmaker()() as session:
        stmt = select(SessionMemory.content).where(
            SessionMemory.userId == user_id, repo.not_subagent_hidden(user_id)
        )
        return set(await session.scalars(stmt))


async def test_the_safe_negation_keeps_a_closed_row_whose_marker_columns_are_null(db_engine):
    """A closed row with a NULL originClass and sessionKind makes the plain negation NULL, and
    SQL drops a NULL row. The coalesce in the negation keeps it."""
    await _store(
        _hidden(content="hidden"),
        _row(content="plain closed", tier="semantic", isLatest=False),
        _row(content="half marked", tier="semantic", isLatest=False, originClass="agent"),
        _row(
            content="other kind",
            tier="semantic",
            isLatest=False,
            originClass="agent",
            sessionKind="main",
        ),
        _row(content="live", tier="semantic"),
    )
    assert await _shown() == {"plain closed", "half marked", "other kind", "live"}
    async with get_memory_sessionmaker()() as session:
        naive = set(
            await session.scalars(
                select(SessionMemory.content).where(
                    SessionMemory.userId == "u1", ~repo.subagent_hidden_clause("u1")
                )
            )
        )
    assert naive < await _shown(), "the plain negation loses the rows whose marker columns are NULL"


async def test_a_long_hidden_row_never_gets_chunks_so_the_chunk_leg_cannot_find_it(db_engine):
    """The chunk table has no marker column. A row without chunks cannot reach the chunk leg."""
    model = "fake-model"
    long_text = "word " * 600
    live, hidden = await _store(
        _row(content=long_text, tier="semantic", embedding=[0.1] * 4, embeddingModel=model),
        _hidden(content=long_text, embedding=[0.1] * 4, embeddingModel=model),
    )
    stale = await repo.fetch_chunk_stale(
        get_memory_sessionmaker(), embedding_model=model, min_content_chars=100
    )
    assert [row["id"] for row in stale] == [live]
    assert hidden not in {row["id"] for row in stale}
