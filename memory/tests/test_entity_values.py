"""The count and the times of the entities that a delete touched, and how SQLite reads them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import event, select

from memtrunk_memory.repositories import entity_values, graph
from memtrunk_memory.shared.models import MemoryEntity
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.test_entity_orphan_cleanup import (
    _entity,
    _memory,
    _mention,
    _relation,
    _run,
    _store,
)

_KEPT = "2025-05-05T00:00:00.000Z"
_DAYS = [f"2026-01-0{day}T00:00:00.000Z" for day in (1, 2, 3, 4)]


async def _values() -> dict[tuple[str, str], tuple[int, str, str]]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(select(MemoryEntity))
        return {
            (r.userId, r.normalizedName): (r.mentionCount, r.firstSeenTs, r.lastSeenTs)
            for r in rows
        }


async def _seed() -> set[tuple[str, int]]:
    """Entities with wrong stored values. Return the pairs that a delete of user "a" touched."""
    *own, theirs = await _store(
        *(_memory(ts=ts) for ts in _DAYS), _memory(userId="b", ts="2020-01-01T00:00:00.000Z")
    )
    names = ("many", "third", "gone", "named")
    entities = [_entity(name, count=5) for name in names] + [_entity("of-b", user_id="b")]
    for entity in entities:
        entity.firstSeenTs = entity.lastSeenTs = _KEPT
    many, third, gone, named, of_b = await _store(*entities)
    await _store(
        *(_mention(many, memory) for memory in (*own, theirs, 10_000)),
        _mention(third, own[2]),
        _mention(gone, 10_001),
        _mention(of_b, theirs, user_id="b"),
        _relation(named, named, own[0]),
    )
    return {("a", entity_id) for entity_id in (many, third, gone, named, of_b)}


@pytest.mark.parametrize("id_chunk", [500, 1])
@pytest.mark.parametrize("group_mentions", [50_000, 1], ids=["grouped", "walked"])
async def test_both_reads_give_the_same_values(db_engine, monkeypatch, group_mentions, id_chunk):
    monkeypatch.setattr(entity_values, "_GROUP_MENTIONS", group_mentions)
    monkeypatch.setattr(entity_values, "_ID_CHUNK", id_chunk)
    touched = await _seed()

    await _run(lambda s: graph.reconcile_entities(s, touched))

    assert await _values() == {
        # A mention of a gone row counts and gives no time, as does one of another user.
        ("a", "many"): (6, _DAYS[0], _DAYS[3]),
        ("a", "third"): (1, _DAYS[2], _DAYS[2]),
        ("a", "gone"): (1, _KEPT, _KEPT),
        ("a", "named"): (0, _KEPT, _KEPT),
        ("b", "of-b"): (5, _KEPT, _KEPT),
    }


@pytest.fixture
def statements(db_engine) -> list[tuple[str, Any]]:
    seen: list[tuple[str, Any]] = []

    def record(conn, cursor, statement, parameters, context, executemany) -> None:
        seen.append((statement, parameters))

    event.listen(db_engine.sync_engine, "before_cursor_execute", record)
    return seen


async def test_only_a_changed_entity_is_written(statements):
    touched = await _seed()
    await _run(lambda s: graph.reconcile_entities(s, touched))
    statements.clear()

    await _run(lambda s: graph.reconcile_entities(s, touched))

    assert [s for s, _ in statements if s.startswith("UPDATE")] == []


async def test_an_entity_with_no_mention_left_reads_no_memory_row(statements, monkeypatch):
    monkeypatch.setattr(entity_values, "_GROUP_MENTIONS", 1)
    (left,) = await _store(_entity("left", count=5))
    statements.clear()

    await _run(lambda s: graph.reconcile_entities(s, {("a", left)}))

    assert [s for s, _ in statements if "session_memory" in s] == []


def test_a_group_holds_a_limited_number_of_stored_mentions(monkeypatch):
    monkeypatch.setattr(entity_values, "_GROUP_MENTIONS", 3)
    monkeypatch.setattr(entity_values, "_ID_CHUNK", 2)
    counts = (2, 2, 1, 0, 0, 0)
    rows = [SimpleNamespace(id=n, mentionCount=count) for n, count in enumerate(counts, start=1)]

    assert list(entity_values._groups(rows)) == [[1], [2, 3], [4, 5], [6]]


@pytest.mark.parametrize("group_mentions", [50_000, 1], ids=["grouped", "walked"])
async def test_no_read_of_sqlite_starts_at_all_rows_of_the_user(
    db_engine, statements, monkeypatch, group_mentions
):
    # The schema of a test has no statistics, as a new store has.
    monkeypatch.setattr(entity_values, "_GROUP_MENTIONS", group_mentions)
    touched = await _seed()
    statements.clear()

    await _run(lambda s: graph.reconcile_entities(s, touched))

    reads = [(s, p) for s, p in statements if "session_memory" in s]
    assert reads
    for statement, parameters in reads:
        async with db_engine.connect() as connection:
            rows = await connection.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, parameters)
            plan = [row[3] for row in rows]
        (memory,) = [line for line in plan if " session_memory " in line]
        if group_mentions > 1:
            assert plan[0].startswith("SEARCH memory_entity_mention USING")
            assert "USING INTEGER PRIMARY KEY" in memory
        else:
            # It reads in the order of ts, so it stops at the first mentioned row.
            assert "ix_session_memory_userId_ts" in memory
            assert not any("TEMP B-TREE" in line for line in plan)
