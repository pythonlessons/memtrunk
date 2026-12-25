"""Session erasure and lineage: only a row of the erased session may name a deleted parent."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from sqlalchemy import delete, func, select, update

from memtrunk_memory.repositories import session_erasure
from memtrunk_memory.repositories.session_erasure import SessionErasureConflict
from memtrunk_memory.repositories.session_memory import delete_old
from memtrunk_memory.shared.models import MemoryRelation, SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.test_memory_retention_batches import _seed, _stamp, _turn

_MISSING = 999_999


def _row(
    session_id: str | None = "s1",
    *,
    user: str = "a",
    project: str = "/p",
    days_ago: float = 0,
    **extra,
) -> SessionMemory:
    row = _turn("text", days_ago=days_ago, project=project, **extra)
    row.userId, row.sessionId = user, session_id
    return row


def _digest(source_ids: Any, **extra: Any) -> SessionMemory:
    row = _row(sourceIds=source_ids, **extra)
    row.role, row.tier = "summary", "episodic"
    return row


async def _relate(*lineages: list[Any]) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all(
            MemoryRelation(
                userId="a",
                sourceEntityId=1,
                targetEntityId=2,
                relationType="uses",
                createdAt=_stamp(0),
                sourceMemoryIds=lineage,
            )
            for lineage in lineages
        )


async def _erase() -> dict[str, int]:
    async with get_memory_sessionmaker()() as session, session.begin():
        return await session_erasure.remove(session, user_id="a", project="/p", session_ids=["s1"])


async def _rows() -> tuple[int, int]:
    async with get_memory_sessionmaker()() as session:
        memories = await session.scalar(select(func.count()).select_from(SessionMemory))
        relations = await session.scalar(select(func.count()).select_from(MemoryRelation))
        return memories or 0, relations or 0


async def test_a_row_of_the_session_that_names_a_deleted_parent_erases(db_engine: Any) -> None:
    (turn,) = await _seed(_row())
    harvested = _row(None, sourceIds=[_MISSING])
    harvested.sourceSession = "s1"
    await _seed(_digest([turn, 1_000, _MISSING, 2**31 - 1]), harvested)
    await _relate([turn])
    counts = await _erase()
    assert (counts["session_memory"], counts["memory_relation"]) == (3, 1)
    assert await _rows() == (0, 0)


async def _reuse_a_deleted_id(
    name_parents: Callable[[list[int]], Awaitable[None]], *, project: str = "/p"
) -> None:
    """Name two rows of s2 as parents, delete them and write one row of s1.

    A SQLite file of an older release can give the first deleted id to the new row."""
    parents = await _seed(_row("s2", project=project), _row("s2", project=project))
    await name_parents(parents)
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(delete(SessionMemory).where(SessionMemory.id.in_(parents)))
    assert await _seed(_row(id=parents[0])) == parents[:1]


async def _assert_refused(*, rows: tuple[int, int]) -> None:
    with pytest.raises(SessionErasureConflict) as refused:
        await _erase()
    assert refused.value.count == 1
    assert await _rows() == rows


async def test_a_fact_that_names_a_reused_id_refuses(db_engine_concurrent: Any) -> None:
    (fact,) = await _seed(_row(None))

    async def name_parents(parents: list[int]) -> None:
        async with get_memory_sessionmaker()() as session, session.begin():
            query = update(SessionMemory).where(SessionMemory.id == fact)
            await session.execute(query.values(sourceIds=parents))

    await _reuse_a_deleted_id(name_parents)
    await _assert_refused(rows=(2, 0))


@pytest.mark.parametrize("project", ["/p", "/q"], ids=["same-project", "other-project"])
async def test_a_relation_that_names_a_reused_id_refuses(
    db_engine_concurrent: Any, project: str
) -> None:
    await _reuse_a_deleted_id(_relate, project=project)
    await _assert_refused(rows=(1, 1))


async def test_a_relation_that_names_a_deleted_parent_refuses(db_engine: Any) -> None:
    (turn,) = await _seed(_row())
    await _seed(_digest([turn, _MISSING]))
    await _relate([turn, _MISSING])
    await _assert_refused(rows=(2, 1))


@pytest.mark.parametrize(
    "parent",
    [
        {"session_id": "s2"},
        {"session_id": "s9", "project": "/q"},
        {"session_id": "s9", "user": "b"},
        {"session_id": "s9", "isLatest": False},
    ],
    ids=["other-session", "other-project", "other-user", "retired"],
)
async def test_an_existing_parent_outside_the_delete_set_refuses(
    db_engine: Any, parent: dict[str, Any]
) -> None:
    outside, turn = await _seed(_row(**parent), _row())
    await _seed(_digest([turn, outside, _MISSING]))
    await _relate([turn, outside], [turn, _MISSING])
    with pytest.raises(SessionErasureConflict) as refused:
        await _erase()
    assert refused.value.count == 3
    assert await _rows() == (3, 2)


async def test_the_existence_check_reads_every_batch(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    *outside, turn = await _seed(*(_row("s2") for _ in range(3)), _row())
    await _seed(*(_digest([turn, parent, _MISSING]) for parent in outside))
    monkeypatch.setattr(session_erasure, "BATCH", 1)
    with pytest.raises(SessionErasureConflict) as refused:
        await _erase()
    assert refused.value.count == 3


async def test_a_digest_of_1500_turns_erases(db_engine: Any) -> None:
    ids = list(range(100_000, 101_500))
    assert len(json.dumps(ids)) > 8192
    await _seed(*(_row(id=id) for id in ids))
    await _seed(_digest(ids))
    await _relate(ids)
    counts = await _erase()
    assert (counts["session_memory"], counts["memory_relation"]) == (1501, 1)
    assert await _rows() == (0, 0)


async def test_the_byte_budget_accepts_the_longest_lineage_that_the_edge_cap_accepts(
    db_engine: Any,
) -> None:
    ids = list(range(2**31 - 1 - session_erasure.MAX_LINEAGE_EDGES, 2**31 - 1))
    await _seed(_digest(ids))
    assert (await _erase())["session_memory"] == 1


async def test_retention_then_session_erasure_removes_the_digest(db_engine: Any) -> None:
    turns = await _seed(
        *(_row(days_ago=10, consolidatedAt=_stamp(9)) for _ in range(3)),
    )
    await _seed(_digest(turns))
    async with get_memory_sessionmaker()() as session, session.begin():
        assert await delete_old(session, _stamp(5), limit=10, require_digest=True) == 3
    assert (await _erase())["session_memory"] == 1
    assert await _rows() == (0, 0)


@pytest.mark.parametrize(
    "value", ["12", 5, {"1": 1}, ["1"], [1.5], [True], [0], [-1], [2**31]], ids=repr
)
async def test_a_malformed_source_list_refuses(db_engine: Any, value: Any) -> None:
    await _seed(_digest(value))
    with pytest.raises(SessionErasureConflict):
        await _erase()
    assert await _rows() == (1, 0)


@pytest.mark.parametrize("item", ["1", True, 0, 2**31], ids=repr)
async def test_a_malformed_relation_list_refuses(db_engine: Any, item: Any) -> None:
    (turn,) = await _seed(_row())
    await _relate([turn, item])
    with pytest.raises(SessionErasureConflict):
        await _erase()
    assert await _rows() == (1, 1)


async def test_the_byte_budget_counts_all_memory_rows_of_a_query(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns = await _seed(_row(), _row())
    await _seed(_digest(turns), _digest(turns))
    one_list = len(json.dumps(turns))
    monkeypatch.setattr(session_erasure, "MAX_LINEAGE_BYTES", 2 * one_list - 1)
    with pytest.raises(SessionErasureConflict):
        await _erase()
    assert await _rows() == (4, 0)
    monkeypatch.setattr(session_erasure, "MAX_LINEAGE_BYTES", 2 * one_list)
    assert (await _erase())["session_memory"] == 4


async def test_the_byte_budget_counts_all_relation_rows_of_a_query(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    (turn,) = await _seed(_row())
    await _relate([turn], [turn])
    one_list = len(json.dumps([turn]))
    monkeypatch.setattr(session_erasure, "MAX_LINEAGE_BYTES", 2 * one_list - 1)
    with pytest.raises(SessionErasureConflict):
        await _erase()
    assert await _rows() == (1, 2)
    monkeypatch.setattr(session_erasure, "MAX_LINEAGE_BYTES", 2 * one_list)
    assert (await _erase())["memory_relation"] == 2
