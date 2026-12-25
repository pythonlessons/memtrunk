"""``memory_graph`` reads the relations of the center in pages, under a recall switch."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import json
from typing import Any

import pytest
from sqlalchemy import event, select

from memtrunk_memory.repositories import recall_entities as entity_reads
from memtrunk_memory.shared.models import MemoryEntity, MemoryRelation
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from tests.linked_recall_scenarios import switches
from tests.project_pool_support import BOB
from tests.recall_entity_scenarios import OTHER, note
from tests.test_recall_entity_tools import ON_AUTH, _around, pool  # noqa: F401
from tests.test_recall_loop_scope import PROJECT, providers  # noqa: F401


@ON_AUTH
async def test_the_relations_are_read_in_pages(pool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first page holds no open relation. The answer keeps the order of the ids."""
    monkeypatch.setattr(entity_reads, "_EDGE_PAGE", 2)
    projects = (PROJECT, PROJECT, PROJECT, OTHER, PROJECT, OTHER, OTHER)
    for number, project in enumerate(projects):
        await note(project, "hub", f"n{number}", relations=[("hub", f"n{number}")])

    await switches(BOB, off=(PROJECT,), links={})

    assert (await _around("hub", limit=2))[1] == [("hub", "n3"), ("hub", "n5")]
    assert (await _around("hub"))[1] == [("hub", "n3"), ("hub", "n5"), ("hub", "n6")]


@ON_AUTH
async def test_the_mentions_of_the_center_are_read_one_time(
    pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(entity_reads, "_EDGE_PAGE", 2)
    for number in range(5):
        await note(OTHER, "hub", f"n{number}", relations=[("hub", f"n{number}")])
    await switches(BOB, off=(PROJECT,), links={})
    async with get_memory_sessionmaker()() as session:
        hub = await session.scalar(select(MemoryEntity.id).where(MemoryEntity.name == "hub"))
    read: list[list[Any]] = []

    def record(conn: Any, cursor: Any, statement: str, parameters: Any, *args: Any) -> None:
        if "GROUP BY memory_entity_mention" in statement:
            lists = [json.loads(p) for p in parameters if str(p).startswith("[")]
            read.extend(ids for ids in lists if ids and isinstance(ids[0], int))

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_cursor_execute", record)
    try:
        await _around("hub")
    finally:
        event.remove(engine, "before_cursor_execute", record)

    # One read of the ends for each of the three pages, and none asks for the center again.
    assert len(read) == 3 and not any(hub in ids for ids in read)


@ON_AUTH
async def test_the_relations_come_in_the_order_of_their_ids(pool) -> None:
    await note(OTHER, "hub", "into", relations=[("into", "hub")])
    await note(OTHER, "hub", "from", relations=[("hub", "from")])

    await switches(BOB, off=(PROJECT,), links={})

    assert (await _around("hub", limit=1))[1] == [("into", "hub")]


@ON_AUTH
async def test_a_full_limit_stops_the_relation_reads(pool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entity_reads, "_EDGE_PAGE", 2)
    for number in range(8):
        await note(OTHER, "hub", f"n{number}", relations=[("hub", f"n{number}")])
    await switches(BOB, off=(PROJECT,), links={})
    loaded: list[int] = []

    def record(relation: MemoryRelation, _context: Any) -> None:
        loaded.append(relation.id)

    event.listen(MemoryRelation, "load", record)
    try:
        _, edges = await _around("hub", limit=3)
    finally:
        event.remove(MemoryRelation, "load", record)

    assert edges == [("hub", "n0"), ("hub", "n1"), ("hub", "n2")]
    assert len(loaded) == 4
