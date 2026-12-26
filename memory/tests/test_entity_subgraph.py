"""entity_subgraph returns the resolved centre's id as ``centerId`` next to nodes and edges."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from memtrunk_memory.repositories.stats import entity_subgraph
from memtrunk_memory.shared.models import MemoryEntity, MemoryRelation
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_TS = "2026-01-01T10:00:00.000Z"


def _entity(name: str, entity_type: str = "concept", user_id: str = "u1") -> MemoryEntity:
    return MemoryEntity(
        userId=user_id,
        name=name,
        normalizedName=name.casefold(),
        entityType=entity_type,
        mentionCount=1,
        firstSeenTs=_TS,
        lastSeenTs=_TS,
    )


def _relation(source: MemoryEntity, target: MemoryEntity, user_id: str = "u1") -> MemoryRelation:
    return MemoryRelation(
        userId=user_id,
        sourceEntityId=source.id,
        targetEntityId=target.id,
        relationType="uses",
        weight=1.0,
        isLatest=True,
        createdAt=_TS,
    )


async def _seed(session: AsyncSession, *entities: MemoryEntity) -> None:
    session.add_all(entities)
    await session.flush()


@contextmanager
def _reversed_scans(engine: AsyncEngine) -> Iterator[None]:
    """SQLite reads each statement without ORDER BY in the reverse order."""

    def reverse(connection: Any, *_args: Any) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA reverse_unordered_selects = ON")
        cursor.close()

    event.listen(engine.sync_engine, "checkout", reverse)
    try:
        yield
    finally:
        event.remove(engine.sync_engine, "checkout", reverse)


async def test_center_id_matches_the_entity_the_edges_hang_off(db_engine):
    sm = get_memory_sessionmaker()
    async with sm() as session:
        postgres, alembic = _entity("Postgres", "tool"), _entity("Alembic", "tool")
        await _seed(session, postgres, alembic)
        session.add(_relation(postgres, alembic))
        await session.commit()

    graph = await entity_subgraph(sm, user_id="u1", entity_name="postgres")

    assert graph["centerId"] == postgres.id
    assert {n["id"] for n in graph["nodes"]} == {postgres.id, alembic.id}
    assert [e["source"] for e in graph["edges"]] == [postgres.id]


async def test_center_id_follows_the_resolved_entity_when_surface_names_collide(db_engine):
    sm = get_memory_sessionmaker()
    async with sm() as session:
        concept, tool = _entity("Redis", "concept"), _entity("Redis", "tool")
        left, right = _entity("Cache"), _entity("Queue")
        await _seed(session, concept, tool, left, right)
        session.add_all([_relation(concept, left), _relation(tool, right)])
        await session.commit()

    graph = await entity_subgraph(sm, user_id="u1", entity_name="Redis")

    center_id = graph["centerId"]
    assert center_id in {concept.id, tool.id}
    assert center_id in {n["id"] for n in graph["nodes"]}
    assert graph["edges"]
    assert all(center_id in (e["source"], e["target"]) for e in graph["edges"])
    expected_neighbor = {concept.id: left.id, tool.id: right.id}[center_id]
    assert {n["id"] for n in graph["nodes"]} == {center_id, expected_neighbor}


async def test_missing_center_has_no_center_id(db_engine):
    graph = await entity_subgraph(get_memory_sessionmaker(), user_id="u1", entity_name="nope")

    assert graph == {"nodes": [], "edges": []}


async def test_two_equal_reads_return_the_same_graph_above_the_limit(db_engine):
    sm = get_memory_sessionmaker()
    async with sm() as session:
        # "tool" goes in first. The index on the name and the type then reads against the id order.
        center, namesake = _entity("Redis", "tool"), _entity("Redis", "concept")
        others = [_entity(f"service-{n}") for n in range(4)]
        await _seed(session, center, namesake, *others)
        relations = [_relation(center, other) for other in others[:2]]
        relations += [_relation(other, center) for other in others[2:]]
        for relation in relations:
            session.add(relation)
            await session.flush()
        await session.commit()

    async def read() -> dict:
        return await entity_subgraph(sm, user_id="u1", entity_name="redis", limit=3)

    first = await read()
    with _reversed_scans(db_engine):
        second = await read()

    assert first == second
    assert first["centerId"] == center.id
    assert [e["id"] for e in first["edges"]] == [r.id for r in relations[:3]]
    assert [n["id"] for n in first["nodes"]] == [center.id, *(other.id for other in others[:3])]
