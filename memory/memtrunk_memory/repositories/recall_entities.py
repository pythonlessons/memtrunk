"""The entity reads of the memory tools, under the recall switches of the user.

An entity or a relation shows when a note behind it is in a project with recall on, or has no
project. A count holds those notes only. With no project off, these reads are the reads of
``stats``.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from sqlalchemy import ColumnElement, Select, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.entities import normalize_entity
from ..shared.models import MemoryEntity, MemoryEntityMention, MemoryRelation, SessionMemory
from ..shared.project_scope import ProjectInjectScope
from .graph import _row_ids
from .id_sets import id_select, plan_with_values
from .stats import _entity_ids_in_project, browse_entities, entity_subgraph


async def _closed_projects(
    session: AsyncSession, user_id: str, scope: ProjectInjectScope
) -> list[str]:
    """The projects of the rows of *user_id* that have recall off."""
    stmt = select(SessionMemory.project).where(SessionMemory.userId == user_id).distinct()
    projects = await session.scalars(stmt)
    return [name for name in projects if name is not None and scope.is_excluded(name)]


def _open_row(closed: Collection[str]) -> ColumnElement[bool]:
    return or_(SessionMemory.project.is_(None), SessionMemory.project.not_in(closed))


def _open_mentions(user_id: str, closed: Collection[str]) -> Select[Any]:
    """For each entity of *user_id*: how many rows of an open project mention it, and the first
    and the last time of those rows."""
    seen = func.coalesce(SessionMemory.enrichedAt, SessionMemory.ts)
    return (
        select(
            MemoryEntityMention.entityId,
            func.count().label("mentions"),
            func.min(seen).label("first"),
            func.max(seen).label("last"),
        )
        .join(SessionMemory, SessionMemory.id == MemoryEntityMention.memoryId)
        .where(
            MemoryEntityMention.userId == user_id,
            SessionMemory.userId == user_id,
            _open_row(closed),
        )
        .group_by(MemoryEntityMention.entityId)
    )


def _entity_fields(entity: MemoryEntity, mentions: int) -> dict[str, Any]:
    return {
        "id": entity.id,
        "name": entity.name,
        "entityType": entity.entityType,
        "mentionCount": mentions,
    }


async def recall_entities(
    sm: async_sessionmaker[AsyncSession],
    *,
    scope: ProjectInjectScope,
    user_id: str,
    entity_type: str | None,
    q: str | None,
    limit: int,
    project: str | None,
) -> list[dict[str, Any]]:
    """The rows of ``browse_entities`` that a tool may show, most mentioned first. *limit* counts
    after the filter."""
    if not scope.explicit_off:
        page = await browse_entities(
            sm,
            user_id=user_id,
            entity_type=entity_type,
            q=q,
            limit=limit,
            project=project,
        )
        return page["rows"]
    where = [MemoryEntity.userId == user_id]
    if project is not None:
        where.append(MemoryEntity.id.in_(_entity_ids_in_project(user_id, project)))
    if entity_type:
        where.append(MemoryEntity.entityType == entity_type)
    if q:
        where.append(MemoryEntity.normalizedName.contains(q.lower()))
    async with sm() as session:
        closed = await _closed_projects(session, user_id, scope)
        seen = _open_mentions(user_id, closed).subquery()
        stmt = (
            select(MemoryEntity, seen.c.mentions, seen.c.first, seen.c.last)
            .join(seen, seen.c.entityId == MemoryEntity.id)
            .where(*where)
            .order_by(seen.c.mentions.desc(), MemoryEntity.id.desc())
            .limit(limit)
        )
        rows = (await session.execute(stmt)).all()
    return [
        _entity_fields(entity, mentions) | {"firstSeenTs": first, "lastSeenTs": last}
        for entity, mentions, first, last in rows
    ]


async def recall_subgraph(
    sm: async_sessionmaker[AsyncSession],
    *,
    scope: ProjectInjectScope,
    user_id: str,
    entity_name: str,
    limit: int,
    project: str | None,
) -> dict[str, Any]:
    """``entity_subgraph`` as a tool may show it. A relation needs an open note of its own and an
    open mention of both ends. *limit* counts after the filter."""
    if not scope.explicit_off:
        return await entity_subgraph(
            sm, user_id=user_id, entity_name=entity_name, limit=limit, project=project
        )
    center_where = [
        MemoryEntity.userId == user_id,
        MemoryEntity.normalizedName == normalize_entity(entity_name),
    ]
    edge_where = [MemoryRelation.userId == user_id, MemoryRelation.isLatest.is_(True)]
    if project is not None:
        in_project = _entity_ids_in_project(user_id, project)
        center_where.append(MemoryEntity.id.in_(in_project))
        edge_where += [
            MemoryRelation.sourceEntityId.in_(in_project),
            MemoryRelation.targetEntityId.in_(in_project),
        ]
    async with sm() as session:
        await plan_with_values(session)
        closed = await _closed_projects(session, user_id, scope)
        # One name can have one entity for each type.
        named = select(MemoryEntity.id).where(*center_where)
        stmt = _open_mentions(user_id, closed).where(MemoryEntityMention.entityId.in_(named))
        found = (await session.execute(stmt)).all()
        if not found:
            return {"nodes": [], "edges": []}
        center = min(row.entityId for row in found)
        ends = or_(MemoryRelation.sourceEntityId == center, MemoryRelation.targetEntityId == center)
        stmt = select(MemoryRelation).where(*edge_where, ends).order_by(MemoryRelation.id)
        edges = (await session.scalars(stmt)).all()
        sources = {edge.id: _row_ids(edge.sourceMemoryIds) for edge in edges}
        stmt = select(SessionMemory.id).where(
            SessionMemory.userId == user_id,
            SessionMemory.id.in_(id_select(session, set().union(*sources.values()))),
            _open_row(closed),
        )
        open_sources = set(await session.scalars(stmt))
        ids = {center} | {e.sourceEntityId for e in edges} | {e.targetEntityId for e in edges}
        stmt = _open_mentions(user_id, closed).where(
            MemoryEntityMention.entityId.in_(id_select(session, ids))
        )
        counts = {row.entityId: row.mentions for row in await session.execute(stmt)}
        edges = [
            edge
            for edge in edges
            if sources[edge.id] & open_sources
            and edge.sourceEntityId in counts
            and edge.targetEntityId in counts
        ][:limit]
        shown = {center} | {e.sourceEntityId for e in edges} | {e.targetEntityId for e in edges}
        stmt = select(MemoryEntity).where(
            MemoryEntity.userId == user_id, MemoryEntity.id.in_(id_select(session, shown))
        )
        nodes = (await session.scalars(stmt.order_by(MemoryEntity.id))).all()
    return {
        "centerId": center,
        "nodes": [_entity_fields(node, counts[node.id]) for node in nodes],
        "edges": [
            {
                "id": e.id,
                "source": e.sourceEntityId,
                "target": e.targetEntityId,
                "relationType": e.relationType,
                "weight": e.weight,
                "tvalid": e.tvalid,
                "tvalidEnd": e.tvalidEnd,
            }
            for e in edges
        ],
    }


__all__ = ["recall_entities", "recall_subgraph"]
