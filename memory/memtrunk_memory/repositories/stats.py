"""Aggregate queries backing the Memory observability page.

Every query is scoped to ONE user — the page shows the caller their OWN memory,
never another user's.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from typing import Any, Final

from sqlalchemy import (
    ColumnElement,
    ScalarSelect,
    Select,
    String,
    and_,
    func,
    literal_column,
    or_,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform import clock
from ..shared.platform.logs import logger
from ..shared.models import (
    MEMORY_RESTATED_TIER,
    MemoryCaptureTurn,
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelation,
    SessionMemory,
)
from . import principals
from .erased_turns import Place, loose_rows
from .retention_skip import deleted_by_retention
from .session_memory import (
    _ARCHIVED_TURN,
    _content_floor,
    _enrichable_turn_conditions,
    _ownership_orm,
    not_subagent_hidden,
    subagent_hidden_clause,
)
from ..shared.entities import normalize_entity
from ..shared.project_scope import _NO_PROJECT, ProjectInjectScope

# Both backlog counts state "the turn has no memory row" as NOT EXISTS, not as a LEFT JOIN with an
# IS NULL test. The planner turns NOT EXISTS into an anti-join on the unique index of
# sessionContentId. On a large table the LEFT JOIN form could pick a merge join with a disk sort
# and run past the statement timeout.
_HAS_MEMORY = (
    select(SessionMemory.id).where(SessionMemory.sessionContentId == MemoryCaptureTurn.id).exists()
)

# The tier is a literal in the SQL text, not a bound parameter. Under a generic plan the planner
# cannot prove the predicate of ix_session_memory_userId_docPath_knowledge from a parameter.
_KNOWLEDGE_TIER = literal_column("'knowledge'", String)


@asynccontextmanager
async def _session_or(
    sm: async_sessionmaker[AsyncSession], session: AsyncSession | None
) -> AsyncIterator[AsyncSession]:
    """Yield *session* if given, else open (and close) a new one from *sm*.

    Lets each stats helper below accept an optional caller-owned session — a
    caller (get_memory_overview, UI page-load perf) can batch several same-table
    reads onto ONE shared session instead of each helper opening its own — while
    every existing standalone caller (session=None) keeps its own short-lived
    ``async with sm() as session`` checkout unchanged.
    """
    if session is not None:
        yield session
        return
    async with sm() as owned:
        yield owned


async def grouped_counts_without_hidden(
    session: AsyncSession, stmt: Select[Any], user_id: str
) -> dict[tuple[Any, ...], int]:
    """The groups of *stmt* (the group columns, then a count) minus the user's hidden rows and
    restatements.

    The statement keeps its own predicate, so a covering index still serves it. The hidden rows
    come from a second statement, which the partial index of revision 0023 serves. A plain
    ``NOT`` on the marker would force a scan of every row of the user. The restatements come from
    a third statement, which the (userId, tier) index serves. The two sets share no row. A group
    that only these rows filled drops out of the result.
    """
    total = {tuple(row[:-1]): row[-1] for row in (await session.execute(stmt)).all()}
    for left_out in (subagent_hidden_clause(user_id), SessionMemory.tier == MEMORY_RESTATED_TIER):
        for row in (await session.execute(stmt.where(left_out))).all():
            # A row that commits between the statements has a key that the total can lack.
            if (key := tuple(row[:-1])) in total:
                total[key] -= row[-1]
    return {key: count for key, count in total.items() if count > 0}


async def tier_counts(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session: AsyncSession | None = None
) -> dict[str, int]:
    stmt = (
        select(SessionMemory.tier, func.count())
        .where(_ownership_orm(user_id))
        .group_by(SessionMemory.tier)
    )
    async with _session_or(sm, session) as session:
        counts = await grouped_counts_without_hidden(session, stmt, user_id)
    return {key[0]: count for key, count in counts.items()}


async def embedding_counts(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session: AsyncSession | None = None
) -> dict[str, int]:
    """How many rows of *user_id* hold a vector and how many still lack one. A row with no content
    counts as neither, because it never gets a vector. Restatements are not counted."""
    owner = _ownership_orm(user_id)
    hidden = subagent_hidden_clause(user_id)
    restated = SessionMemory.tier == MEMORY_RESTATED_TIER
    has_vector = SessionMemory.embedding.is_not(None)
    wants_vector = and_(SessionMemory.embedding.is_(None), func.length(SessionMemory.content) > 0)

    def count(*conditions: ColumnElement[bool]) -> ScalarSelect[int]:
        stmt = select(func.count()).select_from(SessionMemory).where(owner, *conditions)
        return stmt.scalar_subquery()

    stmt = select(
        count(has_vector),
        count(has_vector, hidden),
        count(has_vector, restated),
        count(wants_vector),
        count(wants_vector, hidden),
        count(wants_vector, restated),
    )
    async with _session_or(sm, session) as session:
        counts = [value or 0 for value in (await session.execute(stmt)).one()]
    embedded, hidden_embedded, restated_embedded = counts[:3]
    unembedded, hidden_unembedded, restated_unembedded = counts[3:]
    return {
        "embedded": embedded - hidden_embedded - restated_embedded,
        "unembedded": unembedded - hidden_unembedded - restated_unembedded,
    }


async def knowledge_type_counts(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session: AsyncSession | None = None
) -> dict[str, int]:
    # IS NOT NULL is the predicate of ix_session_memory_userId_knowledgeType and must stay.
    stmt = (
        select(SessionMemory.knowledgeType, func.count())
        .where(_ownership_orm(user_id), SessionMemory.knowledgeType.is_not(None))
        .group_by(SessionMemory.knowledgeType)
    )
    async with _session_or(sm, session) as session:
        counts = await grouped_counts_without_hidden(session, stmt, user_id)
    return {key[0]: count for key, count in counts.items()}


# The overview page waits for this read, and a large store needs many passes.
_LOOSE_COUNT_SECONDS: Final = 2.0


async def project_counts(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session: AsyncSession | None = None
) -> dict[str, int]:
    """The rows of each project. A project also counts the waiting turns with no project that an
    erase of it takes. The group with no project counts them too, because its erase takes them.

    A read of those turns that fails or takes too long leaves the stored counts. It runs in a
    savepoint, because PostgreSQL aborts the whole transaction on a statement error."""
    stmt = (
        select(SessionMemory.project, func.count())
        .where(SessionMemory.userId == user_id)
        .group_by(SessionMemory.project)
    )
    async with _session_or(sm, session) as session:
        counts = await grouped_counts_without_hidden(session, stmt, user_id)
        followers: set[Place] = set()
        try:
            async with session.begin_nested():
                deadline = time.monotonic() + _LOOSE_COUNT_SECONDS
                followers = await loose_rows(session, user_id=user_id, deadline=deadline)
        except Exception as exc:  # noqa: BLE001 - the stored counts stay
            logger.warn(f"[MemoryOverview] waiting turns not counted: {type(exc).__name__}")
    projects = Counter({(key[0] or _NO_PROJECT): count for key, count in counts.items()})
    projects.update(project for _, _, project in followers)
    return dict(projects)


async def graph_counts(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session: AsyncSession | None = None
) -> dict[str, int]:
    """Entity/relation/mention counts in ONE round trip (three scalar subqueries —
    the three tables share no FROM/JOIN key, so a single grouped-aggregate query
    can't combine them; three independent COUNTs in one SELECT can)."""
    entity_owner = MemoryEntity.userId == user_id
    relation_owner = MemoryRelation.userId == user_id
    mention_owner = MemoryEntityMention.userId == user_id
    stmt = select(
        select(func.count()).select_from(MemoryEntity).where(entity_owner).scalar_subquery(),
        select(func.count()).select_from(MemoryRelation).where(relation_owner).scalar_subquery(),
        select(func.count())
        .select_from(MemoryEntityMention)
        .where(mention_owner)
        .scalar_subquery(),
    )
    async with _session_or(sm, session) as session:
        entities, relations, mentions = (await session.execute(stmt)).one()
    return {"entities": entities or 0, "relations": relations or 0, "mentions": mentions or 0}


async def count_knowledge_docs(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session: AsyncSession | None = None
) -> int:
    """Distinct docPath count for *user_id*'s knowledge-tier rows — the Memory
    overview gate (doc-harvest capture; per-user, no shared count)."""
    stmt = (
        select(func.count(func.distinct(SessionMemory.docPath)))
        .select_from(SessionMemory)
        .where(SessionMemory.userId == user_id, SessionMemory.tier == _KNOWLEDGE_TIER)
    )
    async with _session_or(sm, session) as session:
        return (await session.scalar(stmt)) or 0


async def enrichment_backlog(
    sm: async_sessionmaker[AsyncSession],
    *,
    exclude_pairs: Collection[tuple[str, str]] | None = None,
    min_content_chars: int = 0,
    session: AsyncSession | None = None,
    skip: ColumnElement[bool] | None = None,
) -> int:
    """Captured turns that the enrichment worker can select (global — worker state, not user data).

    The count uses the predicate of ``get_unenriched``, so it skips turns under *min_content_chars*,
    turns of a project with memory off, the *exclude_pairs* that the caller resolved and the turns
    that meet *skip*.
    """
    stmt = (
        select(func.count())
        .select_from(MemoryCaptureTurn)
        .where(~_HAS_MEMORY, *_enrichable_turn_conditions(exclude_pairs, min_content_chars, skip))
    )
    async with _session_or(sm, session) as session:
        return (await session.scalar(stmt)) or 0


async def embed_backlog(
    sm: async_sessionmaker[AsyncSession],
    *,
    session: AsyncSession | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """Global embed-pipeline backlog snapshot: how many content-bearing
    rows still need a vector, how many of those are currently withheld by a
    backoff window, and the worst attempts count seen — a severity
    signal, not a capped count (the backoff has no dead-letter ceiling). Global
    (worker state, not user data), mirrors enrichment_backlog's scope. *now*
    (ISO string, default clock.now_iso()) is a keyword-only override so tests
    can pin time, matching fetch_embedding_stale.

    Each subquery is backed by its own PG-only partial index (migration
    0001_memory_baseline) scoped to exactly the predicate it filters on, so the
    planner can avoid a full scan of `session_memory` at production scale.
    `content` is NOT NULL at the schema level, so `content IS NOT NULL` is a
    dead conjunct here — only `length(content) > 0` can ever be false.
    """
    if now is None:
        now = clock.now_iso()
    eligible = func.length(SessionMemory.content) > 0
    stmt = select(
        select(func.count())
        .select_from(SessionMemory)
        .where(eligible, SessionMemory.embedding.is_(None))
        .scalar_subquery(),
        select(func.count())
        .select_from(SessionMemory)
        .where(
            eligible,
            SessionMemory.embedNextAttemptAt.is_not(None),
            SessionMemory.embedNextAttemptAt > now,
        )
        .scalar_subquery(),
        select(func.coalesce(func.max(SessionMemory.embedAttempts), 0))
        .select_from(SessionMemory)
        .where(eligible, SessionMemory.embedAttempts > 0)
        .scalar_subquery(),
    )
    async with _session_or(sm, session) as session:
        null_embedding, quarantined, max_attempts = (await session.execute(stmt)).one()
    return {
        "nullEmbedding": null_embedding or 0,
        "quarantined": quarantined or 0,
        "maxAttempts": max_attempts,
    }


async def awaiting_embedding_by_project(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    min_content_chars: int = 0,
    session: AsyncSession | None = None,
) -> dict[str, int]:
    """Per-project count of the caller's own MemoryCaptureTurn rows with no matching
    SessionMemory yet, minus every project whose inject state resolves OFF, every turn that
    retention would delete again and every turn under *min_content_chars* (0 = no floor) — the backlog the enrichment worker will
    actually process for this user (mirrors get_unenriched's anti-join, self-scoped and grouped).

    The exclusion is resolved in PYTHON over the grouped result rather than as the
    exact-key SQL NOT-EXISTS it used to be: inject is a tri-state whose effective value
    comes from the nearest explicitly-set ancestor, so a rowless descendant of a
    disabled root is disabled too — and no anti-join can express that segment walk. The
    "(none)" NULL-project bucket is global, never disable-able, and always survives."""
    stmt = (
        select(MemoryCaptureTurn.project, func.count())
        .where(MemoryCaptureTurn.userId == user_id, ~_HAS_MEMORY, ~_ARCHIVED_TURN)
        .group_by(MemoryCaptureTurn.project)
    )
    if min_content_chars > 0:
        stmt = stmt.where(_content_floor(min_content_chars))
    if (skip := await deleted_by_retention(sm)) is not None:
        stmt = stmt.where(~skip)
    async with _session_or(sm, session) as session:
        scope = ProjectInjectScope(
            explicit_on=frozenset(await principals.get_enabled_projects(session, user_id)),
            explicit_off=frozenset(await principals.get_disabled_projects(session, user_id)),
        )
        counts = {(row[0] or _NO_PROJECT): row[1] for row in (await session.execute(stmt)).all()}
    return {project: count for project, count in counts.items() if not scope.is_excluded(project)}


async def awaiting_consolidation_by_project(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session: AsyncSession | None = None
) -> dict[str, int]:
    """Per-project count of the caller's own working-tier memories not yet consolidated
    to episodic (the digest input — mirrors get_working_turns/consolidate_working_to_episodic,
    self-scoped and grouped instead of per-session)."""
    stmt = (
        select(SessionMemory.project, func.count())
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.tier == "working",
            SessionMemory.consolidatedAt.is_(None),
        )
        .group_by(SessionMemory.project)
    )
    async with _session_or(sm, session) as session:
        return {(row[0] or _NO_PROJECT): row[1] for row in (await session.execute(stmt)).all()}


async def browse_memories(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    tier: str | None = None,
    knowledge_type: str | None = None,
    project: str | None = None,
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Paged browse of the caller's own memories. Restatements show only when *tier* asks for
    them."""
    where = [_ownership_orm(user_id), not_subagent_hidden(user_id)]
    where.append(SessionMemory.tier == tier if tier else SessionMemory.tier != MEMORY_RESTATED_TIER)
    if knowledge_type:
        where.append(SessionMemory.knowledgeType == knowledge_type)
    if project:
        where.append(SessionMemory.project == project)
    if q:
        where.append(func.lower(SessionMemory.content).contains(q.lower()))

    async with sm() as session:
        total = await session.scalar(select(func.count()).select_from(SessionMemory).where(*where))
        rows = (
            await session.scalars(
                select(SessionMemory)
                .where(*where)
                .order_by(SessionMemory.ts.desc(), SessionMemory.id.desc())
                .limit(min(limit, 200))
                .offset(offset)
            )
        ).all()
    return {
        "total": total or 0,
        "rows": [
            {
                "id": r.id,
                "ts": r.ts,
                "tier": r.tier,
                "role": r.role,
                "knowledgeType": r.knowledgeType,
                "project": r.project,
                "sessionId": r.sessionId,
                "content": r.content,
                "confidence": r.confidence,
                "reinforcements": r.reinforcements,
                "isLatest": r.isLatest,
                "importance": r.importance,
                "sourceIds": r.sourceIds,
            }
            for r in rows
        ],
    }


def _entity_ids_in_project(user_id: str, project: str) -> Select[tuple[int]]:
    """Ids of *user_id*'s entities mentioned by at least one of their memories in *project*."""
    return (
        select(MemoryEntityMention.entityId)
        .join(SessionMemory, SessionMemory.id == MemoryEntityMention.memoryId)
        .where(
            MemoryEntityMention.userId == user_id,
            SessionMemory.userId == user_id,
            SessionMemory.project == project,
        )
    )


async def browse_entities(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    entity_type: str | None = None,
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
    project: str | None = None,
) -> dict[str, Any]:
    """Paged browse of the caller's entities, most mentioned first.

    ``total`` counts every entity that matches the filters, ignoring *limit* and *offset*.
    """
    where = [MemoryEntity.userId == user_id]
    if project is not None:
        where.append(MemoryEntity.id.in_(_entity_ids_in_project(user_id, project)))
    if entity_type:
        where.append(MemoryEntity.entityType == entity_type)
    if q:
        where.append(MemoryEntity.normalizedName.contains(q.lower()))
    async with sm() as session:
        total = await session.scalar(select(func.count()).select_from(MemoryEntity).where(*where))
        rows = (
            await session.scalars(
                select(MemoryEntity)
                .where(*where)
                .order_by(MemoryEntity.mentionCount.desc(), MemoryEntity.id.desc())
                .limit(min(limit, 200))
                .offset(offset)
            )
        ).all()
    return {
        "total": total or 0,
        "rows": [
            {
                "id": r.id,
                "name": r.name,
                "entityType": r.entityType,
                "mentionCount": r.mentionCount,
                "firstSeenTs": r.firstSeenTs,
                "lastSeenTs": r.lastSeenTs,
            }
            for r in rows
        ],
    }


async def entity_subgraph(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    entity_name: str,
    limit: int = 60,
    project: str | None = None,
) -> dict[str, Any]:
    """1-hop neighborhood of an entity (nodes + latest edges) for the graph viz.

    A found center adds ``centerId``, its entity id; a missing center returns empty nodes and edges.

    With *project*, the center and every neighbor must be mentioned by the caller's memories
    in that project, so an entity seen only elsewhere never leaks into a project-scoped read.
    """
    owner = MemoryEntity.userId == user_id
    in_project = None if project is None else _entity_ids_in_project(user_id, project)
    center_where = [owner, MemoryEntity.normalizedName == normalize_entity(entity_name)]
    edge_where = [
        MemoryRelation.userId == user_id,
        MemoryRelation.isLatest.is_(True),
    ]
    if in_project is not None:
        center_where.append(MemoryEntity.id.in_(in_project))
        edge_where += [
            MemoryRelation.sourceEntityId.in_(in_project),
            MemoryRelation.targetEntityId.in_(in_project),
        ]
    async with sm() as session:
        center = await session.scalar(select(MemoryEntity).where(*center_where))
        if center is None:
            return {"nodes": [], "edges": []}
        edges = (
            (
                await session.execute(
                    select(MemoryRelation)
                    .where(
                        *edge_where,
                        or_(
                            MemoryRelation.sourceEntityId == center.id,
                            MemoryRelation.targetEntityId == center.id,
                        ),
                    )
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
        neighbor_ids = {center.id}
        for e in edges:
            neighbor_ids.add(e.sourceEntityId)
            neighbor_ids.add(e.targetEntityId)
        nodes = (
            await session.scalars(
                select(MemoryEntity).where(MemoryEntity.id.in_(list(neighbor_ids)))
            )
        ).all()
    return {
        "centerId": center.id,
        "nodes": [
            {"id": n.id, "name": n.name, "entityType": n.entityType, "mentionCount": n.mentionCount}
            for n in nodes
        ],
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


__all__ = [
    "tier_counts",
    "knowledge_type_counts",
    "project_counts",
    "graph_counts",
    "count_knowledge_docs",
    "embed_backlog",
    "enrichment_backlog",
    "awaiting_embedding_by_project",
    "awaiting_consolidation_by_project",
    "browse_memories",
    "browse_entities",
    "entity_subgraph",
]
