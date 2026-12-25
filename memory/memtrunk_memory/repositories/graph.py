"""Repository for the memory knowledge graph: MemoryEntity,
MemoryEntityMention, MemoryRelation.

Writes come from enrichment (entities + mentions) and the LLM-digest consolidation
pass (relations), userId-scoped (no cross-user oracle). The delete paths remove
mentions and relations through this module, which then reconciles the entities.
A session erase does not delete a relation that another memory row still supports.
``release_relations`` takes the erased rows out of its sources.
The reads for the /api/memory graph views live in the sibling stats.py (a separate
repository).

Lock order on PostgreSQL. One advisory lock covers the graph. ``upsert_entities`` takes it
shared. ``release_relations``, ``delete_relations`` and ``reconcile_entities`` take it
exclusive. A transaction holds it until it ends. Two rules prevent a deadlock, and the caller
must obey both:

* After ``upsert_entities``, a writer writes only graph rows (entity, mention, relation).
* A delete transaction deletes and updates all its other rows first. It calls
  ``release_relations`` or ``delete_relations``, and then ``reconcile_entities``, as its last
  steps.

The erase lock of repositories/erase_guard.py comes before this lock.

Two exceptions exist. ``ingestion/doc_sync.py`` inserts rows after ``delete_knowledge_path``. That
call takes no lock, because no writer links mentions to a row with a ``docPath``.
``admin/projects.py`` ``delete_project`` deletes capture turns, recall queries and the share
membership after the memory delete. No graph writer writes those tables, and the order keeps
memory rows before capture turns, as the session erase does.

The graph is NOT a retrieval stream: the ``graph_search`` RRF leg was cut after a
paired LoCoMo full-1,540 reverse ablation measured it non-positive on every
metric (recall_all@5 −0.0084, McNemar p=0.019) with the multi-hop category it
existed for dead even.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from itertools import batched
from typing import Any, Final

from sqlalchemy import ColumnElement, Select, delete, exists, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryEntity, MemoryEntityMention, MemoryRelation, SessionMemory
from ..shared.entities import normalize_entity
from ..shared.text_scrub import is_only_redaction
from .id_sets import id_select, list_pages, naming, plan_with_values

_ID_CHUNK = 500  # asyncpg limits the bind parameters of one statement
# One key for all users, so no key order exists. A capture session key always holds a colon.
_GRAPH_LOCK_KEY = "memory-entity-graph"
# The column default. A relation keeps the highest weight of its sources, so the weight of the
# sources that remain after an erase is not known.
_DEFAULT_WEIGHT: Final = 0.5


async def _lock_entity_graph(session: AsyncSession, *, exclusive: bool = False) -> None:
    """Lock the graph until the transaction ends. SQLite has one writer and takes no lock."""
    if session.bind.dialect.name != "postgresql":
        return
    function = "pg_advisory_xact_lock" if exclusive else "pg_advisory_xact_lock_shared"
    statement = text(f"SELECT {function}(hashtextextended(:key, 0))")
    await session.execute(statement, {"key": _GRAPH_LOCK_KEY})


async def upsert_entities(
    session: AsyncSession,
    *,
    user_id: str,
    names: Sequence[str],
    ts_iso: str,
    entity_type: str = "concept",
) -> dict[str, int]:
    """Insert-or-touch entities for *names*; return {normalizedName: entityId}. An empty name and a
    name that is only a redaction have no entry in the result.

    Dedup is by (userId, normalizedName) across ALL types — a deterministic
    'concept' mention and a later LLM-typed entity must land on the same node.
    When an existing 'concept' node is re-seen with a real type, the type is
    UPGRADED in place (the LLM knows more than the regex did).

    The insert-of-missing-keys step is a dialect-guarded
    INSERT ... ON CONFLICT DO UPDATE on the (userId, entityType,
    normalizedName) unique index (postgresql at runtime, sqlite in tests) —
    two enrichment batches racing the same brand-new name (always
    entityType='concept' on the enrichment path) both land safely instead of
    the loser raising a UniqueViolationError that poisons the caller's shared
    transaction. Caller commits.

    The shared graph lock comes before the first read. ``reconcile_entities`` then cannot
    delete an entity before this writer links its mention and commits. See the lock order
    in the module docstring.
    """
    wanted: dict[str, str] = {}
    for name in names:
        key = normalize_entity(name)[:200]
        # A name that is only a redaction would join unrelated rows in one node.
        if key and not is_only_redaction(key):
            wanted.setdefault(key, name.strip())
    if not wanted:
        return {}

    await _lock_entity_graph(session)
    rows = (
        await session.scalars(
            select(MemoryEntity).where(
                MemoryEntity.userId == user_id,
                MemoryEntity.normalizedName.in_(list(wanted)),
            )
        )
    ).all()
    found: dict[str, int] = {}
    for row in rows:
        found[row.normalizedName] = row.id
        row.mentionCount += 1
        row.lastSeenTs = ts_iso
        if entity_type != "concept" and row.entityType == "concept":
            row.entityType = entity_type

    insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
    for key, surface in wanted.items():
        if key in found:
            continue
        stmt = (
            insert(MemoryEntity)
            .values(
                userId=user_id,
                name=surface[:200],
                normalizedName=key,
                entityType=entity_type,
                mentionCount=1,
                firstSeenTs=ts_iso,
                lastSeenTs=ts_iso,
            )
            .on_conflict_do_update(
                index_elements=[
                    MemoryEntity.userId,
                    MemoryEntity.entityType,
                    MemoryEntity.normalizedName,
                ],
                set_={"mentionCount": MemoryEntity.mentionCount + 1, "lastSeenTs": ts_iso},
            )
            .returning(MemoryEntity.id)
        )
        found[key] = (await session.execute(stmt)).scalar_one()
    return found


async def link_mentions(
    session: AsyncSession, *, user_id: str, entity_ids: Sequence[int], memory_id: int
) -> None:
    """Link *entity_ids* to *memory_id*, skipping already-linked pairs (caller commits)."""
    if not entity_ids:
        return
    existing = set(
        (
            await session.scalars(
                select(MemoryEntityMention.entityId).where(
                    MemoryEntityMention.memoryId == memory_id,
                    MemoryEntityMention.entityId.in_(list(entity_ids)),
                )
            )
        ).all()
    )
    session.add_all(
        [
            MemoryEntityMention(entityId=eid, memoryId=memory_id, userId=user_id)
            for eid in dict.fromkeys(entity_ids)
            if eid not in existing
        ]
    )


async def upsert_relation(
    session: AsyncSession,
    *,
    user_id: str,
    source_entity_id: int,
    target_entity_id: int,
    relation_type: str,
    weight: float,
    source_memory_ids: list[int],
    ts_iso: str,
    tvalid: str | None = None,
) -> int:
    """Merge-or-insert the latest (source, target, type) edge; return its id.

    Same-triple re-extraction MERGES (provenance union, max weight, tvalid kept
    from first sighting) — versioning/supersession is reserved for
    ``supersede_relation`` (the LLM pass invokes it when it detects a validity
    end, with bi-temporal semantics). Caller commits.
    """
    weight = min(max(weight, 0.0), 1.0)
    existing = await session.scalar(
        select(MemoryRelation).where(
            MemoryRelation.userId == user_id,
            MemoryRelation.sourceEntityId == source_entity_id,
            MemoryRelation.targetEntityId == target_entity_id,
            MemoryRelation.relationType == relation_type,
            MemoryRelation.isLatest.is_(True),
        )
    )
    if existing is not None:
        merged = sorted(set(existing.sourceMemoryIds or []) | set(source_memory_ids))
        existing.sourceMemoryIds = merged
        existing.weight = max(existing.weight, weight)
        return existing.id
    relation = MemoryRelation(
        userId=user_id,
        sourceEntityId=source_entity_id,
        targetEntityId=target_entity_id,
        relationType=relation_type,
        weight=weight,
        sourceMemoryIds=sorted(set(source_memory_ids)),
        tvalid=tvalid,
        isLatest=True,
        createdAt=ts_iso,
    )
    session.add(relation)
    await session.flush()
    return relation.id


async def supersede_relation(
    session: AsyncSession,
    *,
    user_id: str,
    old_relation_id: int,
    new_relation_id: int,
    tvalid_end: str,
) -> None:
    """Bi-temporal close-out: stamp the old edge's validity end and successor
    instead of deleting it (as-of queries keep working). Caller commits."""
    await session.execute(
        update(MemoryRelation)
        .where(MemoryRelation.id == old_relation_id, MemoryRelation.userId == user_id)
        .values(isLatest=False, tvalidEnd=tvalid_end, supersededBy=new_relation_id)
    )


async def delete_mentions(
    session: AsyncSession, *predicates: ColumnElement[bool]
) -> tuple[int, set[tuple[str, int]]]:
    """Delete the matching mentions. Return the count and the (userId, entityId) pairs."""
    stmt = delete(MemoryEntityMention).where(*predicates)
    returning = stmt.returning(MemoryEntityMention.userId, MemoryEntityMention.entityId)
    rows = (await session.execute(returning)).all()
    return len(rows), {(user_id, entity_id) for user_id, entity_id in rows}


async def delete_relations(
    session: AsyncSession, *predicates: ColumnElement[bool]
) -> tuple[int, set[tuple[str, int]]]:
    """Delete the matching relations. Return the count and the (userId, entityId) endpoints.

    A writer can update a relation, so the exclusive graph lock comes first.
    """
    await _lock_entity_graph(session, exclusive=True)
    stmt = delete(MemoryRelation).where(*predicates)
    returning = stmt.returning(
        MemoryRelation.userId, MemoryRelation.sourceEntityId, MemoryRelation.targetEntityId
    )
    rows = (await session.execute(returning)).all()
    return len(rows), {(user_id, end) for user_id, *ends in rows for end in ends}


async def release_relations(
    session: AsyncSession, user_id: str, gone_ids: Collection[int]
) -> tuple[int, set[tuple[str, int]]]:
    """Take *gone_ids*, ids of deleted memory rows of *user_id*, out of the relations of the user.

    A relation keeps the sources that still exist for the user. With no such source, the relation
    goes. A change keeps the state of a closed relation. It never refuses. Call it after the memory
    rows are deleted. Return the count of deleted relations and their (userId, entityId) endpoints
    for ``reconcile_entities``. The caller commits.
    """
    if not gone_ids:
        return 0, set()
    # A writer can add a source to a relation, so the lock comes before the first read.
    await _lock_entity_graph(session, exclusive=True)
    gone = set(gone_ids)
    owned = MemoryRelation.userId == user_id
    await plan_with_values(session)
    touched = naming(session, MemoryRelation.id, MemoryRelation.sourceMemoryIds, gone)
    named = (await session.scalars(touched.where(owned))).all()
    unsupported: list[int] = []
    pages = list_pages(
        session, MemoryRelation.id, MemoryRelation.sourceMemoryIds, named, MemoryRelation.tvalid
    )
    async for page in pages:
        remaining = {relation_id: _row_ids(value) - gone for relation_id, value, _ in page}
        statement = select(SessionMemory.id, SessionMemory.ts, SessionMemory.enrichedAt).where(
            SessionMemory.userId == user_id,
            SessionMemory.id.in_(id_select(session, set().union(*remaining.values()))),
        )
        alive = {row.id: row for row in await session.execute(statement)}
        kept: list[dict[str, Any]] = []
        for relation_id, _, tvalid in page:
            if not (sources := sorted(remaining[relation_id] & alive.keys())):
                unsupported.append(relation_id)
                continue
            kept.append(
                {
                    "id": relation_id,
                    "sourceMemoryIds": sources,
                    "weight": _DEFAULT_WEIGHT,
                    "tvalid": None if tvalid is None else min(alive[i].ts for i in sources),
                    "createdAt": min(alive[i].enrichedAt for i in sources),
                }
            )
        # An empty list must not reach ``execute``. SQLAlchemy 2 does not promise to send no
        # statement for it.
        if kept:
            await session.execute(update(MemoryRelation), kept)
    if not unsupported:
        return 0, set()
    return await delete_relations(
        session, owned, MemoryRelation.id.in_(id_select(session, unsupported))
    )


def _row_ids(value: Any) -> set[int]:
    """The entries of a stored source list that can name a row."""
    values = value if isinstance(value, list) else []
    return {i for i in values if type(i) is int and 0 < i < 2**31}


async def reconcile_entities(session: AsyncSession, touched: Collection[tuple[str, int]]) -> None:
    """Recount the mentions of the *touched* (userId, entityId) pairs and delete unused entities.

    An entity is unused when no mention and no relation names it. A missing id is ignored.
    The caller commits.

    The exclusive graph lock is a statement of its own on purpose. On PostgreSQL READ
    COMMITTED it waits for each writer and each other cleanup. The later statements take a
    new snapshot, which sees what those transactions committed.
    """
    if not touched:
        return
    await _lock_entity_graph(session, exclusive=True)
    by_user: defaultdict[str, set[int]] = defaultdict(set)
    for user_id, entity_id in touched:
        by_user[user_id].add(entity_id)
    mentions = (
        select(func.count())
        .where(MemoryEntityMention.entityId == MemoryEntity.id)
        .scalar_subquery()
    )
    for user_id, entity_ids in sorted(by_user.items()):
        # userId leads both relation indexes.
        owned_relation = exists().where(MemoryRelation.userId == user_id)
        as_source = owned_relation.where(MemoryRelation.sourceEntityId == MemoryEntity.id)
        as_target = owned_relation.where(MemoryRelation.targetEntityId == MemoryEntity.id)
        for chunk in batched(sorted(entity_ids), _ID_CHUNK):
            owned = (MemoryEntity.userId == user_id, MemoryEntity.id.in_(chunk))
            await session.execute(update(MemoryEntity).where(*owned).values(mentionCount=mentions))
            unused = (MemoryEntity.mentionCount == 0, ~as_source, ~as_target)
            await session.execute(delete(MemoryEntity).where(*owned, *unused))


async def delete_memory_mentions(
    session: AsyncSession, memory_ids: Select[Any] | Sequence[int]
) -> set[tuple[str, int]]:
    """Delete the mentions of *memory_ids*. Return the pairs for ``reconcile_entities``."""
    _, touched = await delete_mentions(session, MemoryEntityMention.memoryId.in_(memory_ids))
    return touched


__all__ = [
    "upsert_entities",
    "link_mentions",
    "upsert_relation",
    "supersede_relation",
    "delete_mentions",
    "delete_relations",
    "release_relations",
    "reconcile_entities",
    "delete_memory_mentions",
]
