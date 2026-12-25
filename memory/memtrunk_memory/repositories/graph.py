"""Repository for the memory knowledge graph: MemoryEntity,
MemoryEntityMention, MemoryRelation.

Writes come from enrichment (entities + mentions) and the LLM-digest consolidation pass
(relations), userId-scoped (no cross-user oracle). Each path that deletes memory rows removes
their mentions, and then calls ``close_delete``. It takes the deleted rows out of the sources of
the relations. A relation with no remaining source goes. It then reconciles the entities.
The reads for the /api/memory graph views live in the sibling stats.py (a separate repository).

Lock order on PostgreSQL. One advisory lock covers the graph of one user. ``upsert_entities``
takes it shared. ``release_relations``, ``delete_relations`` and ``reconcile_entities`` take it
exclusive. A transaction holds it until it ends. The wait for it has a time limit of its own,
see ``lock_wait``. Three rules prevent a deadlock, and the caller must obey them:

* After ``upsert_entities``, a writer writes only graph rows (entity, mention, relation).
* A delete transaction deletes and updates all its other rows first. It calls ``close_delete``
  as its last step.
* A transaction that locks the graphs of several users takes them in the order of their ids.
  ``close_delete`` and ``reconcile_entities`` do that.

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
from collections.abc import Collection, Mapping, Sequence
from itertools import batched
from typing import Any, Final, cast

from sqlalchemy import (
    ColumnElement,
    CursorResult,
    Select,
    delete,
    exists,
    func,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import SessionTransaction

from ..shared.models import MemoryEntity, MemoryEntityMention, MemoryRelation, SessionMemory
from ..shared.entities import normalize_entity
from ..shared.text_scrub import is_only_redaction
from .id_sets import id_select, list_pages, naming, plan_with_values
from .lock_wait import wait_for_lock

_ID_CHUNK = 500  # asyncpg limits the bind parameters of one statement
# A capture key is "userId:sessionId", so its text can equal the text of a graph key. The graph
# lock has a hash seed of its own, so it never shares a lock with a capture session or an erase.
_LOCK_SEED: Final = 1
_HELD: Final = "memory-graph-lock"  # the notes of this module in ``Session.info``
# The column default. A relation keeps the highest weight of its sources, so the weight of the
# sources that remain after an erase is not known.
_DEFAULT_WEIGHT: Final = 0.5


def _open_transaction(session: AsyncSession) -> SessionTransaction | None:
    """The innermost transaction of *session*: a savepoint, or else the transaction itself."""
    sync = session.sync_session
    return sync.get_nested_transaction() or sync.get_transaction()


def _holds(session: AsyncSession, note: tuple[str, str, bool]) -> bool:
    """True when the transaction that took the lock of *note* is still open. PostgreSQL releases
    the lock of a savepoint that rolls back, and such a savepoint is not open any more. After a
    savepoint is released, the next call takes the lock again, which changes nothing."""
    noted, transaction = session.info.get(note), _open_transaction(session)
    while transaction is not None and transaction is not noted:
        transaction = transaction.parent
    return transaction is not None


async def lock_entity_graph(
    session: AsyncSession, user_id: str, *, exclusive: bool = False
) -> None:
    """Lock the graph of *user_id* until the transaction ends. SQLite has one writer and takes no
    lock. A transaction that holds the lock sends no statement for it again.
    """
    if session.bind.dialect.name != "postgresql":
        return
    note = (_HELD, user_id, exclusive)
    if _holds(session, note):
        return
    function = "pg_advisory_xact_lock" if exclusive else "pg_advisory_xact_lock_shared"
    statement = text(f"SELECT {function}(hashtextextended(:key, {_LOCK_SEED}))")
    await wait_for_lock(session, statement, {"key": f"memory-entity-graph:{user_id}"})
    session.info[note] = _open_transaction(session)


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
    in the module docstring. New entities go in the order of their keys, so that two writers
    of the same new names do not meet in opposite orders.
    """
    wanted: dict[str, str] = {}
    for name in names:
        key = normalize_entity(name)[:200]
        # A name that is only a redaction would join unrelated rows in one node.
        if key and not is_only_redaction(key):
            wanted.setdefault(key, name.strip())
    if not wanted:
        return {}

    await lock_entity_graph(session, user_id)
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
    for key, surface in sorted(wanted.items()):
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
    session: AsyncSession, user_id: str, *predicates: ColumnElement[bool]
) -> tuple[int, set[tuple[str, int]]]:
    """Delete the matching relations of *user_id*. Return the count and the (userId, entityId)
    endpoints.

    A writer can update a relation, so the exclusive graph lock comes first.
    """
    await lock_entity_graph(session, user_id, exclusive=True)
    stmt = delete(MemoryRelation).where(MemoryRelation.userId == user_id, *predicates)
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
    await plan_with_values(session)
    return await _release(session, user_id, gone_ids)


async def _release(
    session: AsyncSession, user_id: str, gone_ids: Collection[int]
) -> tuple[int, set[tuple[str, int]]]:
    """``release_relations`` for a caller that sent ``plan_with_values``."""
    # A writer can add a source to a relation, so the lock comes before the first read.
    await lock_entity_graph(session, user_id, exclusive=True)
    gone = set(gone_ids)
    owned = MemoryRelation.userId == user_id
    touched = naming(session, MemoryRelation.id, MemoryRelation.sourceMemoryIds, gone)
    named = (await session.scalars(touched.where(owned))).all()
    unsupported: list[int] = []
    pages = list_pages(
        session, MemoryRelation.id, MemoryRelation.sourceMemoryIds, named, MemoryRelation.tvalid
    )
    async for page in pages:
        remaining = {relation_id: source_ids(value) - gone for relation_id, value, _ in page}
        alive = await living_rows(session, user_id, set().union(*remaining.values()))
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
        session, user_id, MemoryRelation.id.in_(id_select(session, unsupported))
    )


async def living_rows(session: AsyncSession, user_id: str, ids: Collection[int]) -> dict[int, Any]:
    """``(id, ts, enrichedAt)`` of the memory rows of *ids* that exist for *user_id*, by id."""
    statement = select(SessionMemory.id, SessionMemory.ts, SessionMemory.enrichedAt).where(
        SessionMemory.userId == user_id, SessionMemory.id.in_(id_select(session, ids))
    )
    return {row.id: row for row in await session.execute(statement)}


def source_ids(value: Any) -> set[int]:
    """The entries of a stored source list that can name a row."""
    values = value if isinstance(value, list) else []
    return {i for i in values if type(i) is int and 0 < i < 2**31}


async def reconcile_entities(session: AsyncSession, touched: Collection[tuple[str, int]]) -> int:
    """Set the values of the *touched* (userId, entityId) pairs again and delete unused entities.

    The values are the count of mentions, and the earliest and the latest ``ts`` of the memories
    that mention the entity. An entity that only relations name keeps its times. The name and the
    type stay, because no row stores which memory gave them.

    An entity is unused when no mention and no relation names it. A missing id is ignored.
    Return the count of deleted entities. The caller commits.

    The exclusive graph lock is a statement of its own on purpose. On PostgreSQL READ
    COMMITTED it waits for each writer and each other cleanup. The later statements take a
    new snapshot, which sees what those transactions committed.
    """
    by_user: defaultdict[str, set[int]] = defaultdict(set)
    for user_id, entity_id in touched:
        by_user[user_id].add(entity_id)
    for user_id in sorted(by_user):
        await lock_entity_graph(session, user_id, exclusive=True)
    deleted = 0
    mentions = (
        select(func.count())
        .where(MemoryEntityMention.entityId == MemoryEntity.id)
        .scalar_subquery()
    )
    for user_id, entity_ids in sorted(by_user.items()):
        seen = (
            select(SessionMemory.ts)
            .join(MemoryEntityMention, MemoryEntityMention.memoryId == SessionMemory.id)
            .where(MemoryEntityMention.entityId == MemoryEntity.id, SessionMemory.userId == user_id)
        )
        first = seen.with_only_columns(func.min(SessionMemory.ts)).scalar_subquery()
        last = seen.with_only_columns(func.max(SessionMemory.ts)).scalar_subquery()
        # userId leads both relation indexes.
        owned_relation = exists().where(MemoryRelation.userId == user_id)
        as_source = owned_relation.where(MemoryRelation.sourceEntityId == MemoryEntity.id)
        as_target = owned_relation.where(MemoryRelation.targetEntityId == MemoryEntity.id)
        for chunk in batched(sorted(entity_ids), _ID_CHUNK):
            owned = (MemoryEntity.userId == user_id, MemoryEntity.id.in_(chunk))
            await session.execute(
                update(MemoryEntity)
                .where(*owned)
                .values(
                    mentionCount=mentions,
                    firstSeenTs=func.coalesce(first, MemoryEntity.firstSeenTs),
                    lastSeenTs=func.coalesce(last, MemoryEntity.lastSeenTs),
                )
            )
            unused = (MemoryEntity.mentionCount == 0, ~as_source, ~as_target)
            result = await session.execute(delete(MemoryEntity).where(*owned, *unused))
            deleted += cast(CursorResult[Any], result).rowcount or 0
    return deleted


async def close_delete(
    session: AsyncSession,
    gone: Mapping[str, Collection[int]],
    touched: Collection[tuple[str, int]],
) -> int:
    """The last step of each delete of memory rows. Return the count of deleted relations.

    *gone* holds the ids of the deleted rows of each user. *touched* holds the (userId, entityId)
    pairs of the deleted mentions. The caller commits.

    Most deletes touch no relation and no entity, so the look for a relation takes no lock. That
    is safe. A relation names a row only when its writer saw the row. The digest writer is the
    only core writer of relations (``ingestion/consolidation.py`` ``_ingest_graph``), and it
    writes them in the transaction that inserts the digest row. So a delete that saw the row
    also sees the relation. A later writer, such as an extension, must hold the shared erase lock
    and check its sources, and each delete of a digest row holds that lock exclusive.
    """
    pending = set(touched)
    users = {user_id for user_id, _ in pending}
    if any(gone.values()):
        # One time for the look and for each release. See ``id_sets.naming``.
        await plan_with_values(session)
    for user_id, ids in gone.items():
        if user_id not in users and ids:
            found = naming(session, MemoryRelation.id, MemoryRelation.sourceMemoryIds, ids)
            found = found.where(MemoryRelation.userId == user_id).limit(1)
            if await session.scalar(found) is not None:
                users.add(user_id)
    for user_id in sorted(users):
        await lock_entity_graph(session, user_id, exclusive=True)
    removed = 0
    for user_id in sorted(users):
        if deleted := gone.get(user_id):
            count, endpoints = await _release(session, user_id, deleted)
            removed += count
            pending |= endpoints
    # After the relations, so that a deleted relation does not keep its endpoints.
    await reconcile_entities(session, pending)
    return removed


async def delete_memory_mentions(
    session: AsyncSession, memory_ids: Select[Any] | Sequence[int]
) -> set[tuple[str, int]]:
    """Delete the mentions of *memory_ids*. Return the pairs for ``close_delete``."""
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
    "close_delete",
    "lock_entity_graph",
    "delete_memory_mentions",
    "living_rows",
    "source_ids",
]
