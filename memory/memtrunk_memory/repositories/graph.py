"""Repository for the memory knowledge graph: MemoryEntity,
MemoryEntityMention, MemoryRelation.

Writes come from enrichment (entities + mentions) and the LLM-digest consolidation
pass (relations), userId-scoped (no cross-user oracle). This repository is
write-only; reads for the /api/memory graph views live in the sibling
stats.py (a separate repository).

The graph is NOT a retrieval stream: the ``graph_search`` RRF leg was cut after a
paired LoCoMo full-1,540 reverse ablation measured it non-positive on every
metric (recall_all@5 −0.0084, McNemar p=0.019) with the multi-hop category it
existed for dead even.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryEntity, MemoryEntityMention, MemoryRelation
from ..shared.entities import normalize_entity


async def upsert_entities(
    session: AsyncSession,
    *,
    user_id: str,
    names: Sequence[str],
    ts_iso: str,
    entity_type: str = "concept",
) -> dict[str, int]:
    """Insert-or-touch entities for *names*; return {normalizedName: entityId}.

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
    """
    wanted: dict[str, str] = {}
    for name in names:
        key = normalize_entity(name)[:200]
        if key:
            wanted.setdefault(key, name.strip())
    if not wanted:
        return {}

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


__all__ = [
    "upsert_entities",
    "link_mentions",
    "upsert_relation",
    "supersede_relation",
]
