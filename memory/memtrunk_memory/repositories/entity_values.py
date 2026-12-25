"""The mention count and the first and last seen times of the entities that a delete touched.

The count covers each mention. The times are the earliest and the latest ``ts`` of the memory rows
of the user that a mention names. A mention whose memory row is gone counts, and it gives no time.
``entities prune`` removes such a mention. An entity with no mention of an existing row keeps its
times.

The work follows the mentions of the touched entities, and each statement has to end within the
statement timeout. So one read covers entities with at most ``_GROUP_MENTIONS`` stored mentions in
all, and that read starts at the mentions, also in a store with no statistics. An entity with more
mentions has reads of its own. They walk the rows of the user in each order of ``ts`` and stop at
the first mentioned one. So a walk reads all these rows only when no mention of the entity names
one of them.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from itertools import batched
from typing import Any, Final

from sqlalchemy import Table, and_, bindparam, exists, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryEntity, MemoryEntityMention, SessionMemory

_GROUP_MENTIONS: Final = 50_000
_ID_CHUNK: Final = 500  # asyncpg limits the bind parameters of one statement

_Values = tuple[int, str | None, str | None]


def _groups(rows: Sequence[Any]) -> Iterator[list[int]]:
    """The ids of *rows* in groups of at most ``_GROUP_MENTIONS`` stored mentions."""
    group: list[int] = []
    mentions = 0
    for row in rows:
        if group and (mentions + row.mentionCount > _GROUP_MENTIONS or len(group) == _ID_CHUNK):
            yield group
            group, mentions = [], 0
        group.append(row.id)
        mentions += row.mentionCount
    if group:
        yield group


async def _grouped(session: AsyncSession, user_id: str, ids: list[int]) -> dict[int, _Values]:
    """One read for several entities. The left join makes the database start at the mentions."""
    mention = MemoryEntityMention
    named = and_(SessionMemory.id == mention.memoryId, SessionMemory.userId == user_id)
    first, last = func.min(SessionMemory.ts), func.max(SessionMemory.ts)
    statement = (
        select(mention.entityId, func.count(), first, last)
        .select_from(mention)
        .outerjoin(SessionMemory, named)
        .where(mention.entityId.in_(ids))
        .group_by(mention.entityId)
    )
    return {entity_id: tuple(found) for entity_id, *found in await session.execute(statement)}


async def _walked(session: AsyncSession, user_id: str, entity_id: int) -> _Values:
    """The values of one entity with many mentions. The count reads the index only. Each time
    reads the rows of the user in the order of ``ts`` and stops at the first mentioned one. An
    entity with no mention left needs no time."""
    mentioned = MemoryEntityMention.entityId == entity_id
    count = await session.scalar(
        select(func.count()).select_from(MemoryEntityMention).where(mentioned)
    )
    if not count:
        return 0, None, None
    named = exists().where(mentioned, MemoryEntityMention.memoryId == SessionMemory.id)
    one = select(SessionMemory.ts).where(SessionMemory.userId == user_id, named).limit(1)
    first = await session.scalar(one.order_by(SessionMemory.ts))
    last = await session.scalar(one.order_by(SessionMemory.ts.desc()))
    return count, first, last


async def set_entity_values(
    session: AsyncSession, user_id: str, entity_ids: Collection[int]
) -> None:
    """Set the values of the entities of *entity_ids* that *user_id* owns, and write the changed
    ones only. The caller holds the exclusive graph lock of the user."""
    entity = MemoryEntity
    columns = (entity.id, entity.mentionCount, entity.firstSeenTs, entity.lastSeenTs)
    rows: list[Any] = []
    for chunk in batched(sorted(entity_ids), _ID_CHUNK):
        statement = select(*columns).where(entity.userId == user_id, entity.id.in_(chunk))
        rows += (await session.execute(statement)).all()
    values: dict[int, _Values] = {}
    for group in _groups([row for row in rows if row.mentionCount <= _GROUP_MENTIONS]):
        values |= await _grouped(session, user_id, group)
    for row in rows:
        if row.mentionCount > _GROUP_MENTIONS:
            values[row.id] = await _walked(session, user_id, row.id)
    changed: list[dict[str, Any]] = []
    for row in rows:
        count, first, last = values.get(row.id, (0, None, None))
        new = (count, first or row.firstSeenTs, last or row.lastSeenTs)
        if new != (row.mentionCount, row.firstSeenTs, row.lastSeenTs):
            changed.append(
                {
                    "entity_id": row.id,
                    "mentionCount": new[0],
                    "firstSeenTs": new[1],
                    "lastSeenTs": new[2],
                }
            )
    if changed:
        # A plain table update, so that a row that a purge removed meanwhile is no error.
        table: Table = entity.__table__  # type: ignore[assignment]
        await session.execute(update(table).where(table.c.id == bindparam("entity_id")), changed)
