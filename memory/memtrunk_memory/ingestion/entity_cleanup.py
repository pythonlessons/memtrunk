"""``entities prune``: the one-time cleanup of graph rows that no stored memory supports.

It removes these rows of each user:

* a relation that names memory rows, of which none exists any more for the user;
* a mention whose memory row does not exist for the user;
* an entity that then has no mention and no relation.

A relation with one existing source stays as it is, with its source list. The command changes a
row that a stored memory supports in one case only. An entity that loses a dead mention gets its
count and its times again, as after a delete.

It can run next to a live service. Each batch of one user is one transaction. It holds the shared
erase lock of the user, because a user purge deletes graph rows without the graph lock. It takes
the exclusive graph lock before its first read, so no writer can support a row that it deletes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Final

from sqlalchemy import ColumnElement, and_, exists, func, select, union
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import graph
from ..repositories.erase_guard import try_writer_lock
from ..repositories.id_sets import id_select, list_pages, plan_with_values
from ..shared.models import MemoryEntity, MemoryEntityMention, MemoryRelation, SessionMemory
from .statement_timeout import apply_worker_statement_timeout, reading_session

_BATCH: Final = 500  # the graph rows of one transaction
_TIMEOUT_MS: Final = 60_000

Sessions = async_sessionmaker[AsyncSession]
Step = Callable[[AsyncSession, str, Sequence[int]], Awaitable[tuple[int, int, int]]]


@dataclass(slots=True)
class Unused:
    """The unused rows of one user. *skipped* means that an erase of the user ran."""

    user_id: str
    relations: int = 0
    mentions: int = 0
    entities: int = 0
    skipped: bool = False


def _dead_mention(user_id: str) -> ColumnElement[bool]:
    memory = exists().where(
        SessionMemory.id == MemoryEntityMention.memoryId, SessionMemory.userId == user_id
    )
    return and_(MemoryEntityMention.userId == user_id, ~memory)


def _named_by_no_relation(
    user_id: str, *ignored: ColumnElement[bool]
) -> tuple[ColumnElement[bool], ...]:
    owned = exists().where(MemoryRelation.userId == user_id, *ignored)
    return (
        ~owned.where(MemoryRelation.sourceEntityId == MemoryEntity.id),
        ~owned.where(MemoryRelation.targetEntityId == MemoryEntity.id),
    )


async def _unsupported(session: AsyncSession, user_id: str, ids: Collection[int]) -> list[int]:
    """The relations of *ids* whose sources are all gone. A list with no id stays, because no
    delete caused it."""
    found: list[int] = []
    pages = list_pages(session, MemoryRelation.id, MemoryRelation.sourceMemoryIds, ids)
    async for page in pages:
        named = {relation_id: graph.source_ids(value) for relation_id, value in page}
        alive = await graph.living_rows(session, user_id, set().union(*named.values()))
        found += [i for i, sources in named.items() if sources and not sources & alive.keys()]
    return found


async def _ids(sm: Sessions, model: Any, user_id: str) -> AsyncIterator[list[int]]:
    """The ids of the *model* rows of *user_id*, one batch at a time."""
    after = 0
    while True:
        async with reading_session(sm, _TIMEOUT_MS) as session:
            statement = select(model.id).where(model.userId == user_id, model.id > after)
            ids = list(await session.scalars(statement.order_by(model.id).limit(_BATCH)))
        if not ids:
            return
        yield ids
        after = ids[-1]


async def _delete_relations(
    session: AsyncSession, user_id: str, ids: Sequence[int]
) -> tuple[int, int, int]:
    if not (unsupported := await _unsupported(session, user_id, ids)):
        return 0, 0, 0
    removed, _ = await graph.delete_relations(
        session, user_id, MemoryRelation.id.in_(id_select(session, unsupported))
    )
    return removed, 0, 0


async def _delete_mentions(
    session: AsyncSession, user_id: str, ids: Sequence[int]
) -> tuple[int, int, int]:
    removed, touched = await graph.delete_mentions(
        session, MemoryEntityMention.id.in_(ids), _dead_mention(user_id)
    )
    return 0, removed, await graph.reconcile_entities(session, touched)


async def _delete_entities(
    session: AsyncSession, user_id: str, ids: Sequence[int]
) -> tuple[int, int, int]:
    idle = select(MemoryEntity.id).where(
        MemoryEntity.userId == user_id,
        MemoryEntity.id.in_(ids),
        ~exists().where(MemoryEntityMention.entityId == MemoryEntity.id),
        *_named_by_no_relation(user_id),
    )
    touched = {(user_id, entity_id) for entity_id in await session.scalars(idle)}
    return 0, 0, await graph.reconcile_entities(session, touched)


# The relations go first, so that their endpoints can go. The dead mentions go before the
# entities, for the same reason.
_STEPS: Final[tuple[tuple[Any, Step], ...]] = (
    (MemoryRelation, _delete_relations),
    (MemoryEntityMention, _delete_mentions),
    (MemoryEntity, _delete_entities),
)


async def _delete(sm: Sessions, user_id: str) -> Unused:
    result = Unused(user_id)
    for model, step in _STEPS:
        async for ids in _ids(sm, model, user_id):
            async with sm() as session:
                if not await try_writer_lock(session, user_id):
                    result.skipped = True
                    return result
                await apply_worker_statement_timeout(session, _TIMEOUT_MS)
                await plan_with_values(session)
                await graph.lock_entity_graph(session, user_id, exclusive=True)
                relations, mentions, entities = await step(session, user_id, ids)
                await session.commit()
            result.relations += relations
            result.mentions += mentions
            result.entities += entities
    return result


async def _count(sm: Sessions, user_id: str) -> Unused:
    """What ``_delete`` would remove. It writes nothing."""
    unsupported: list[int] = []
    async for ids in _ids(sm, MemoryRelation, user_id):
        async with reading_session(sm, _TIMEOUT_MS) as session:
            await plan_with_values(session)
            unsupported += await _unsupported(session, user_id, ids)
    async with reading_session(sm, _TIMEOUT_MS) as session:
        await plan_with_values(session)
        mentions = await session.scalar(
            select(func.count()).select_from(MemoryEntityMention).where(_dead_mention(user_id))
        )
        live = exists().where(
            MemoryEntityMention.entityId == MemoryEntity.id,
            SessionMemory.id == MemoryEntityMention.memoryId,
            SessionMemory.userId == MemoryEntityMention.userId,
        )
        kept = MemoryRelation.id.not_in(id_select(session, unsupported))
        entities = await session.scalar(
            select(func.count())
            .select_from(MemoryEntity)
            .where(MemoryEntity.userId == user_id, ~live, *_named_by_no_relation(user_id, kept))
        )
    return Unused(user_id, len(unsupported), mentions or 0, entities or 0)


async def _graph_users(sm: Sessions) -> list[str]:
    owners = union(
        select(MemoryEntity.userId),
        select(MemoryEntityMention.userId),
        select(MemoryRelation.userId),
    )
    async with reading_session(sm, _TIMEOUT_MS) as session:
        return sorted(await session.scalars(select(owners.subquery().c.userId)))


async def prune(sm: Sessions, *, users: Sequence[str] | None, delete: bool) -> list[Unused]:
    """Count the unused graph rows of *users*, or of each user. With *delete*, remove them."""
    chosen = sorted(set(users)) if users else await _graph_users(sm)
    run = _delete if delete else _count
    return [await run(sm, user_id) for user_id in chosen]


def render(results: Sequence[Unused], *, delete: bool) -> str:
    """A table of counts for each user with an unused row, and the totals. It holds no name."""
    lines = [f"{'user':<60} {'relations':>10} {'mentions':>10} {'entities':>10}"]
    lines += [
        f"{r.user_id:<60} {r.relations:>10} {r.mentions:>10} {r.entities:>10}"
        + ("  skipped: an erase of this user runs" if r.skipped else "")
        for r in results
        if r.skipped or r.relations or r.mentions or r.entities
    ]
    totals = " ".join(
        f"{name}={sum(getattr(r, name) for r in results)}"
        for name in ("relations", "mentions", "entities")
    )
    state = "deleted" if delete else "dry run: nothing changed, --delete removes these rows"
    return "\n".join([*lines, "", totals, state])
