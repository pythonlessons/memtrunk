"""The entity mentions of an enriched batch, which feed the memory graph with no LLM.

It runs after the memories and their concepts are committed, so a failure here never fails the
enrichment. One transaction covers a few memories of one user, so the graph lock of that user is
held for a short time only. A transaction that PostgreSQL ends for a lock or a time limit runs
again, three attempts in all. Each attempt checks the source rows again.
"""

from __future__ import annotations

import asyncio
import random
from collections import defaultdict
from collections.abc import Sequence
from itertools import batched
from typing import Any, Final

from sqlalchemy import select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.erase_guard import begin_write, surviving
from ..repositories.graph import link_mentions, lock_entity_graph, upsert_entities
from ..shared.entities import extract_entity_mentions
from ..shared.models import SessionMemory
from ..shared.platform.logs import logger

_GROUP: Final = 10  # the memories of one transaction
# query_canceled (statement timeout), lock_not_available and deadlock_detected of PostgreSQL
_RETRYABLE: Final = frozenset({"57014", "55P03", "40P01"})
_ATTEMPTS: Final = 3
_PAUSE_S = 0.2  # the mean wait before the next attempt

Named = tuple[dict[str, Any], list[str]]


def _retryable(exc: Exception) -> bool:
    return isinstance(exc, DBAPIError) and getattr(exc.orig, "sqlstate", None) in _RETRYABLE


async def link_batch_mentions(
    sm: async_sessionmaker[AsyncSession], rows: Sequence[dict[str, Any]]
) -> None:
    """Store the entities and the mentions of the stored memory *rows*. Each row holds its ``id``.

    It never raises for a failed transaction. It logs it and goes on with the next one.
    """
    by_user: defaultdict[str, list[Named]] = defaultdict(list)
    for row in rows:
        if names := extract_entity_mentions(row["content"]):
            by_user[row["userId"]].append((row, names))
    for user_id, named in by_user.items():
        for group in batched(named, _GROUP):
            try:
                await _link_group(sm, user_id, group)
            except Exception as exc:  # noqa: BLE001
                cause = getattr(exc, "orig", None) or exc
                logger.warn(
                    f"[MemoryEnrichment] entity-mention pass failed for memory ids "
                    f"{[row['id'] for row, _ in group]}: {type(cause).__name__}: {cause}"
                )


async def _link_group(
    sm: async_sessionmaker[AsyncSession], user_id: str, group: Sequence[Named]
) -> None:
    for attempt in range(1, _ATTEMPTS):
        try:
            return await _write(sm, user_id, group)
        except DBAPIError as exc:
            if not _retryable(exc):
                raise
            logger.info(
                f"[MemoryEnrichment] entity-mention pass met a lock or a time limit in attempt "
                f"{attempt} of {_ATTEMPTS}, it runs again"
            )
            await asyncio.sleep(_PAUSE_S * random.uniform(0.5, 1.5))
    await _write(sm, user_id, group)


async def _write(
    sm: async_sessionmaker[AsyncSession], user_id: str, group: Sequence[Named]
) -> None:
    async with sm() as session:
        await begin_write(session)
        alive = await surviving(session, user_id, [row for row, _ in group])
        # A delete that takes no erase lock, such as the retention sweep, then waits for this
        # commit and sees the mentions. A row that such a delete removed first is not returned.
        held = select(SessionMemory.id).where(SessionMemory.id.in_(alive))
        alive = set(await session.scalars(held.with_for_update(read=True, key_share=True)))
        # Before the savepoints, so that the transaction takes the graph lock one time only.
        if alive:
            await lock_entity_graph(session, user_id)
        for row, names in group:
            if row["id"] not in alive:
                continue
            try:
                # A row that cannot be linked must not take its siblings with it.
                async with session.begin_nested():
                    ids = await upsert_entities(
                        session, user_id=user_id, names=names, ts_iso=row["ts"]
                    )
                    await link_mentions(
                        session, user_id=user_id, entity_ids=list(ids.values()), memory_id=row["id"]
                    )
            except Exception as exc:  # noqa: BLE001
                if _retryable(exc):
                    raise
                logger.warn(
                    f"[MemoryEnrichment] entity-mention pass failed for memory id={row['id']}: "
                    f"{type(exc).__name__}"
                )
        await session.commit()
