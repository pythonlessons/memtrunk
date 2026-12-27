"""Which memory rows a session erase removes, and whether it may remove them.

The erase holds row ids only. It reads the source lists in pages and keeps none of them. Every
check runs before the first write, so a refusal deletes nothing.
"""

from __future__ import annotations

from typing import Any, Final

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryRelation, SessionMemory
from .id_sets import id_select, list_pages, naming

# A fifth of the largest measured size. At 500,000 rows, one PostgreSQL statement took 3.3 s of
# the 5 s time limit, and 4.7 s in a run with no limit.
MAX_ERASE_ROWS: Final = 100_000


class SessionErasureConflict(Exception):
    def __init__(self, *, count: int = 1) -> None:
        self.count = count
        super().__init__(
            "Session lineage is mixed, outside this project, or exceeds the safety bound"
        )


def _sources(value: Any) -> set[int]:
    if value is None:
        return set()
    if not isinstance(value, list) or any(type(i) is not int or not 0 < i < 2**31 for i in value):
        raise SessionErasureConflict()
    return set(value)


async def closure(
    session: AsyncSession, *, user_id: str, project: str | None, session_ids: list[str]
) -> set[int]:
    """The ids of the rows of *session_ids* and of the rows that derive from them.

    Raise ``SessionErasureConflict`` for a set that the erase must not delete.
    """
    statement = select(SessionMemory.id).where(
        SessionMemory.userId == user_id,
        SessionMemory.project == project,
        or_(SessionMemory.sessionId.in_(session_ids), SessionMemory.sourceSession.in_(session_ids)),
    )
    own = set(await session.scalars(statement.limit(MAX_ERASE_ROWS + 1)))
    doomed, level = set(own), list(own)
    while level:
        # One read of the user's rows for each level of derivation.
        children = (
            naming(session, SessionMemory.id, SessionMemory.sourceIds, level)
            .add_columns(SessionMemory.project.is_distinct_from(project))
            .where(SessionMemory.userId == user_id)
            .limit(MAX_ERASE_ROWS + 1)
        )
        rows = (await session.execute(children)).all()
        # A descendant outside the exact project cannot be erased by this operation.
        if any(outside for _, outside in rows):
            raise SessionErasureConflict()
        level = [row_id for row_id, _ in rows if row_id not in doomed]
        doomed.update(level)
        if len(doomed) > MAX_ERASE_ROWS:
            raise SessionErasureConflict()
    await _check_parents(session, own, doomed)
    await _check_relations(session, user_id, doomed)
    return doomed


async def _check_parents(session: AsyncSession, own: set[int], doomed: set[int]) -> None:
    """Retention deletes old turns, so a row of the erased sessions can name a parent that is gone.
    Such a row conflicts only when a parent outside *doomed* exists. A row that only the lineage
    reaches must keep all its parents in *doomed*. A SQLite file with no table rebuild yet (shared/platform/sqlite_ids.py) can
    reuse a deleted id, so a missing parent can show that another id there is stale too.
    """
    conflicts = 0
    async for page in list_pages(session, SessionMemory.id, SessionMemory.sourceIds, doomed):
        outside = {row_id: _sources(value) - doomed for row_id, value in page}
        named = set().union(*(parents for row_id, parents in outside.items() if row_id in own))
        query = select(SessionMemory.id).where(SessionMemory.id.in_(id_select(session, named)))
        existing = set(await session.scalars(query))
        conflicts += sum(
            bool(parents & existing if row_id in own else parents)
            for row_id, parents in outside.items()
        )
    if conflicts:
        raise SessionErasureConflict(count=conflicts)


async def _check_relations(session: AsyncSession, user_id: str, doomed: set[int]) -> None:
    """A relation never refuses for its sources: the erase takes the erased ones out. A list of a
    touched relation that is not a list of ids does refuse."""
    touched = naming(session, MemoryRelation.id, MemoryRelation.sourceMemoryIds, doomed)
    named = (await session.scalars(touched.where(MemoryRelation.userId == user_id))).all()
    pages = list_pages(session, MemoryRelation.id, MemoryRelation.sourceMemoryIds, named)
    async for page in pages:
        for _, value in page:
            _sources(value)
