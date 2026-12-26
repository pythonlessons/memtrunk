"""The stored place of a turn with no project.

``placedProject`` holds the project that such a turn belonged to when its earlier turn was
deleted (``erased_turns``). It is not the project of the row. Recall, the console, exports, counts
of the stored rows and the project pool read ``project`` only, so a stored place shows a text to
nobody. The digest, the Deep memory switches, the retention and the erase read the place.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from itertools import batched
from typing import Any, Final

from sqlalchemy import ColumnElement, and_, exists, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryArchive

_TABLES: Final = (SessionMemory, SessionMemoryArchive, MemoryCaptureTurn)
_IDS_PER_STATEMENT: Final = 10_000


def scope_of(model: Any) -> ColumnElement[str | None]:
    """The project of a row, or else its stored place."""
    return func.coalesce(model.project, model.placedProject)


def in_scope(model: Any, project: str | None) -> ColumnElement[bool]:
    """``scope_of(model) == project`` in a form that the index on the project serves."""
    if project is None:
        return and_(model.project.is_(None), model.placedProject.is_(None))
    return or_(
        model.project == project, and_(model.project.is_(None), model.placedProject == project)
    )


def taken_with(model: Any, project: str, waits: ColumnElement[bool]) -> ColumnElement[bool]:
    """The rows that a delete of *project* takes: its own rows, and each row with that stored
    place that still *waits*."""
    stored = and_(model.project.is_(None), model.placedProject == project, waits)
    return or_(model.project == project, stored)


def has_read_row() -> ColumnElement[bool]:
    """Whether a memory row of the captured turn was read by a digest."""
    return exists().where(
        SessionMemory.sessionContentId == MemoryCaptureTurn.id, SessionMemory.tier != "working"
    )


async def forget_places(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None,
    session_ids: Collection[str] | None = None,
) -> None:
    """Clear the stored place *project* on each row that stays after a delete of the project, so
    that it places no later turn there. Call it when the delete took, or wrote the project on,
    each waiting row, and before the graph lock (``graph.py``). A captured turn that waits keeps
    its place, so that the delete of the inbox finds it. The caller commits."""
    if project is None:
        return
    for model in _TABLES:
        statement = update(model).where(model.userId == user_id, model.placedProject == project)
        if model is MemoryCaptureTurn:
            statement = statement.where(has_read_row())
        if session_ids is not None:
            statement = statement.where(model.sessionId.in_(session_ids))
        await session.execute(statement.values(placedProject=None))


async def carry_places(session: AsyncSession, ids: Sequence[int]) -> None:
    """Give each new memory row of *ids* the stored place of its captured turn. It reads the turn
    after the insert. On PostgreSQL it first takes a share lock on the turn, until the commit. So a
    sweep that stores the place waits for this row, or this read waits for the sweep."""
    postgres = session.get_bind().dialect.name == "postgresql"
    of_turn = select(MemoryCaptureTurn.placedProject).where(
        MemoryCaptureTurn.id == SessionMemory.sessionContentId
    )
    for chunk in batched(ids, _IDS_PER_STATEMENT):
        if postgres:
            contents = select(SessionMemory.sessionContentId).where(SessionMemory.id.in_(chunk))
            turns = select(MemoryCaptureTurn.id).where(MemoryCaptureTurn.id.in_(contents))
            await session.execute(turns.order_by(MemoryCaptureTurn.id).with_for_update(read=True))
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id.in_(chunk), of_turn.scalar_subquery().is_not(None))
            .values(placedProject=of_turn.scalar_subquery())
            .execution_options(synchronize_session=False)
        )
