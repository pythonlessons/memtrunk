"""Write/erase API for the recall-query store: the query text one injection event used.

The text is scrubbed user content kept apart from the content-free ``memory_injection_event``, so
this module is write-and-erase only: ``record`` plus the deletes below, no generic select. A row
carries the REQUEST's ``project`` (the one the user typed the query in and the capture gate
judged, not the event's effective project, which is None under cross-project recall) and the
attribution ``sessionId``, so a project delete or a session removal in that project reaches the
row by those keys; ``delete_for_sessions`` also follows ``eventId``, so a row whose keys were
written wrong still leaves with its event. Every delete is scoped by
owner, and the bounded sweeper delete uses a pk subselect with LIMIT, never an unbounded DELETE.
Callers own the transaction boundary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from sqlalchemy import (
    ColumnElement,
    CursorResult,
    Select,
    and_,
    delete,
    func,
    or_,
    select,
    true,
)
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryInjectionEvent as Event, MemoryInjectionQuery as Row
from ..shared.platform import clock


async def record(
    session: AsyncSession,
    *,
    event_id: int,
    user_id: str,
    session_id: str | None,
    project: str | None,
    correlation_id: str | None,
    rec: Mapping[str, Any],
) -> None:
    """Append one row for *event_id* (caller commits).

    *session_id* is the attribution session id and *project* the request's project. *rec* carries
    the record columns (text, chars, rawChars, capChars, truncated, sha256, version, path,
    questionType, multiHop, timeWindow).
    """
    session.add(
        Row(
            eventId=event_id,
            userId=user_id,
            sessionId=session_id,
            project=project,
            correlationId=correlation_id,
            createdAt=clock.now_iso(),
            **rec,
        )
    )


async def _delete_where(session: AsyncSession, *clauses: ColumnElement[bool]) -> int:
    result = await session.execute(delete(Row).where(*clauses))
    return cast(CursorResult[Any], result).rowcount or 0


async def delete_by_project(session: AsyncSession, *, user_id: str, project: str) -> int:
    """Delete this user's query rows for one project; never another user's or project's."""
    return await _delete_where(session, Row.userId == user_id, Row.project == project)


async def delete_null_project(session: AsyncSession, *, user_id: str) -> int:
    """Delete this user's query rows that have no project (the "(none)" bucket)."""
    return await _delete_where(session, Row.userId == user_id, Row.project.is_(None))


async def delete_for_sessions(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None,
    session_ids: Sequence[str],
    event_ids: Select[tuple[int]],
) -> int:
    """Delete this user's query rows of *session_ids* under one project (None = the null bucket),
    plus any row of an event in *event_ids*; call it before the events themselves are deleted."""
    return await _delete_where(
        session,
        Row.userId == user_id,
        or_(
            Row.eventId.in_(event_ids), and_(Row.project == project, Row.sessionId.in_(session_ids))
        ),
    )


async def delete_for_user(session: AsyncSession, *, user_id: str) -> int:
    """Delete every query row this user owns."""
    return await _delete_where(session, Row.userId == user_id)


async def delete_older_than(
    session: AsyncSession,
    *,
    before_iso: str,
    limit: int,
    keep: ColumnElement[bool] | None = None,
) -> int:
    """Expire at most *limit* rows created before *before_iso*, oldest first.

    *keep* is a predicate over MemoryInjectionEvent. A row stays when its event exists, has the
    same owner, and *keep* is true or NULL for it.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    doomed = select(Row.id).where(Row.createdAt < before_iso).order_by(Row.id).limit(limit)
    if keep is not None:
        held = select(Event.id).where(
            Event.id == Row.eventId,
            Event.userId == Row.userId,
            # NULL keeps the event in the event sweep, so it keeps the query too. *keep* is a
            # function argument, so no later operator can bind to a part of it. self_group also
            # raises for a bool or a str, which coalesce alone would accept.
            func.coalesce(keep.self_group(), true()),
        )
        doomed = doomed.where(~held.exists())
    return await _delete_where(session, Row.id.in_(doomed))
