"""The archive of expired memories: the consent rule, its age retention and its read side.

Core writes the table only inside the retention batch (``session_memory._delete_doomed_batch``).
Nothing here feeds recall, injection or consolidation.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, cast

from sqlalchemy import CursorResult, delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryPrincipal, SessionMemoryArchive
from ..shared.runtime_config import get_settings
from .principal_tombstone import LIVE


async def consenting_owners(session: AsyncSession, user_ids: Collection[str]) -> set[str]:
    """The owners among *user_ids* whose text the archive may keep or hand out.

    The rule is the one that admitted the text in the first place (``direct_ingest``). A mirrored
    principal consents only with ``sessionContentOptIn``. An owner with no mirror row consents
    only when the service runs without auth, because no mirror row can exist there.
    """
    rows = await session.execute(
        select(MemoryPrincipal.userId, MemoryPrincipal.sessionContentOptIn).where(
            MemoryPrincipal.userId.in_(user_ids), LIVE
        )
    )
    mirrored = {user_id: opted_in for user_id, opted_in in rows.all()}
    open_instance = not get_settings().auth_enabled
    return {user_id for user_id in user_ids if mirrored.get(user_id, open_instance) is True}


async def delete_older_than(session: AsyncSession, *, cutoff_iso: str, limit: int) -> int:
    """Delete up to *limit* archive rows archived before *cutoff_iso*; return the rowcount.

    The age counts from ``archivedAt``, not from the age of the memory. Before the delete, it
    stores the place of each waiting turn that a doomed row places (``erased_turns.keep_places``).
    When a user needs such a place while an erase of that user runs, the rows of that user stay.
    A failed statement raises, and the caller then commits nothing. Caller commits.
    """
    # Circular import: erased_turns imports erase_guard, which imports session_memory, and that
    # module imports this one.
    from .erased_turns import keep_places  # noqa: PLC0415

    clause = SessionMemoryArchive.archivedAt < cutoff_iso
    ids, clause = await keep_places(session, clause, limit, model=SessionMemoryArchive)
    statement = delete(SessionMemoryArchive).where(SessionMemoryArchive.id.in_(ids), clause)
    result = await session.execute(statement)
    return cast(CursorResult[Any], result).rowcount or 0


async def page(
    session: AsyncSession,
    *,
    after_id: int,
    limit: int,
    user_id: str | None,
    project: str | None,
    archived_since: str | None,
    archived_until: str | None,
) -> list[SessionMemoryArchive]:
    """Up to *limit* archive rows with ``id > after_id``, oldest id first (keyset paging)."""
    stmt = select(SessionMemoryArchive).where(SessionMemoryArchive.id > after_id)
    for column, value in (
        (SessionMemoryArchive.userId, user_id),
        (SessionMemoryArchive.project, project),
    ):
        if value is not None:
            stmt = stmt.where(column == value)
    if archived_since is not None:
        stmt = stmt.where(SessionMemoryArchive.archivedAt >= archived_since)
    if archived_until is not None:
        stmt = stmt.where(SessionMemoryArchive.archivedAt < archived_until)
    return list(await session.scalars(stmt.order_by(SessionMemoryArchive.id).limit(limit)))
