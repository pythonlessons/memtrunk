"""Session memory, erasure, purge and owner export.

Each erase here clears the saved recall blocks that hold rows of the user. An erase on the
caller's session clears after the caller's outer commit. The blocks of this process clear then.
On PostgreSQL the commit also stores an erase mark, so each other process of the database drops
its blocks before it sends them again.

``session_memory_delete_by_project`` and ``capture_inbox_delete_by_project`` take the erase lock and
the waiting turns with no project that belong to the project. The null project deletes take no
lock. A caller that builds its own project erase from repository functions calls
``repositories.erase_guard.lock_for_erase`` as the first statement of that transaction. Else a
worker that waits for a model call can store derived rows of the erased project. Before its first
delete it also calls ``repositories.erased_turns.claim_loose_turns``. Else a turn with no project
can pass to an older project.

On PostgreSQL a session erase or a project delete sets ``plan_cache_mode = force_custom_plan``. A
project delete sets it only when it deletes a row. The setting stays until the end of the
transaction of the caller. It changes no result.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from sqlalchemy.ext.asyncio import AsyncSession

from ..injection.ledger_erase import clear_on_commit, erasing
from ..shared.platform.engine import get_memory_sessionmaker
from ..owner_export import OwnerExportError, admit_export, build_export
from ..repositories import capture_inbox, purge, session_erasure, session_memory
from ..repositories.erase_guard import lock_for_erase
from ..repositories.erased_turns import claim_loose_turns
from ..repositories.stored_places import forget_places
from ..repositories.agent_report import delete_for_scope as agent_report_delete_for_scope
from ..repositories.capture_inbox import delete_null_project as capture_inbox_delete_null_project
from ..repositories.injection_event import delete_old as delete_old_injection_events
from ..repositories.label_stat import delete_memory_labels_for_project
from ..repositories.purge import PURGE_TABLES as MEMORY_PURGE_TABLES, PurgeReport
from ..repositories.session_erasure import (
    SessionErasureConflict,
    inventory as session_erasure_inventory,
    other_project_sessions as session_erasure_other_project_sessions,
)


async def purge_user(user_id: str, *, dry_run: bool = False) -> PurgeReport:
    """Erase every memory-owned row of *user_id* (GDPR Art. 17), or only count it with *dry_run*.

    Never touches the identity mirror (``memory_principal*``), the gateway policy row or any
    gateway table: the gateway erases its own and resyncs the mirror before calling this.
    Returns a report rather than raising so a failed table is data, not an exception.
    """
    async with erasing(*(() if dry_run else (user_id,))):
        return await purge.purge_user(get_memory_sessionmaker(), user_id, dry_run=dry_run)


async def remove_session_memory(
    session: AsyncSession, *, user_id: str, project: str | None, session_ids: list[str]
) -> dict[str, int]:
    """``repositories.session_erasure.remove``. It also takes the waiting turns with no project
    that belong to the project. The caller commits.

    PostgreSQL can end the transaction because of a deadlock (SQLSTATE 40P01). The caller then
    runs its whole transaction again."""
    clear_on_commit(session).add(user_id)
    await lock_for_erase(session, user_id)
    # A refused removal leaves no written project behind, also when the caller commits.
    async with session.begin_nested():
        await claim_loose_turns(session, user_id=user_id, project=project, session_ids=session_ids)
        await forget_places(session, user_id=user_id, project=project, session_ids=session_ids)
        return await session_erasure.remove(
            session, user_id=user_id, project=project, session_ids=session_ids
        )


async def _claim_then_delete(
    delete: Callable[..., Awaitable[int]], session: AsyncSession, *, user_id: str, project: str
) -> int:
    """Take the erase lock and the waiting turns of *project*, then run *delete*."""
    clear_on_commit(session).add(user_id)
    await lock_for_erase(session, user_id)
    # A failed delete leaves no written project behind, also when the caller commits.
    async with session.begin_nested():
        await claim_loose_turns(session, user_id=user_id, project=project)
        return await delete(session, user_id=user_id, project=project)


async def session_memory_delete_by_project(
    session: AsyncSession, *, user_id: str, project: str
) -> int:
    """``repositories.session_memory.delete_by_project``. It also takes the waiting turns with no
    project that belong to the project.

    A project erase calls it and ``capture_inbox_delete_by_project`` in one transaction, before it
    deletes any turn of the project itself. The claim cannot see a deleted turn. So a later turn can
    still move to an older project, and a second run does not repair it.

    The caller commits. The delete takes the erase lock. So on PostgreSQL a caller that deleted rows
    in the transaction before the first of these calls can get a deadlock (SQLSTATE 40P01). After a
    deadlock the caller runs its whole transaction again."""
    return await _claim_then_delete(
        session_memory.delete_by_project, session, user_id=user_id, project=project
    )


async def capture_inbox_delete_by_project(
    session: AsyncSession, *, user_id: str, project: str
) -> int:
    """``repositories.capture_inbox.delete_by_project``. It also takes the waiting turns with no
    project that belong to the project. It writes the project on their memory rows, which
    ``session_memory_delete_by_project`` then deletes.

    Call both. After this call alone, those memory rows stay and now have the project. So recall of
    the project, and of its share pool, can read them.

    A project erase calls both in one transaction, before it deletes any turn of the project itself.
    The claim cannot see a deleted turn. So a later turn can still move to an older project, and a
    second run does not repair it.

    The caller commits. The delete takes the erase lock. So on PostgreSQL a caller that deleted rows
    in the transaction before the first of these calls can get a deadlock (SQLSTATE 40P01). After a
    deadlock the caller runs its whole transaction again."""
    return await _claim_then_delete(
        capture_inbox.delete_by_project, session, user_id=user_id, project=project
    )


def clear_saved_blocks_on_commit(session: AsyncSession, *user_ids: str) -> None:
    """For rows that the caller deletes in its own way. The commit of *session* clears the saved
    recall blocks of *user_ids*, on PostgreSQL in each process of the database."""
    clear_on_commit(session).update(user_ids)


async def session_memory_delete_null_project(session: AsyncSession, *, user_id: str) -> int:
    """``repositories.session_memory.delete_null_project``. The caller commits."""
    clear_on_commit(session).add(user_id)
    return await session_memory.delete_null_project(session, user_id=user_id)


__all__: list[str] = [
    "MEMORY_PURGE_TABLES",
    "OwnerExportError",
    "PurgeReport",
    "SessionErasureConflict",
    "admit_export",
    "agent_report_delete_for_scope",
    "build_export",
    "capture_inbox_delete_by_project",
    "capture_inbox_delete_null_project",
    "clear_saved_blocks_on_commit",
    "delete_memory_labels_for_project",
    "delete_old_injection_events",
    "purge_user",
    "remove_session_memory",
    "session_erasure_inventory",
    "session_erasure_other_project_sessions",
    "session_memory_delete_by_project",
    "session_memory_delete_null_project",
]
