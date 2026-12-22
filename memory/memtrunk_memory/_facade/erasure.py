"""Session memory, erasure, purge and owner export.

The project delete functions take no erase lock. A caller that builds its own project erase calls
``repositories.erase_guard.lock_for_erase`` as the first statement of that transaction. Else a
worker that waits for a model call can store derived rows of the erased project.
"""

from __future__ import annotations

from ..shared.platform.engine import get_memory_sessionmaker
from ..owner_export import OwnerExportError, admit_export, build_export
from ..repositories import purge
from ..repositories.agent_report import delete_for_scope as agent_report_delete_for_scope
from ..repositories.capture_inbox import (
    delete_by_project as capture_inbox_delete_by_project,
    delete_null_project as capture_inbox_delete_null_project,
)
from ..repositories.injection_event import delete_old as delete_old_injection_events
from ..repositories.label_stat import delete_memory_labels_for_project
from ..repositories.purge import PURGE_TABLES as MEMORY_PURGE_TABLES, PurgeReport
from ..repositories.session_erasure import (
    SessionErasureConflict,
    inventory as session_erasure_inventory,
    other_project_sessions as session_erasure_other_project_sessions,
    remove as remove_session_memory,
)
from ..repositories.session_memory import (
    delete_by_project as session_memory_delete_by_project,
    delete_null_project as session_memory_delete_null_project,
)


async def purge_user(user_id: str, *, dry_run: bool = False) -> PurgeReport:
    """Erase every memory-owned row of *user_id* (GDPR Art. 17), or only count it with *dry_run*.

    Never touches the identity mirror (``memory_principal*``), the gateway policy row or any
    gateway table: the gateway erases its own and resyncs the mirror before calling this.
    Returns a report rather than raising so a failed table is data, not an exception.
    """
    return await purge.purge_user(get_memory_sessionmaker(), user_id, dry_run=dry_run)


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
    "delete_memory_labels_for_project",
    "delete_old_injection_events",
    "purge_user",
    "remove_session_memory",
    "session_erasure_inventory",
    "session_erasure_other_project_sessions",
    "session_memory_delete_by_project",
    "session_memory_delete_null_project",
]
