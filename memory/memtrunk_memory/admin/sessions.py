"""Exact-project, self-only session inventory and memory-side content removal."""

from __future__ import annotations

from ..injection.ledger import reset_owner
from ..repositories.session_erasure import (
    SessionErasureConflict,
    inventory,
    other_project_sessions,
    remove,
)
from ..shared import extensions
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.logs import logger
from .envelope import AdminCall, AdminResult, MemoryActor, MemoryAdminError


def _project(value: str) -> str | None:
    return None if value == "(none)" else value


async def project_sessions(actor: MemoryActor, call: AdminCall) -> AdminResult:
    async with get_memory_sessionmaker()() as session:
        result = await inventory(
            session, user_id=actor.user_id, project=_project(call.query["project"])
        )
    return AdminResult({"project": call.query["project"], **result})


async def erase_sessions(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Remove the named sessions' memory rows in one transaction.

    ``spansOtherProjects`` names the sessions that also carry rows in other projects, which decides
    how much of its own capture data the gateway may erase. Memory's half commits first and can still
    conflict; the gateway's half is idempotent, so a retry after a later failure is safe.
    """
    if not actor.auth_enabled or actor.read_only or actor.impersonating:
        raise MemoryAdminError(403, "Session removal requires an authenticated owner")
    await extensions.erasure_provider().before_erasure(actor.user_id)
    project = _project(call.body["project"])
    try:
        async with get_memory_sessionmaker()() as session, session.begin():
            deleted = await remove(
                session, user_id=actor.user_id, project=project, session_ids=call.body["sessionIds"]
            )
            spans_other_projects = await other_project_sessions(
                session, user_id=actor.user_id, project=project, session_ids=call.body["sessionIds"]
            )
    except SessionErasureConflict as exc:
        raise MemoryAdminError(409, {"conflictCount": exc.count}) from exc
    try:
        reset_owner(user_id=actor.user_id)
    except Exception:
        logger.error("Local memory ledger invalidation failed", exc_info=True)
    return AdminResult({"deleted": deleted, "spansOtherProjects": sorted(spans_other_projects)})
