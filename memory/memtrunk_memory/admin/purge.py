"""Memory's half of the user purge (GDPR Art. 17).

The gateway erases its own tables first and resyncs the principal mirror, then calls this. It never
touches the mirror (``memory_principal*``), the gateway policy row or any gateway table. A failed
table is data in the result, not an exception, so the gateway can audit the partial drain.
"""

from __future__ import annotations

from ..shared.platform.engine import get_memory_sessionmaker
from ..repositories import purge
from .envelope import AdminCall, AdminResult, MemoryActor


async def purge_user(actor: MemoryActor, call: AdminCall) -> AdminResult:
    report = await purge.purge_user(
        get_memory_sessionmaker(), call.path["user_id"], dry_run=call.body["dryRun"]
    )
    return AdminResult(
        {
            "deleted": report.deleted,
            "remaining": report.remaining,
            "failedTable": report.failed_table,
        }
    )
