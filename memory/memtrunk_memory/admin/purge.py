"""Memory's half of the user purge (GDPR Art. 17).

The gateway erases its own tables first and resyncs the principal mirror, then calls this. It never
touches the mirror (``memory_principal*``), the gateway policy row or any gateway table. A failed
table is data in the result, not an exception, so the gateway can audit the partial drain.
"""

from __future__ import annotations

from ..injection.ledger_erase import erasing
from ..shared.platform.engine import get_memory_sessionmaker
from ..repositories import purge
from .envelope import AdminCall, AdminResult, MemoryActor


async def purge_user(actor: MemoryActor, call: AdminCall) -> AdminResult:
    user_id, dry_run = call.path["user_id"], call.body["dryRun"]
    async with erasing(*(() if dry_run else (user_id,))):
        report = await purge.purge_user(get_memory_sessionmaker(), user_id, dry_run=dry_run)
    return AdminResult(
        {
            "deleted": report.deleted,
            "remaining": report.remaining,
            "failedTable": report.failed_table,
        }
    )
