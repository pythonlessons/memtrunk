"""The authenticated owner's own memory download; never an admin listing surface."""

from __future__ import annotations

from ..owner_export import OwnerExportError, admit_export, build_export
from .envelope import AdminBinary, AdminCall, AuditEvent, MemoryActor, MemoryAdminError


async def owner_export(actor: MemoryActor, call: AdminCall) -> AdminBinary:
    if actor.user_id == "local" or actor.impersonating or actor.impersonator_id is not None:
        raise MemoryAdminError(403, "Memory export requires your own authenticated session")
    if call.query:
        raise MemoryAdminError(400, "Memory export does not accept query parameters")
    try:
        with admit_export(actor.user_id):
            body, row_count, exported_at = await build_export(actor.user_id)
    except OwnerExportError as exc:
        raise MemoryAdminError(exc.status_code, exc.detail, exc.headers) from None
    return AdminBinary(
        body,
        "application/json",
        {
            "Content-Disposition": f'attachment; filename="memtrunk-memories-{exported_at:%Y-%m-%d}.json"',
            "Cache-Control": "private, no-store",
        },
        (
            AuditEvent(
                "memory.owner_export",
                "user",
                actor.user_id,
                after={"formatVersion": 1, "rowCount": row_count, "bytes": len(body)},
            ),
        ),
    )
