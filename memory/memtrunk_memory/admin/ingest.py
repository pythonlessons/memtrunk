"""Direct memory ingest: write the caller's OWN memory with no proxy in the request path.

Two writes share the body. ``remember=false`` captures the turns for the existing enrichment ->
consolidation pipeline; whether the caller's capture consent allows it is the gateway's verdict,
passed in as ``captureAllowed``, which memory can only narrow further against its own mirror.
``remember=true`` writes finished durable memories directly. The gateway authenticates the caller and
folds ``project`` to its canonical form, because this package may not import the layer that owns the
folding.

Errors: 400 for a consent refusal (the caller is authorized; the deployment or the user is simply not
collecting), the exception's own status for a bound or shape violation.
"""

from __future__ import annotations

from ..ingestion.direct_ingest import (
    DirectIngestConsentError,
    DirectIngestValidationError,
    execute_service_ingest,
)
from ..shared.memory_service_wire import IngestServiceRequest
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor, MemoryAdminError


async def ingest(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Capture conversation turns, or remember durable facts, for the authenticated caller.

    Idempotent for capture: a retried payload inserts each turn at most once (``turn_id`` when given,
    else a content hash). ``remember`` has no natural key, so a retry stores another row. Audited with
    counts and ids only, never turn text.
    """
    body = call.body
    req = IngestServiceRequest(
        user_id=actor.user_id,
        project=body["project"],
        session_id=body["session_id"],
        turns=[
            {key: value for key, value in turn.items() if value is not None}
            for turn in body["turns"]
        ],
        remember=body["remember"],
        tier=body["tier"],
        knowledge_type=body["knowledge_type"],
        concepts=body["concepts"],
        entities=[
            {key: value for key, value in entity.items() if value is not None}
            for entity in body["entities"]
        ],
        session_content_opt_in=body["captureAllowed"],
    )
    try:
        resp = await execute_service_ingest(req)
    except DirectIngestConsentError as exc:
        raise MemoryAdminError(400, str(exc)) from exc
    except DirectIngestValidationError as exc:
        raise MemoryAdminError(exc.status_code, str(exc)) from exc
    audit = AuditEvent(
        "memory.ingest",
        "user",
        actor.user_id,
        after={
            "project": resp.project,
            "sessionId": resp.session_id,
            "remember": body["remember"],
            "ingestedTurns": resp.ingested_turns,
            "skippedDuplicates": resp.skipped_duplicates,
            "rememberedIds": resp.remembered_ids,
            "apiKeyId": body["apiKeyId"],
        },
    )
    return AdminResult(resp.to_wire_dict(), (audit,))
