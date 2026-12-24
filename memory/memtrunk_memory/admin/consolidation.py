"""Consolidation queue dead-letter: the admin operational view and requeue."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ..shared.platform.engine import get_memory_sessionmaker
from ..ingestion.consolidation import effective_claim_lease_sec, effective_heartbeat_cutoff_sec
from ..ingestion.dead_revive import effective_revive_max
from ..repositories.consolidation_jobs import (
    consolidation_gate_health,
    list_dead,
    list_stale_claimed,
    requeue,
    status_counts,
)
from ..shared.knob_store import knob_snapshot
from ..shared.platform.clock import iso_after_seconds
from ..shared.platform.logs import logger
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor, MemoryAdminError


def _pending_age_sec(oldest_pending_iso: str | None) -> int | None:
    """Seconds since *oldest_pending_iso* (a now_iso()-format string), or None when nothing is
    pending. Clamped to 0 against clock skew."""
    if oldest_pending_iso is None:
        return None
    oldest = datetime.fromisoformat(oldest_pending_iso.replace("Z", "+00:00"))
    return max(0, int((datetime.now(UTC) - oldest).total_seconds()))


def _consolidation_gate_view(gate_health: dict[str, Any]) -> dict[str, Any] | None:
    """Flatten consolidation_gate_health()'s byReason map into a deterministically ordered
    ``reasons`` list — fault-kind first (the thing an admin must act on), then busiest, then
    alphabetical — plus the oldest pending job's age. None when nothing is currently deferred (an
    empty byReason map); distinct from the fail-soft None returned on a query error."""
    by_reason = gate_health.get("byReason") or {}
    if not by_reason:
        return None
    reasons = sorted(
        (
            {
                "reason": reason,
                "kind": info["kind"],
                "count": info["count"],
                "oldestDeferAt": info["oldestDeferAt"],
                "lastError": info["lastError"],
            }
            for reason, info in by_reason.items()
        ),
        key=lambda r: (r["kind"] != "fault", -r["count"], r["reason"]),
    )
    oldest_pending_at = gate_health.get("oldestPendingCreatedAt")
    return {
        "reasons": reasons,
        "oldestPendingAt": oldest_pending_at,
        "pendingAgeSec": _pending_age_sec(oldest_pending_at),
    }


async def dead_letter(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Dead-lettered jobs, stale claims and the gate-health block.

    ``staleClaimed`` resolves BOTH cutoffs through the same two helpers the reaper uses
    (``effective_claim_lease_sec`` for a claim with no progress heartbeat,
    ``effective_heartbeat_cutoff_sec`` for one that has published progress): a view judging
    staleness by its own rule would report claims the reaper leaves alone, or miss the ones it takes.
    ``degraded`` is True when the gate-health query itself failed (for instance under the very
    starvation this view diagnoses): ``gate`` is then None and the other fields are unaffected.
    """
    sm = get_memory_sessionmaker()
    cfg = knob_snapshot()
    lease_cutoff_iso = iso_after_seconds(-effective_claim_lease_sec(cfg))
    heartbeat_cutoff_iso = iso_after_seconds(-effective_heartbeat_cutoff_sec(cfg))
    gate: dict[str, Any] | None = None
    degraded = False
    try:
        gate = _consolidation_gate_view(await consolidation_gate_health(sm))
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[MemoryConsolidation] gate health query failed: {type(exc).__name__}")
        degraded = True
    return AdminResult(
        {
            "counts": await status_counts(sm),
            "deadLetter": await list_dead(sm, revive_max=effective_revive_max(cfg)),
            "staleClaimed": await list_stale_claimed(
                sm, claim_cutoff_iso=lease_cutoff_iso, heartbeat_cutoff_iso=heartbeat_cutoff_iso
            ),
            "gate": gate,
            "degraded": degraded,
        }
    )


async def requeue_job(actor: MemoryActor, call: AdminCall) -> AdminResult:
    job_id = call.path["job_id"]
    if not await requeue(get_memory_sessionmaker(), job_id):
        raise MemoryAdminError(404, "No dead-lettered job with that id")
    return AdminResult(
        {"jobId": job_id, "requeued": True},
        (
            AuditEvent(
                "consolidation.requeue",
                "consolidation_job",
                str(job_id),
                after={"status": "pending", "attempts": 0},
            ),
        ),
    )
