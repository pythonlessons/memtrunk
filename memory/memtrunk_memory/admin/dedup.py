"""Retro dedup sweep — the operator surface over ingestion/dedup_sweep.py.

Not self-scoped: an operator sweeps ANOTHER user's stored knowledge, so the target is an EXPLICIT
userId and the gate is role. ``dryRun`` defaults to TRUE: a sweep's effect is a set of LLM verdicts
nobody can predict, so the preview is the common case and applying is the exception.

Audited with counts only: the report carries ids, verdicts and scores but never claim text, and the
audit row is narrowed further to the aggregate counters.
"""

from __future__ import annotations

from ..shared.platform.engine import get_memory_sessionmaker
from ..ingestion.dedup_sweep import run_dedup_sweep
from .envelope import AdminCall, AdminResult, AuditEvent, MemoryActor

# Counters and flags only. `clusters` is excluded not because it holds text (it does not) but because
# an audit row is a durable summary, not a per-run dump — and a whitelist cannot leak a field a
# later report adds.
_AUDIT_KEYS = (
    "project",
    "dryRun",
    "enabled",
    "reason",
    "scanned",
    "singletons",
    "adjudicated",
    "merged",
    "reported",
    "retired",
    "stamped",
    "remaining",
    "complete",
    "budgetExhausted",
    "spendUsd",
    "seedsTimedOut",
    "seedsTimedOutIds",
    "nextAfterId",
    "unsweptBeforeCursor",
)


async def sweep(actor: MemoryActor, call: AdminCall) -> AdminResult:
    body = call.body
    report = await run_dedup_sweep(
        get_memory_sessionmaker(),
        user_id=body["userId"],
        project=body["project"],
        dry_run=body["dryRun"],
        after_id=body["afterId"],
    )
    audit = AuditEvent(
        "memory.dedup_sweep",
        "user",
        body["userId"],
        after={key: report[key] for key in _AUDIT_KEYS}
        | ({"afterId": body["afterId"]} if body["afterId"] is not None else {}),
    )
    return AdminResult(report, (audit,))
