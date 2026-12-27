"""A claimed job row for a test that calls ``_digest_and_store`` with no queue pass."""

from __future__ import annotations

from typing import Any

from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.shared.platform.clock import now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker


async def claimed_job(user_id: str, session_id: str) -> dict[str, Any]:
    """Queue the session and claim it. ``complete`` accepts only a job that the caller holds."""
    sm = get_memory_sessionmaker()
    await consolidation_jobs.enqueue_idle_sessions(
        sm, sessions=[(user_id, session_id)], now=now_iso()
    )
    (job,) = await consolidation_jobs.claim_batch(sm, limit=1, now=now_iso(), claimed_by="test")
    return job
