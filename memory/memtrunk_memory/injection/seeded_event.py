"""The one telemetry write of a subagent that copied the saved block of its parent."""

from __future__ import annotations

from ..repositories import injection_event
from ..shared.platform.clock import now_iso
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.logs import logger


async def _persist_seeded_event(
    *,
    row_count: int,
    injected_chars: int,
    user_id: str,
    session_id: str | None,
    agent_id: str | None,
    parent_agent_id: str | None,
    project: str | None,
    mode_label: str | None,
    correlation_id: str | None,
) -> None:
    """Write the one ``seeded`` injection event for a child that copied its parent ledger.

    The row holds counts only: the seeded text length and the number of seeded ids. It writes no
    recall stat row and no query row. ``renderedIds`` stays empty because the training export
    needs ``renderedChars`` to match ``renderedIds`` in length. The caller reads both counts when
    it schedules the write, because the ledger keeps changing before the task runs. Own session,
    fail open.
    """
    try:
        async with get_memory_sessionmaker()() as db:
            await injection_event.record(
                db,
                ts=now_iso(),
                correlation_id=correlation_id,
                user_id=user_id,
                session_id=session_id,
                agent_id=agent_id,
                parent_agent_id=parent_agent_id,
                project=project,
                outcome=injection_event.SEEDED_OUTCOME,
                top_relevance=None,
                row_count=row_count,
                injected_chars=injected_chars,
                candidate_ids=[],
                candidate_scores=[],
                candidate_dense_scores=[],
                rendered_ids=[],
                rendered_chars=[],
                pool_ids=[],
                config_fingerprint=None,
                subagent_recall_mode=mode_label,
                recall_origin="seed",
            )
            await db.commit()
    except Exception as exc:  # noqa: BLE001 — best-effort, never breaks the request
        logger.debug(f"[memory] seeded-event persist failed: {type(exc).__name__}")
