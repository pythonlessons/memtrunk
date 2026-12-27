"""The label writes of the retro dedup sweep (``dedup_sweep``).

Each call of the ``dedup_labels`` hook runs in the user send scope. So a model request of the hook
reads the memory state of the user first, when it goes through the async model clients of this
package.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.erase_guard import surviving
from ..shared.dedup_label_batch import LabelClaim
from ..shared.platform.logs import logger
from .dedup_label_hook import LabelRun, emit_dedup_labels
from .job_send_scope import user_send_scope


async def write_sweep_labels(
    sm: async_sessionmaker[AsyncSession],
    session: AsyncSession,
    *,
    run: LabelRun,
    user_id: str,
    claims: Sequence[LabelClaim],
    dry_run: bool = False,
) -> None:
    """``emit_dedup_labels`` for one batch of the sweep, in *session*.

    Raises ``MemoryGateDiscard`` when a model request of the hook was refused. The caller must
    then not commit *session*.
    """
    async with user_send_scope(sm, user_id):
        await emit_dedup_labels(
            session,
            run=run,
            user_id=user_id,
            session_id=None,
            source_path="retro-sweep",
            claims=claims,
            dry_run=dry_run,
        )


async def emit_dry_labels(
    sm: async_sessionmaker[AsyncSession],
    *,
    run: LabelRun,
    user_id: str,
    claims: list[LabelClaim],
    seeds: list[dict[str, Any]],
) -> None:
    """Hand a dry run's claims to the hook in one short transaction that touches no memory row.
    A claim holds the text of its seed, so only a seed of *seeds* that survives keeps its claim."""
    if not claims:
        return
    try:
        async with sm() as session:
            alive = await surviving(session, user_id, seeds)
            claims = [claim for claim in claims if claim.incoming_memory_id in alive]
            await write_sweep_labels(
                sm, session, run=run, user_id=user_id, claims=claims, dry_run=True
            )
            await session.commit()
    except Exception as exc:  # fail-open: a preview report must not depend on the label hook
        logger.warn(f"[MemoryDedupSweep] dry-run label write failed: {type(exc).__name__}")
