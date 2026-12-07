"""Builds the dedup-label batch of an adjudication run and hands it to the registered hook.

Core only builds the record and calls ``MemoryExtension.dedup_labels``. Consent, storage,
retention and erasure belong to the add-on. With no hook registered, nothing here runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from ..shared import extensions
from ..shared.dedup_label_batch import (
    Applied,
    DedupLabelBatch,
    LabelCandidate,
    LabelClaim,
    SourcePath,
)
from ..shared.platform.logs import logger
from .adjudicator import ClaimPair, Verdict


@dataclass(frozen=True, slots=True)
class LabelRun:
    """The id and clock that every batch of one adjudication run shares."""

    run_id: str
    created_at: str

    @classmethod
    def new(cls) -> LabelRun:
        return cls(uuid4().hex, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z"))


def claim_for(
    *,
    text: str,
    project: str | None,
    tier: str | None,
    knowledge_type: str | None,
    incoming_memory_id: int | None,
    applied: Applied,
    candidates: Mapping[int, Mapping[str, Any]],
    verdict: Verdict,
) -> LabelClaim | None:
    """The label claim of one adjudicated claim, or None when the model gave no answer for it.

    *candidates* maps each batch-local ref to the stored row the adjudicator saw. A row with no
    id cannot be named and is left out.
    """
    if verdict.raw_decision is None:
        return None
    return LabelClaim(
        text=text,
        project=project,
        tier=tier,
        knowledge_type=knowledge_type,
        incoming_memory_id=incoming_memory_id,
        applied=applied,
        candidates=tuple(
            LabelCandidate(
                ref=ref,
                memory_id=row["id"],
                tier=row.get("tier"),
                knowledge_type=row.get("knowledgeType"),
                project=row.get("project"),
                chars=len(str(row.get("content") or "")),
                similarity=row.get("similarity"),
            )
            for ref, row in sorted(candidates.items())
            if row.get("id") is not None
        ),
        decision=verdict.decision,
        ref=verdict.ref,
        confidence=verdict.confidence,
        outcome=verdict.outcome,
        raw_decision=verdict.raw_decision,
        raw_ref=verdict.raw_ref,
        gate=verdict.gate,
        bar_used=verdict.bar_used,
        judge_model=verdict.judge_model,
        prompt_hash=verdict.prompt_hash,
    )


async def emit_dedup_labels(
    session: AsyncSession,
    *,
    run: LabelRun,
    user_id: str,
    session_id: str | None,
    source_path: SourcePath,
    claims: Sequence[LabelClaim],
    dry_run: bool = False,
) -> None:
    """Call the hook with *claims* in a savepoint of *session*. Never raises.

    A hook failure rolls the savepoint back, is logged by type only and leaves the rest of the
    caller's transaction intact.
    """
    if not claims or (hook := extensions.get_dedup_labels()) is None:
        return
    batch = DedupLabelBatch(
        user_id=user_id,
        session_id=session_id,
        source_path=source_path,
        run_id=run.run_id,
        created_at=run.created_at,
        dry_run=dry_run,
        claims=tuple(claims),
    )
    try:
        async with session.begin_nested():
            await hook(session, batch)
    except Exception as exc:  # fail-open: a label hook must never decide a verdict action
        logger.warn(f"[DedupLabel] hook failed: {type(exc).__name__}")


async def emit_ingest_labels(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None,
    source_session_id: str | None,
    role: str,
    claim_pairs: Sequence[ClaimPair],
    staged: Sequence[tuple[dict[str, Any], dict[int, dict[str, Any]]]],
    verdicts: Sequence[Verdict],
    folded: set[int],
    supersede_intents: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> None:
    """Hand the labels of one ingest batch to the hook once its new rows are written.

    *claim_pairs*, *staged* and *verdicts* run in the same order. A stored claim carries its
    new row id, so call this after the insert. Never raises.
    """
    if extensions.get_dedup_labels() is None:
        return
    superseded = {id(successor) for _stale, successor in supersede_intents}
    try:
        claims = [
            claim
            for pair, (new_row, by_ref), verdict in zip(claim_pairs, staged, verdicts)
            if (
                claim := claim_for(
                    text=pair.text,
                    project=project,
                    tier=new_row.get("tier"),
                    knowledge_type=pair.knowledge_type,
                    incoming_memory_id=None if id(new_row) in folded else new_row.get("id"),
                    applied=(
                        "folded"
                        if id(new_row) in folded
                        else "superseded"
                        if id(new_row) in superseded
                        else "stored"
                    ),
                    candidates=by_ref,
                    verdict=verdict,
                )
            )
            is not None
        ]
    except Exception as exc:  # fail-open: a label build must never decide a verdict action
        logger.warn(f"[DedupLabel] label build failed: {type(exc).__name__}")
        return
    await emit_dedup_labels(
        session,
        run=LabelRun.new(),
        user_id=user_id,
        session_id=source_session_id,
        source_path="ingest-procedures" if role == "procedure" else "ingest-facts",
        claims=claims,
    )
