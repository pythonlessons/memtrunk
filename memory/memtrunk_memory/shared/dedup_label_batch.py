"""The record that core hands to a dedup-label hook.

Plain frozen data with no logic and no import from another sub-package, so a hook can read it
without importing the ingestion code. One claim is one adjudicated claim with the candidates
the adjudicator saw for it and the verdict it reached.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SourcePath = Literal["ingest-facts", "ingest-procedures", "retro-sweep"]
Applied = Literal["folded", "superseded", "stored", "reported", "wouldMerge"]


@dataclass(frozen=True, slots=True, kw_only=True)
class LabelCandidate:
    """One stored row that the adjudicator saw for a claim, under its batch-local ``ref``."""

    ref: int
    memory_id: int
    tier: str | None
    knowledge_type: str | None
    project: str | None
    chars: int
    similarity: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class LabelClaim:
    """One adjudicated claim.

    ``text`` is the claim as core holds it. A hook that stores it applies its own scrubbing and
    consent gate. ``incoming_memory_id`` is the row of the claim itself: None when the verdict
    folded the claim away, and the seed row in a sweep. ``applied`` is what core did with the
    verdict. ``candidates`` follow ``ref`` order.

    ``decision``, ``ref``, ``confidence`` and ``outcome`` are the resolved verdict. The other
    verdict fields say how the model's own answer became that decision: ``raw_decision`` is the
    class it gave, ``raw_ref`` the candidate it named, ``gate`` the check that changed the answer,
    ``bar_used`` the confidence bar compared against, and ``judge_model`` with ``prompt_hash``
    name the served model and the system prompt. A claim with no model answer never reaches a hook.
    """

    text: str
    project: str | None
    tier: str | None
    knowledge_type: str | None
    incoming_memory_id: int | None
    applied: Applied
    candidates: tuple[LabelCandidate, ...]
    decision: str
    ref: int | None
    confidence: float
    outcome: str
    raw_decision: str
    raw_ref: int | None
    gate: str | None
    bar_used: float | None
    judge_model: str | None
    prompt_hash: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class DedupLabelBatch:
    """The claims of one adjudication run that share an owner, a source and a clock.

    ``run_id`` is a random hex id shared by every batch of one run. ``created_at`` is an ISO
    timestamp in UTC. ``dry_run`` marks a sweep that previews and changes no memory row.
    ``claims`` is never empty.
    """

    user_id: str
    session_id: str | None
    source_path: SourcePath
    run_id: str
    created_at: str
    dry_run: bool
    claims: tuple[LabelClaim, ...]
