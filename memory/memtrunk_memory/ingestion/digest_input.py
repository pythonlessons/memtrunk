"""Which turns of a session a digest may read, and the shadow measurement of those turns.

A turn that the digest does not read gets no promotion. It is stamped in place, so the queue does
not find it again, and retention can expire it. Two kinds of turn are withheld: a turn whose
provenance disqualifies it (``_origin_promotable``), and a user turn that a client program wrote,
such as a helper prompt or a continuation text (``is_harness_user_turn``). A person can type a
text that starts like one of those literals. Such a turn is then not digested either. It stays
stored and searchable.
"""

from __future__ import annotations

import time
from typing import Any

# Absolute on purpose: relatively importing the top-level metrics module from inside a
# memory/ subpackage can silently resolve to a memory-local `metrics`.
from ..shared.content_filters import is_harness_user_turn
from ..shared.models import (
    MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES,
    MEMORY_NON_PROMOTABLE_SESSION_KINDS,
)
from ..shared.platform import metrics
from ..shared.platform.logs import logger
from .contamination import ALGORITHM_VERSION, score_contamination


def _origin_promotable(turn: dict[str, Any]) -> bool:
    """Whether *turn*'s capture-time provenance permits promoting it into a durable tier.

    A PRECONDITION, not a weight. A turn that fails here is withheld from the digest input
    entirely, so it contributes nothing to the episodic summary and can produce neither a
    semantic fact nor a procedural row — it is not promoted at all, rather than promoted
    with a lower score. That makes the class behind much of the
    semantic-tier debris (subagent self-narration) unreachable regardless of extractor
    or prompt, which is what deleting a first-person heuristic could not achieve. Mirrors
    the shape of openclaw's `trustedOrigin && sessionKind === "interactive"` gate.

    NULL PASSES. Both columns are NULL on every turn captured before they existed, and NULL
    means "provenance was not recorded", not "provenance is hostile" — failing it would
    silently stop consolidating the entire pre-migration corpus. Only a POSITIVELY
    disqualifying value withholds a turn. The conservative-default rule this pairs with
    binds the WRITER (classify_origin never infers 'owner' without positive evidence), not
    the reader.

    The disqualifying values live in shared/models.py because retention reads the same fact:
    memory/repositories/session_memory._expiry_clause must exempt a turn withheld here from
    digest-gated expiry, since withholding guarantees it never gets a digest.
    """
    return (
        turn.get("tier") != "agent_reported"
        and turn.get("role") != "agent_reported"
        and turn.get("originClass") not in MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES
        and turn.get("sessionKind") not in MEMORY_NON_PROMOTABLE_SESSION_KINDS
    )


def _digestible(turn: dict[str, Any]) -> bool:
    """Whether the digest reads *turn*."""
    return _origin_promotable(turn) and not is_harness_user_turn(
        turn.get("role"), turn.get("content")
    )


def _split_promotable(
    turns: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """*turns* split into the ones the digest may read and the ones withheld from it."""
    promotable: list[dict[str, Any]] = []
    withheld: list[dict[str, Any]] = []
    for turn in turns:
        (promotable if _digestible(turn) else withheld).append(turn)
    return promotable, withheld


_contamination_log_times: dict[str, float] = {}


def _contamination_log_due(kind: str) -> bool:
    now = time.monotonic()
    if (previous := _contamination_log_times.get(kind)) is not None and now - previous < 60:
        return False
    _contamination_log_times[kind] = now
    return True


def _observe_contamination(turn: dict[str, Any]) -> None:
    result = score_contamination(str(turn.get("content") or ""))
    metrics.record_contamination_score(result.score, result.reasons)
    if result.flagged and _contamination_log_due("flagged"):
        logger.warn(
            "[MemoryConsolidation] contamination shadow flagged",
            meta={
                "version": ALGORITHM_VERSION,
                "turn_id": turn["id"],
                "score": result.score,
                "reasons": list(result.reasons),
                "discussion_discount": "discussionContext" in result.reasons,
            },
        )


def _record_contamination_error() -> None:
    try:
        metrics.record_contamination_error()
        if _contamination_log_due("error"):
            logger.warn(
                "[MemoryConsolidation] contamination shadow error",
                meta={"version": ALGORITHM_VERSION},
            )
    except Exception:  # noqa: BLE001 — even error reporting must not change the digest
        return
