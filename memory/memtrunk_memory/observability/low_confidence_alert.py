"""Low-confidence memory-recall admin alert.

A MemTrunk-original retrieval-quality guardrail.
Fires at most one admin notification per (user, throttle-window) when a user's
recent recalls are dominated by low-confidence (sub-floor ``top_relevance``)
hits — a signal the memory index is thin for that user's query mix, or the
floor is set too high. Evaluated inline in the fire-and-forget recall-summary
persist task, gated by ``memoryLowConfidenceAlertsEnabled`` (default OFF -> zero
work). No background loop. The alert is recorded in memory's event outbox; the gateway drains it
into the admins' notifications.

Two throttle layers, mirroring error_notifier's posture: a cheap in-process
per-window bucket (``_last_alert_bucket``) short-circuits the trailing-window
aggregate read + send on all but the first sub-floor recall of a window;
the outbox's unacked ``dedupe_key`` (and the gateway's unread-notification check) is the DB
backstop that also collapses blue/green deploy colors racing the same window and survives a
restart.

Construct-safe: the notification carries only counts, a percentage, the window,
and the floor — never recalled content. The affected
``userId`` rides the redacted ``meta`` (admins already see per-user memory state
on the Users page; this is not a cross-user oracle to a non-admin).
"""

from __future__ import annotations

import math
import time
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.platform.engine import get_memory_sessionmaker
from ..repositories.events import emit_memory_event
from ..shared.platform.logs import logger
from ..shared.runtime_config import low_confidence_floor_default, server_settings

# Trailing window (days) the low-confidence rate is measured over. Fixed, not a
# setting: the throttle-window/min-recalls/rate knobs already tune sensitivity,
# and a second window control would only muddy them.
_ALERT_WINDOW_DAYS = 7

# In-process throttle: userId -> the throttle bucket an alert was last evaluated
# for. Best-effort and per-process (blue/green each hold their own copy); the outbox's
# unacked dedupeKey check and the gateway's unread-notification check are the cross-process
# and restart backstop.
_last_alert_bucket: dict[str, int] = {}


def top_relevance(rows: list[dict[str, Any]]) -> float | None:
    """Absolute top-relevance for a recall's *rows*, or None when unscored.

    ``sigmoid(max rerankScore)`` when any row carries one — the raw cross-encoder logit
    is the primary absolute-relevance signal, sigmoid-bounded to [0,1] (the time-aware
    ``score`` is min-max normalized *within* the candidate set, so its top is ~1.0
    regardless of true quality). Falls back to the raw max ``denseScore`` (cosine
    similarity, nominally [-1,1] though real embeddings rarely go negative — no
    sigmoid transform, it's already bounded) when NO row carries a rerankScore, e.g. a
    deployment
    running ``MEMORY_RERANKER_PROVIDER=none``: both the abstain gate and the
    alert producer below depend on this function, and without the fallback both are
    permanently inert whenever the reranker is off. None only when NEITHER signal is
    present anywhere in *rows* — the caller treats that as "unscored", never
    low-confidence.
    """
    rerank_scores = [row["rerankScore"] for row in rows if row.get("rerankScore") is not None]
    if rerank_scores:
        return 1.0 / (1.0 + math.exp(-max(rerank_scores)))
    dense_scores = [row["denseScore"] for row in rows if row.get("denseScore") is not None]
    if dense_scores:
        return max(dense_scores)
    return None


async def maybe_alert_low_confidence(
    session: AsyncSession, *, user_id: str, top_relevance_value: float | None
) -> None:
    """Fire at most one throttled admin alert when *user_id*'s recent recalls are
    dominated by sub-floor top-relevance.

    Cheap-exits unless alerts are enabled AND this recall is itself low-confidence
    AND this window hasn't been evaluated yet — only then is the trailing-window
    aggregate read. Best-effort: any failure is logged and swallowed so it can
    never break the persist task it runs inside.
    """
    try:
        settings = server_settings()
        if not settings.get("memoryLowConfidenceAlertsEnabled", False):
            return
        floor = settings.get("memoryLowConfidenceFloor", low_confidence_floor_default())
        # Only a sub-floor recall can push the rate up or warrant a fresh look;
        # an unscored recall (None) is never treated as low-confidence.
        if top_relevance_value is None or top_relevance_value >= floor:
            return
        throttle_hours = settings.get("memoryLowConfidenceAlertThrottleHours", 12)
        bucket = int(time.time() // (max(1, throttle_hours) * 3600))
        if _last_alert_bucket.get(user_id) == bucket:
            return

        min_recalls = settings.get("memoryLowConfidenceAlertMinRecalls", 20)
        rate_threshold = settings.get("memoryLowConfidenceAlertRate", 0.5)

        from ..repositories import recall_stat  # noqa: PLC0415

        health = await recall_stat.health_aggregate(
            session, user_id, since_days=_ALERT_WINDOW_DAYS
        )
        total = health["totalScoredRecalls"]
        rate = health["lowConfidenceRate"]
        if total < min_recalls or rate is None or rate < rate_threshold:
            return

        # Claim this window in-process before sending so a burst of sub-floor
        # recalls in the same window reads the aggregate at most once.
        _last_alert_bucket[user_id] = bucket
        pct = round(rate * 100)

        await emit_memory_event(
            get_memory_sessionmaker(),
            kind="memoryLowConfidence",
            severity="warning",
            audience="admins",
            subject_user_id=user_id,
            title="Memory recall quality is low",
            message=(
                f"{pct}% of the last {total} scored memory recalls fell below the "
                f"{floor:g} confidence floor over the past {_ALERT_WINDOW_DAYS} days. "
                "Consider enriching the memory index or lowering the floor."
            ),
            link="#/memory",
            metadata={
                "userId": user_id,
                "lowConfidenceRate": rate,
                "totalScoredRecalls": total,
                "floor": floor,
                "windowDays": _ALERT_WINDOW_DAYS,
            },
            dedupe_key=f"memoryLowConfidence:{user_id}:{bucket}",
        )
    except Exception as exc:  # noqa: BLE001 — best-effort, never breaks the persist task
        logger.warn(f"low-confidence alert evaluation failed: {exc}")


__all__ = ["top_relevance", "maybe_alert_low_confidence"]
