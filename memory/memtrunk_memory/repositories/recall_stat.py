"""Repository for MemoryRecallStat rows (recall score-band/confidence/tier/outcome aggregates).

MemTrunk memory retrieval-quality
observability feature. Rows hold only numeric/categorical summary
counts derived from each recall — never recalled content (a leak-free
constraint). health_aggregate is self-scoped: takes user_id and never reads
another user's rows.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import BigInteger, cast, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryRecallStat
from ..shared.project_scope import _NO_PROJECT
from ..shared.runtime_config import low_confidence_floor_default


async def record_summary(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None,
    top_relevance: float | None,
    tiers: Sequence[str],
    outcome: str,
    low_confidence_floor: float,
) -> None:
    """Upsert-increment one recall's score-band/confidence/tier/outcome counts.

    *project* None is stored under the "" sentinel (mirrors UsageStat.key's ""
    for "allTime") since a nullable column cannot sit in a composite primary
    key. *top_relevance* None (neither a rerankScore nor a denseScore fallback
    on any recalled row) skips the scoreBand and confidence metrics entirely; there
    is no score to bucket. A scored recall also writes one ``confidence`` row, ``low`` when
    *top_relevance* is below *low_confidence_floor* and ``ok`` otherwise: the floor the
    caller used for this recall's abstain decision, so the rate never depends on a later
    change of the floor. *tiers* is the tier label of every
    row returned by this recall (may repeat — each occurrence increments its
    tier's count by one). Uses the dialect INSERT … ON CONFLICT DO UPDATE
    construct, one statement per distinct key, mirroring the host's tool-stats upsert.
    """
    bucket = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    proj = project or ""
    deltas: Counter[tuple[str, str, str, str, str]] = Counter()
    if top_relevance is not None:
        decile = min(9, max(0, int(top_relevance * 10)))
        deltas[(bucket, user_id, proj, "scoreBand", str(decile))] += 1
        band = "low" if top_relevance < low_confidence_floor else "ok"
        deltas[(bucket, user_id, proj, "confidence", band)] += 1
    for tier in tiers:
        deltas[(bucket, user_id, proj, "tier", tier)] += 1
    deltas[(bucket, user_id, proj, "outcome", outcome)] += 1

    insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
    for (bkt, uid, pj, metric, key), count in deltas.items():
        stmt = insert(MemoryRecallStat).values(
            bucket=bkt, userId=uid, project=pj, metric=metric, key=key, count=count
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                MemoryRecallStat.bucket,
                MemoryRecallStat.userId,
                MemoryRecallStat.project,
                MemoryRecallStat.metric,
                MemoryRecallStat.key,
            ],
            set_={"count": MemoryRecallStat.count + stmt.excluded["count"]},
        )
        await session.execute(stmt)


async def health_aggregate(
    session: AsyncSession,
    user_id: str,
    *,
    since_days: int = 30,
    low_confidence_floor: float | None = None,
) -> dict[str, Any]:
    """Self-scoped recall-quality summary for the Memory Health overview panel.

    Folds this user's memory_recall_stat rows over the trailing *since_days* UTC
    days into a score-band distribution, tier/outcome breakdowns, and a headline
    low-confidence rate (share of SCORED recalls banded ``low`` when they were recorded).
    The rate and the scored total read only the ``confidence`` metric, so rows recorded
    before that metric existed do not count in them. *low_confidence_floor* is echoed in
    the result and never re-bands a row; None echoes the shipped default.
    """
    floor = low_confidence_floor_default() if low_confidence_floor is None else low_confidence_floor
    since_bucket = (datetime.now(timezone.utc) - timedelta(days=since_days)).strftime("%Y-%m-%d")
    rows = (
        await session.execute(
            select(
                MemoryRecallStat.project,
                MemoryRecallStat.metric,
                MemoryRecallStat.key,
                # SUM of a bigint is numeric on PostgreSQL and asyncpg returns Decimal for it.
                cast(func.sum(MemoryRecallStat.count), BigInteger),
            )
            .where(MemoryRecallStat.userId == user_id, MemoryRecallStat.bucket >= since_bucket)
            .group_by(MemoryRecallStat.project, MemoryRecallStat.metric, MemoryRecallStat.key)
        )
    ).all()

    score_distribution: Counter[str] = Counter()
    confidence: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    by_project: dict[str, dict[str, int]] = defaultdict(
        lambda: {"scored": 0, "lowConfidence": 0, "recalls": 0}
    )
    for project, metric, key, count in rows:
        proj = project or _NO_PROJECT
        if metric == "scoreBand":
            score_distribution[key] += count
        elif metric == "confidence":
            confidence[key] += count
            by_project[proj]["scored"] += count
            if key == "low":
                by_project[proj]["lowConfidence"] += count
        elif metric == "tier":
            tiers[key] += count
        elif metric == "outcome":
            outcomes[key] += count
            by_project[proj]["recalls"] += count

    total_scored = confidence["low"] + confidence["ok"]
    total_low = confidence["low"]
    return {
        "sinceDays": since_days,
        "lowConfidenceFloor": floor,
        "totalScoredRecalls": total_scored,
        "lowConfidenceRate": (total_low / total_scored) if total_scored else None,
        "scoreDistribution": dict(score_distribution),
        "tiers": dict(tiers),
        "outcomes": dict(outcomes),
        "byProject": {
            proj: {
                "recalls": slot["recalls"],
                "lowConfidenceRate": (
                    (slot["lowConfidence"] / slot["scored"]) if slot["scored"] else None
                ),
            }
            for proj, slot in by_project.items()
        },
    }


__all__ = ["record_summary", "health_aggregate"]
