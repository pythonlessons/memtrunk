"""Tests for the MemoryRecallStat repository (recall-quality summary aggregate).

record_summary upsert-increments score-band/tier/outcome counts per (day, user,
project, metric, key) -- same dialect ON CONFLICT DO UPDATE pattern as
the host's tool-stats upsert. Test
top_relevance values are restricted to binary-exact fractions (0.5, 0.25, 0.75,
0.125, 0.875, 1.0, 0.0) so hand-computed expected deciles (int(top_relevance*10))
can never be thrown off by float rounding.

health_aggregate folds those rows into the self-scoped Memory Health overview
shape the memory overview reads.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from memtrunk_memory.injection import recall_injection
from memtrunk_memory.shared.models import MemoryRecallStat
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.runtime_config import low_confidence_floor_default
from memtrunk_memory.shared import knob_store
from memtrunk_memory.repositories import recall_stat


FLOOR = 0.3


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ─── Repository: record_summary ───────────────────────────────────────────────


async def test_record_summary_inserts_scoreband_confidence_tier_outcome_rows(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=0.5,
        tiers=["episodic", "episodic", "working"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    score_row = await db_session.get(MemoryRecallStat, (_today(), "u1", "", "scoreBand", "5"))
    tier_episodic = await db_session.get(MemoryRecallStat, (_today(), "u1", "", "tier", "episodic"))
    tier_working = await db_session.get(MemoryRecallStat, (_today(), "u1", "", "tier", "working"))
    outcome_row = await db_session.get(
        MemoryRecallStat, (_today(), "u1", "", "outcome", "injected")
    )
    confidence_row = await db_session.get(
        MemoryRecallStat, (_today(), "u1", "", "confidence", "ok")
    )
    assert score_row.count == 1
    assert confidence_row.count == 1
    assert tier_episodic.count == 2
    assert tier_working.count == 1
    assert outcome_row.count == 1


async def test_record_summary_sums_on_conflict(db_session):
    kwargs = {
        "user_id": "u1",
        "project": None,
        "top_relevance": 0.25,
        "tiers": ["episodic"],
        "outcome": "injected",
        "low_confidence_floor": FLOOR,
    }
    await recall_stat.record_summary(db_session, **kwargs)
    await db_session.commit()
    await recall_stat.record_summary(db_session, **kwargs)
    await db_session.commit()

    outcome_row = await db_session.get(
        MemoryRecallStat, (_today(), "u1", "", "outcome", "injected")
    )
    score_row = await db_session.get(MemoryRecallStat, (_today(), "u1", "", "scoreBand", "2"))
    confidence_row = await db_session.get(
        MemoryRecallStat, (_today(), "u1", "", "confidence", "low")
    )
    assert outcome_row.count == 2
    assert score_row.count == 2
    assert confidence_row.count == 2


async def test_record_summary_none_project_stored_under_empty_string_sentinel(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=None,
        tiers=[],
        outcome="empty",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    row = await db_session.get(MemoryRecallStat, (_today(), "u1", "", "outcome", "empty"))
    assert row is not None
    assert row.project == ""


async def test_record_summary_named_project_stored_as_is(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project="proj-x",
        top_relevance=None,
        tiers=[],
        outcome="empty",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    row = await db_session.get(MemoryRecallStat, (_today(), "u1", "proj-x", "outcome", "empty"))
    assert row is not None


async def test_record_summary_none_top_relevance_skips_scoreband_and_confidence_metrics(
    db_session,
):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=None,
        tiers=["episodic"],
        outcome="unscored",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    tier_row = await db_session.get(MemoryRecallStat, (_today(), "u1", "", "tier", "episodic"))
    assert tier_row.count == 1
    score_rows = (
        (
            await db_session.execute(
                select(MemoryRecallStat).where(
                    MemoryRecallStat.metric.in_(("scoreBand", "confidence")),
                    MemoryRecallStat.userId == "u1",
                )
            )
        )
        .scalars()
        .all()
    )
    assert score_rows == []


async def test_record_summary_empty_tiers_skips_tier_metric(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=None,
        tiers=[],
        outcome="empty",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    tier_rows = (
        (
            await db_session.execute(
                select(MemoryRecallStat).where(
                    MemoryRecallStat.metric == "tier", MemoryRecallStat.userId == "u1"
                )
            )
        )
        .scalars()
        .all()
    )
    assert tier_rows == []


async def test_record_summary_scopes_rows_by_user_id(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=0.5,
        tiers=["episodic"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await recall_stat.record_summary(
        db_session,
        user_id="u2",
        project=None,
        top_relevance=0.5,
        tiers=["episodic"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    u1_row = await db_session.get(MemoryRecallStat, (_today(), "u1", "", "outcome", "injected"))
    u2_row = await db_session.get(MemoryRecallStat, (_today(), "u2", "", "outcome", "injected"))
    assert u1_row.count == 1
    assert u2_row.count == 1


# ─── Repository: health_aggregate ──────────────────────────────────────────────


async def test_health_aggregate_computes_score_distribution_and_low_confidence_rate(db_session):
    for top_relevance in (0.125, 0.5, 0.75):  # deciles 1 (low), 5, 7
        await recall_stat.record_summary(
            db_session,
            user_id="u1",
            project=None,
            top_relevance=top_relevance,
            tiers=["episodic"],
            outcome="injected",
            low_confidence_floor=FLOOR,
        )
    await db_session.commit()

    health = await recall_stat.health_aggregate(db_session, "u1")

    assert health["totalScoredRecalls"] == 3
    assert health["scoreDistribution"] == {"1": 1, "5": 1, "7": 1}
    assert health["lowConfidenceRate"] == 1 / 3  # recorded at floor 0.3 -> only 0.125 is low
    assert health["tiers"] == {"episodic": 3}
    assert health["outcomes"] == {"injected": 3}


async def test_health_aggregate_no_scored_recalls_yields_none_low_confidence_rate(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=None,
        tiers=[],
        outcome="empty",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    health = await recall_stat.health_aggregate(db_session, "u1")
    assert health["totalScoredRecalls"] == 0
    assert health["lowConfidenceRate"] is None


async def test_health_aggregate_self_scoped_across_users(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=0.5,
        tiers=["episodic"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await recall_stat.record_summary(
        db_session,
        user_id="u2",
        project=None,
        top_relevance=0.125,
        tiers=["working"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    u1_health = await recall_stat.health_aggregate(db_session, "u1")
    u2_health = await recall_stat.health_aggregate(db_session, "u2")

    assert u1_health["scoreDistribution"] == {"5": 1}
    assert u1_health["tiers"] == {"episodic": 1}
    assert u2_health["scoreDistribution"] == {"1": 1}
    assert u2_health["tiers"] == {"working": 1}


async def test_health_aggregate_since_days_window_excludes_old_bucket(db_session):
    old_bucket = (datetime.now(timezone.utc) - timedelta(days=40)).strftime("%Y-%m-%d")
    db_session.add(
        MemoryRecallStat(
            bucket=old_bucket, userId="u1", project="", metric="scoreBand", key="5", count=1
        )
    )
    db_session.add(
        MemoryRecallStat(
            bucket=old_bucket, userId="u1", project="", metric="outcome", key="injected", count=1
        )
    )
    await db_session.commit()
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=0.75,
        tiers=["episodic"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    health = await recall_stat.health_aggregate(db_session, "u1", since_days=30)
    assert health["totalScoredRecalls"] == 1  # the 40-day-old row falls outside the window
    assert health["scoreDistribution"] == {"7": 1}


async def test_health_aggregate_floor_param_is_a_pure_echo(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=0.25,
        tiers=["episodic"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    default_floor = await recall_stat.health_aggregate(db_session, "u1")
    narrower_floor = await recall_stat.health_aggregate(db_session, "u1", low_confidence_floor=0.25)

    assert default_floor["lowConfidenceRate"] == 1.0  # banded low at record time (0.25 < 0.3)
    assert narrower_floor["lowConfidenceRate"] == 1.0  # the read-time floor never re-bands
    assert narrower_floor["lowConfidenceFloor"] == 0.25
    assert default_floor["lowConfidenceFloor"] == low_confidence_floor_default()


async def test_health_aggregate_groups_by_project_with_none_sentinel(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=0.125,
        tiers=["episodic"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project="proj-x",
        top_relevance=0.75,
        tiers=["episodic"],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    health = await recall_stat.health_aggregate(db_session, "u1")

    assert health["byProject"]["(none)"] == {"recalls": 1, "lowConfidenceRate": 1.0}
    assert health["byProject"]["proj-x"] == {"recalls": 1, "lowConfidenceRate": 0.0}


async def test_health_aggregate_echoes_since_days_and_floor_params(db_session):
    health = await recall_stat.health_aggregate(
        db_session, "u1", since_days=7, low_confidence_floor=0.4
    )
    assert health["sinceDays"] == 7
    assert health["lowConfidenceFloor"] == 0.4


async def _confidence_counts(db_session, user_id: str = "u1") -> dict[str, int]:
    rows = await db_session.execute(
        select(MemoryRecallStat.key, MemoryRecallStat.count).where(
            MemoryRecallStat.metric == "confidence", MemoryRecallStat.userId == user_id
        )
    )
    return dict(rows.all())


async def test_record_summary_bands_a_score_equal_to_the_floor_as_ok(db_session):
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=0.5,
        tiers=[],
        outcome="injected",
        low_confidence_floor=0.5,
    )
    await db_session.commit()

    assert await _confidence_counts(db_session) == {"ok": 1}


async def test_health_aggregate_sub_decile_floor_bands_through_the_confidence_metric(db_session):
    for top_relevance in (0.0005, 0.002):
        await recall_stat.record_summary(
            db_session,
            user_id="u1",
            project=None,
            top_relevance=top_relevance,
            tiers=["episodic"],
            outcome="injected",
            low_confidence_floor=0.001,
        )
    await db_session.commit()

    health = await recall_stat.health_aggregate(db_session, "u1", low_confidence_floor=0.001)

    assert await _confidence_counts(db_session) == {"low": 1, "ok": 1}
    assert health["totalScoredRecalls"] == 2
    assert health["lowConfidenceRate"] == 0.5
    assert health["scoreDistribution"] == {"0": 2}
    assert health["byProject"]["(none)"]["lowConfidenceRate"] == 0.5


async def test_health_aggregate_ignores_rows_recorded_without_a_confidence_metric(db_session):
    db_session.add_all(
        [
            MemoryRecallStat(
                bucket=_today(), userId="u1", project="", metric="scoreBand", key="1", count=4
            ),
            MemoryRecallStat(
                bucket=_today(), userId="u1", project="", metric="outcome", key="injected", count=4
            ),
        ]
    )
    await db_session.commit()

    health = await recall_stat.health_aggregate(db_session, "u1")

    assert health["totalScoredRecalls"] == 0
    assert health["lowConfidenceRate"] is None
    assert health["scoreDistribution"] == {"1": 4}
    assert health["byProject"]["(none)"] == {"recalls": 4, "lowConfidenceRate": None}


async def test_health_aggregate_counts_only_post_change_rows_beside_old_ones(db_session):
    db_session.add(
        MemoryRecallStat(
            bucket=_today(), userId="u1", project="", metric="scoreBand", key="1", count=4
        )
    )
    await recall_stat.record_summary(
        db_session,
        user_id="u1",
        project=None,
        top_relevance=0.125,
        tiers=[],
        outcome="injected",
        low_confidence_floor=FLOOR,
    )
    await db_session.commit()

    health = await recall_stat.health_aggregate(db_session, "u1")

    assert health["totalScoredRecalls"] == 1
    assert health["lowConfidenceRate"] == 1.0
    assert health["scoreDistribution"] == {"1": 5}


async def test_mcp_recall_persist_writes_the_confidence_row_from_the_knob_floor(
    db_engine, monkeypatch
):
    monkeypatch.setitem(knob_store.MEMORY_KNOB_DEFAULTS, "memoryLowConfidenceFloor", 0.6)

    await recall_injection._persist_mcp_recall(
        user_id="u1",
        session_id=None,
        project="proj-x",
        rows=[{"id": 1, "tier": "episodic", "denseScore": 0.5}],
        rendered_ids=[1],
        rendered_chars=[10],
        block_chars=10,
        stamp_iso="2026-01-01T00:00:00.000Z",
    )

    async with get_memory_sessionmaker()() as session:
        assert await _confidence_counts(session) == {"low": 1}
        assert (await recall_stat.health_aggregate(session, "u1"))["lowConfidenceRate"] == 1.0
