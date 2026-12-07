"""Tests for the outcome-learning scorer
(memory/observability/injection_signal_worker.py).

Covers the worker's own composition: the join to an assistant reply, wiring the
pure detectors in injection_signals.py into persisted MemoryInjectionSignal rows
and MemoryLabelStat labels, the chunked-batch drain, the advisory-lock
skip, and the per-batch heartbeat touch. Does NOT re-test
injection_signals.py's own regex/matching internals
(test_memory_injection_signals.py owns that) or label_stat.record_labels's /
label_aggregate's own counting and rate arithmetic (the host application's
label-stat tests own that) -- only that this worker calls them with the right arguments.
"""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.platform import periodic
from memtrunk_memory.shared.knob_store import set_knobs
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.models import (
    MemoryInjectionEvent,
    MemoryInjectionSignal,
    MemoryLabelStat,
    SessionMemory,
)
from memtrunk_memory.repositories.injection_event import select_unscored, write_signals
from memtrunk_memory.observability import injection_signal_worker as worker
from memtrunk_memory.shared.models import MemoryCaptureTurn
from tests.capture_support import capture_turn

_STALE_HEARTBEAT_AT = "2026-01-01T00:10:00.000Z"


@pytest.fixture(autouse=True)
def _isolate_heartbeat_label():
    yield
    periodic._heartbeats.pop(worker._LABEL, None)


@pytest.fixture(autouse=True)
def _isolate_adaptive_scorer_state():
    """Reset the adaptive batch-size + quarantine module globals before AND after
    every test -- they persist across ticks by design in production, so without this
    a test that degrades or quarantines a synthetic event leaks that state into the
    next test's own scorer run (mirrors _isolate_settings_cache's convention in
    conftest.py, which calls the same worker._reset_state())."""
    worker._reset_state()
    yield
    worker._reset_state()


def _poison(poison_ids: set[int]):
    """A worker._score_event stand-in that raises a synthetic failure for any event
    id in *poison_ids*, delegating to the real implementation otherwise -- captured
    BEFORE the monkeypatch replaces it, so the real path stays reachable."""
    real_score_event = worker._score_event

    async def _fake(session: AsyncSession, event: MemoryInjectionEvent, scored_at: str) -> None:
        if event.id in poison_ids:
            raise RuntimeError(f"synthetic failure for event {event.id}")
        await real_score_event(session, event, scored_at)

    return _fake


def _event(**overrides: Any) -> MemoryInjectionEvent:
    fields: dict[str, Any] = {
        "ts": "2026-08-01T00:00:00+00:00",
        "userId": "u1",
        "correlationId": "corr-1",
        "project": None,
        "outcome": "injected",
        "rowCount": 1,
        "injectedChars": 10,
        "candidateIds": [1],
        "candidateScores": [0.9],
        "candidateDenseScores": [0.5],
        "renderedIds": [1],
        "poolIds": [1],
    }
    fields.update(overrides)
    return MemoryInjectionEvent(**fields)


def _reply(
    *, correlation_id: str | None, content: str, ts: str, role: str = "assistant"
) -> MemoryCaptureTurn:
    return capture_turn(
        ts=ts, userId="u1", role=role, content=content, correlationId=correlation_id
    )


def _memory_row(**overrides: Any) -> SessionMemory:
    fields: dict[str, Any] = {
        "userId": "u1",
        "sessionId": "s-1",
        "ts": "2026-07-01T00:00:00+00:00",
        "role": "user",
        "content": "Use app/config.py to add the new setting.",
        "project": "proj-a",
        "tier": "semantic",
        "knowledgeType": "fact",
        "enrichedAt": "2026-07-01T00:00:01+00:00",
    }
    fields.update(overrides)
    return SessionMemory(**fields)


_TOKEN_ATTRIBUTED_REPLY = "I added the field to config.py as requested."
_NOT_ATTRIBUTED_REPLY = (
    "Thanks, I will review the pull request this afternoon and merge if tests pass."
)


class TestOutcomeLabel:
    @pytest.mark.parametrize(
        ("method", "expected"),
        [
            ("token", "attributed"),
            ("ngram", "attributed"),
            ("none", "neutral"),
            ("noContent", "unscored"),
            ("tooShort", "unscored"),
        ],
    )
    def test_known_methods(self, method: str, expected: str) -> None:
        assert worker._outcome_label(method) == expected

    def test_unmapped_method_falls_to_unscored(self) -> None:
        """An unrecognized method is by construction one the detector could not score, so it
        must dilute coverage (unscored), never silently read as a measured "neutral"."""
        assert worker._outcome_label("somethingNew") == "unscored"


class TestAgeBucket:
    _MEMORY_TS = datetime(2026, 1, 1, tzinfo=UTC)

    @pytest.mark.parametrize(
        ("age_days", "expected"),
        [
            (0, "0-1d"),
            (1, "0-1d"),
            (1.5, "1-7d"),
            (7, "1-7d"),
            (7.5, "7-30d"),
            (30, "7-30d"),
            (30.5, "30-90d"),
            (90, "30-90d"),
            (90.5, "90d+"),
        ],
    )
    def test_ceiling_boundaries(self, age_days: float, expected: str) -> None:
        event_ts = (self._MEMORY_TS + timedelta(days=age_days)).isoformat()
        assert worker._age_bucket(event_ts, self._MEMORY_TS.isoformat()) == expected

    def test_uses_event_and_memory_ts_not_wall_clock_now(self) -> None:
        assert (
            worker._age_bucket("2020-01-02T00:00:00+00:00", "2020-01-01T00:00:00+00:00") == "0-1d"
        )

    def test_unknown_on_unparseable_timestamp(self) -> None:
        assert worker._age_bucket("not-a-timestamp", "2026-01-01T00:00:00+00:00") == "unknown"

    def test_unknown_on_negative_age(self) -> None:
        assert (
            worker._age_bucket("2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00")
            == "unknown"
        )


class TestFindAssistantReply:
    async def test_none_when_event_correlation_id_is_none(self, db_session: AsyncSession) -> None:
        event = _event(correlationId=None)
        assert await worker._find_assistant_reply(db_session, event) is None

    async def test_none_on_no_matching_row(self, db_session: AsyncSession) -> None:
        event = _event(correlationId="corr-none")
        db_session.add(
            _reply(
                correlation_id="corr-other", content="not a match", ts="2026-08-01T00:00:01+00:00"
            )
        )
        await db_session.flush()
        assert await worker._find_assistant_reply(db_session, event) is None

    async def test_ignores_user_role_rows(self, db_session: AsyncSession) -> None:
        event = _event(correlationId="corr-1")
        db_session.add(
            _reply(
                correlation_id="corr-1",
                content="the user's own turn",
                ts="2026-08-01T00:00:01+00:00",
                role="user",
            )
        )
        await db_session.flush()
        assert await worker._find_assistant_reply(db_session, event) is None

    async def test_ignores_other_correlation_ids(self, db_session: AsyncSession) -> None:
        event = _event(correlationId="corr-1")
        db_session.add(
            _reply(
                correlation_id="corr-2", content="a different turn", ts="2026-08-01T00:00:01+00:00"
            )
        )
        await db_session.flush()
        assert await worker._find_assistant_reply(db_session, event) is None

    async def test_other_users_reply_cannot_attribute_an_event(
        self, db_session: AsyncSession
    ) -> None:
        foreign = _reply(
            correlation_id="corr-1", content=_TOKEN_ATTRIBUTED_REPLY, ts="2026-08-01T00:00:01+00:00"
        )
        foreign.userId = "u2"
        db_session.add(foreign)
        await db_session.flush()
        assert await worker._find_assistant_reply(db_session, _event()) is None

    async def test_returns_earliest_by_ts(self, db_session: AsyncSession) -> None:
        event = _event(correlationId="corr-1")
        db_session.add_all(
            [
                _reply(
                    correlation_id="corr-1",
                    content="second reply, sent later",
                    ts="2026-08-01T00:00:05+00:00",
                ),
                _reply(
                    correlation_id="corr-1",
                    content="first reply, sent earlier",
                    ts="2026-08-01T00:00:01+00:00",
                ),
            ]
        )
        await db_session.flush()
        assert await worker._find_assistant_reply(db_session, event) == "first reply, sent earlier"


class TestScoreRenderedRows:
    async def test_empty_when_no_rendered_ids(self, db_session: AsyncSession) -> None:
        event = _event(renderedIds=[])
        signals, labels = await worker._score_rendered_rows(
            db_session, event, "some reply text here"
        )
        assert signals == []
        assert labels == []

    async def test_writes_a_signal_for_every_id_including_unresolved(
        self, db_session: AsyncSession
    ) -> None:
        row = _memory_row()
        db_session.add(row)
        await db_session.flush()
        event = _event(userId="u1", renderedIds=[row.id, 999999], project="proj-a")

        signals, labels = await worker._score_rendered_rows(
            db_session, event, _TOKEN_ATTRIBUTED_REPLY
        )

        assert signals == [(row.id, True, "token"), (999999, False, "noContent")]
        assert len(labels) == 7
        assert ("memory", str(row.id), "attributed") in labels
        # 999999 doesn't resolve -> detect_attribution's noContent -> "unscored", not "neutral"
        # because the row was never evaluated at all, so it must not read as a
        # measured non-attribution.
        assert ("memory", "999999", "unscored") in labels
        assert ("project", "proj-a", "attributed") in labels
        assert ("project", "proj-a", "unscored") in labels
        assert ("tier", "semantic", "attributed") in labels
        assert ("knowledgeType", "fact", "attributed") in labels
        assert ("ageBucket", "30-90d", "attributed") in labels

    async def test_scopes_memory_lookup_by_user_id(self, db_session: AsyncSession) -> None:
        other_users_row = _memory_row(userId="u2")
        db_session.add(other_users_row)
        await db_session.flush()
        event = _event(userId="u1", renderedIds=[other_users_row.id])

        signals, labels = await worker._score_rendered_rows(
            db_session, event, _TOKEN_ATTRIBUTED_REPLY
        )

        assert signals == [(other_users_row.id, False, "noContent")]
        assert labels == [
            ("memory", str(other_users_row.id), "unscored"),
            ("project", None, "unscored"),
        ]

    async def test_project_label_carries_event_project_including_none(
        self, db_session: AsyncSession
    ) -> None:
        row = _memory_row()
        db_session.add(row)
        await db_session.flush()
        event = _event(userId="u1", renderedIds=[row.id], project=None)

        _, labels = await worker._score_rendered_rows(db_session, event, _NOT_ATTRIBUTED_REPLY)

        assert ("project", None, "neutral") in labels


class TestScoreEvent:
    async def test_join_miss_no_correlation_id_stamps_signals_at(
        self, db_session: AsyncSession
    ) -> None:
        event = _event(correlationId=None)
        db_session.add(event)
        await db_session.flush()

        await worker._score_event(db_session, event, "2026-08-02T00:00:00+00:00")

        assert event.signalsAt == "2026-08-02T00:00:00+00:00"
        signal_count = await db_session.scalar(
            select(func.count())
            .select_from(MemoryInjectionSignal)
            .where(MemoryInjectionSignal.eventId == event.id)
        )
        assert signal_count == 0
        label_count = await db_session.scalar(select(func.count()).select_from(MemoryLabelStat))
        assert label_count == 0

    async def test_join_miss_no_matching_reply_stamps_signals_at(
        self, db_session: AsyncSession
    ) -> None:
        event = _event(correlationId="corr-lonely")
        db_session.add(event)
        await db_session.flush()

        await worker._score_event(db_session, event, "2026-08-02T00:00:00+00:00")

        assert event.signalsAt == "2026-08-02T00:00:00+00:00"

    async def test_resolved_reply_with_nothing_to_label_skips_record_labels(
        self, db_session: AsyncSession
    ) -> None:
        event = _event(correlationId="corr-1", userId="u1", renderedIds=[])
        db_session.add(event)
        db_session.add(
            _reply(
                correlation_id="corr-1",
                content="Sure, here is the updated function signature and a short explanation.",
                ts="2026-08-01T00:00:01+00:00",
            )
        )
        await db_session.flush()

        await worker._score_event(db_session, event, "2026-08-02T00:00:00+00:00")

        assert event.signalsAt == "2026-08-02T00:00:00+00:00"
        label_count = await db_session.scalar(select(func.count()).select_from(MemoryLabelStat))
        assert label_count == 0

    async def test_attribution_persists_memory_tier_knowledge_type_and_age_bucket_labels(
        self, db_session: AsyncSession
    ) -> None:
        row = _memory_row()
        db_session.add(row)
        await db_session.flush()
        event = _event(correlationId="corr-1", userId="u1", renderedIds=[row.id], project="proj-a")
        db_session.add(event)
        db_session.add(
            _reply(
                correlation_id="corr-1",
                content=_TOKEN_ATTRIBUTED_REPLY,
                ts="2026-08-01T00:00:01+00:00",
            )
        )
        await db_session.flush()

        await worker._score_event(db_session, event, "2026-08-02T00:00:00+00:00")

        memory_label = await db_session.get(
            MemoryLabelStat, ("memory", str(row.id), "u1", "attributed")
        )
        assert memory_label is not None
        assert memory_label.lastSeenAt == "2026-08-02T00:00:00+00:00"
        signal = await db_session.scalar(
            select(MemoryInjectionSignal).where(MemoryInjectionSignal.eventId == event.id)
        )
        assert signal is not None
        assert (signal.memoryId, signal.attributed, signal.method) == (row.id, True, "token")


class TestSelectUnscoredAndWriteSignals:
    async def test_select_unscored_orders_by_ts_and_respects_limit(
        self, db_session: AsyncSession
    ) -> None:
        db_session.add_all(
            [
                _event(correlationId=None, ts="2026-08-03T00:00:00+00:00"),
                _event(correlationId=None, ts="2026-08-01T00:00:00+00:00"),
                _event(correlationId=None, ts="2026-08-02T00:00:00+00:00"),
            ]
        )
        await db_session.flush()

        events = await select_unscored(db_session, limit=2)

        assert [e.ts for e in events] == ["2026-08-01T00:00:00+00:00", "2026-08-02T00:00:00+00:00"]

    async def test_select_unscored_excludes_already_scored_events(
        self, db_session: AsyncSession
    ) -> None:
        scored = _event(correlationId=None, ts="2026-08-01T00:00:00+00:00")
        unscored = _event(correlationId=None, ts="2026-08-02T00:00:00+00:00")
        db_session.add_all([scored, unscored])
        await db_session.flush()
        await write_signals(db_session, scored, signals_at="2026-08-01T01:00:00+00:00")

        events = await select_unscored(db_session, limit=10)

        assert [e.id for e in events] == [unscored.id]

    async def test_ties_on_ts_break_deterministically_by_id(self, db_session: AsyncSession) -> None:
        """Three rows share the identical ts -- with no (ts, id) tie-break the DB is
        free to return them in any order, which would make "the row immediately
        behind the head" (the outcome scorer's degrade-and-retry path) a different
        row on every call. Insert out of id order so a plain ts sort couldn't
        accidentally pass by coincidence of insertion order."""
        same_ts = "2026-08-01T00:00:00+00:00"
        third = _event(correlationId=None, ts=same_ts)
        first = _event(correlationId=None, ts=same_ts)
        second = _event(correlationId=None, ts=same_ts)
        db_session.add(third)
        await db_session.flush()
        db_session.add(first)
        await db_session.flush()
        db_session.add(second)
        await db_session.flush()
        expected_order = sorted([third.id, first.id, second.id])

        first_call = [e.id for e in await select_unscored(db_session, limit=10)]
        second_call = [e.id for e in await select_unscored(db_session, limit=10)]

        assert first_call == expected_order
        assert second_call == expected_order

    async def test_offset_skips_the_leading_rows_of_the_deterministic_order(
        self, db_session: AsyncSession
    ) -> None:
        db_session.add_all(
            [
                _event(correlationId=None, ts="2026-08-01T00:00:00+00:00"),
                _event(correlationId=None, ts="2026-08-01T00:00:01+00:00"),
                _event(correlationId=None, ts="2026-08-01T00:00:02+00:00"),
            ]
        )
        await db_session.flush()

        events = await select_unscored(db_session, limit=1, offset=1)

        assert [e.ts for e in events] == ["2026-08-01T00:00:01+00:00"]

    async def test_offset_past_the_end_returns_nothing(self, db_session: AsyncSession) -> None:
        db_session.add(_event(correlationId=None, ts="2026-08-01T00:00:00+00:00"))
        await db_session.flush()

        assert await select_unscored(db_session, limit=10, offset=5) == []

    async def test_write_signals_stamps_signals_at_with_no_signals(
        self, db_session: AsyncSession
    ) -> None:
        event = _event(correlationId=None)
        db_session.add(event)
        await db_session.flush()

        await write_signals(db_session, event, signals_at="2026-08-02T00:00:00+00:00")

        assert event.signalsAt == "2026-08-02T00:00:00+00:00"
        signal_count = await db_session.scalar(
            select(func.count())
            .select_from(MemoryInjectionSignal)
            .where(MemoryInjectionSignal.eventId == event.id)
        )
        assert signal_count == 0

    async def test_write_signals_persists_every_signal_row_with_its_own_method(
        self, db_session: AsyncSession
    ) -> None:
        event = _event(correlationId=None)
        db_session.add(event)
        await db_session.flush()

        await write_signals(
            db_session,
            event,
            signals_at="2026-08-02T00:00:00+00:00",
            signals=[(101, True, "token"), (102, False, "ngram"), (103, False, "noContent")],
        )

        rows = (
            await db_session.scalars(
                select(MemoryInjectionSignal)
                .where(MemoryInjectionSignal.eventId == event.id)
                .order_by(MemoryInjectionSignal.memoryId)
            )
        ).all()
        assert [(r.memoryId, r.attributed, r.method) for r in rows] == [
            (101, True, "token"),
            (102, False, "ngram"),
            (103, False, "noContent"),
        ]


class TestProcessBatch:
    async def test_returns_scored_ids_and_commits(self, db_engine) -> None:
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                [
                    _event(correlationId=None, ts="2026-08-01T00:00:00+00:00"),
                    _event(correlationId=None, ts="2026-08-01T00:00:01+00:00"),
                ]
            )
            await session.commit()

        scored_ids = await worker._process_batch(get_memory_sessionmaker(), limit=10)
        assert len(scored_ids) == 2

        async with get_memory_sessionmaker()() as session:
            events = (await session.scalars(select(MemoryInjectionEvent))).all()
            assert all(e.signalsAt is not None for e in events)
            assert {e.id for e in events} == set(scored_ids)

    async def test_shares_one_scored_at_across_the_whole_batch(self, db_engine) -> None:
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                [
                    _event(correlationId=None, ts="2026-08-01T00:00:00+00:00"),
                    _event(correlationId=None, ts="2026-08-01T00:00:01+00:00"),
                ]
            )
            await session.commit()

        await worker._process_batch(get_memory_sessionmaker(), limit=10)

        async with get_memory_sessionmaker()() as session:
            events = (await session.scalars(select(MemoryInjectionEvent))).all()
            assert len({e.signalsAt for e in events}) == 1

    async def test_offset_skips_the_leading_rows_of_the_deterministic_order(
        self, db_engine
    ) -> None:
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                [
                    _event(correlationId=None, ts="2026-08-01T00:00:00+00:00"),
                    _event(correlationId=None, ts="2026-08-01T00:00:01+00:00"),
                    _event(correlationId=None, ts="2026-08-01T00:00:02+00:00"),
                ]
            )
            await session.commit()

        scored_ids = await worker._process_batch(get_memory_sessionmaker(), limit=1, offset=1)

        async with get_memory_sessionmaker()() as session:
            events = {
                e.ts: e.signalsAt
                for e in (await session.scalars(select(MemoryInjectionEvent))).all()
            }
        assert len(scored_ids) == 1
        assert events["2026-08-01T00:00:00+00:00"] is None
        assert events["2026-08-01T00:00:01+00:00"] is not None
        assert events["2026-08-01T00:00:02+00:00"] is None

    async def test_returns_none_committed_on_failure_and_raises_batch_scoring_error(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with get_memory_sessionmaker()() as session:
            poison = _event(correlationId=None, ts="2026-08-01T00:00:00+00:00")
            session.add(poison)
            await session.commit()
            poison_id = poison.id

        monkeypatch.setattr(worker, "_score_event", _poison({poison_id}))

        with pytest.raises(worker._BatchScoringError) as exc_info:
            await worker._process_batch(get_memory_sessionmaker(), limit=10)
        assert exc_info.value.event_ids == [poison_id]

        async with get_memory_sessionmaker()() as session:
            event = (await session.scalars(select(MemoryInjectionEvent))).one()
            assert event.signalsAt is None


@pytest.mark.parametrize("flush_now", [True, False], ids=["flush", "commit"])
async def test_real_transaction_failure_preserves_selected_ids_and_retry_progress(
    db_engine, monkeypatch: pytest.MonkeyPatch, flush_now: bool
):
    async with get_memory_sessionmaker()() as session:
        head = _event(correlationId=None)
        session.add(head)
        await session.commit()
        head_id = head.id

    async def fail_transaction(session, event, scored_at):
        event.userId = None
        if flush_now:
            await session.flush()

    with monkeypatch.context() as failing:
        failing.setattr(worker, "_score_event", fail_transaction)
        with pytest.raises(worker._BatchScoringError) as caught:
            await worker._process_batch(get_memory_sessionmaker(), limit=1)
        assert caught.value.event_ids == [head_id]
        assert isinstance(caught.value.__cause__, IntegrityError)
        assert caught.value.stage == ("score" if flush_now else "commit")
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryInjectionEvent, head_id)
        assert row is not None and row.userId == "u1" and row.signalsAt is None
    assert await worker.run_memory_injection_signal_scan() == 1
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryInjectionEvent, head_id)
        assert row is not None and row.signalsAt is not None


async def test_resolved_head_shared_label_outage_is_not_corroborated_by_join_misses(
    db_engine, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "10")
    reset_settings_caches()
    async with get_memory_sessionmaker()() as session:
        head = _event(ts="2026-08-01T00:00:00+00:00")
        neighbors = [_event(correlationId=None, ts=f"2026-08-01T00:00:0{i}+00:00") for i in (1, 2)]
        session.add_all(
            [
                head,
                *neighbors,
                _reply(
                    correlation_id="corr-1",
                    content=_NOT_ATTRIBUTED_REPLY,
                    ts="2026-08-01T00:00:00+00:00",
                ),
            ]
        )
        await session.commit()
        head_id = head.id

    async def shared_label_outage(*args, **kwargs):
        raise RuntimeError("label store unavailable")

    with monkeypatch.context() as failing:
        failing.setattr(worker, "record_labels", shared_label_outage)
        assert await worker.run_memory_injection_signal_scan() == 1
        assert await worker.run_memory_injection_signal_scan() == 1
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryInjectionEvent, head_id)
        assert row is not None and row.signalsAt is None
    assert await worker.run_memory_injection_signal_scan() == 1


async def test_permanent_label_poison_requires_successful_label_stage_in_both_ticks(
    db_engine, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "10")
    reset_settings_caches()
    async with get_memory_sessionmaker()() as session:
        memory = _memory_row(content="Ordinary retained memory without a path identifier.")
        session.add(memory)
        await session.flush()
        rows = [
            _event(
                ts=f"2026-08-01T00:00:0{i}+00:00",
                project="poison" if i == 0 else "healthy",
                correlationId=f"reply-{i}",
                renderedIds=[memory.id],
            )
            for i in range(3)
        ]
        session.add_all(
            [
                *rows,
                *[
                    _reply(
                        correlation_id=f"reply-{i}",
                        content=_NOT_ATTRIBUTED_REPLY,
                        ts=f"2026-08-01T00:00:0{i}+00:00",
                    )
                    for i in range(3)
                ],
            ]
        )
        await session.commit()
        head_id = rows[0].id
    real_labels = worker.record_labels

    async def selective_poison(session, *, user_id, seen_at, labels):
        if ("project", "poison", "neutral") in labels:
            raise ValueError("permanent row-specific label poison")
        return await real_labels(session, user_id=user_id, seen_at=seen_at, labels=labels)

    monkeypatch.setattr(worker, "record_labels", selective_poison)
    assert await worker.run_memory_injection_signal_scan() == 1
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryInjectionEvent, head_id)
        assert row is not None and row.signalsAt is None
    assert await worker.run_memory_injection_signal_scan() == 1
    async with get_memory_sessionmaker()() as session:
        assert all(
            row.signalsAt is not None
            for row in (await session.scalars(select(MemoryInjectionEvent))).all()
        )
    assert head_id not in worker._isolated_failure_ticks


class TestRunMemoryInjectionSignalScan:
    async def test_idempotent_second_tick_rescores_nothing(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "10")
        monkeypatch.setenv("PERIODIC_PRUNE_MAX_BATCHES_PER_TICK", "5")
        reset_settings_caches()
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                _event(correlationId=None, ts=f"2026-08-01T00:00:{i:02d}+00:00") for i in range(3)
            )
            await session.commit()

        first_total = await worker.run_memory_injection_signal_scan()
        assert first_total == 3

        async with get_memory_sessionmaker()() as session:
            stamps_after_first = {
                e.id: e.signalsAt
                for e in (await session.scalars(select(MemoryInjectionEvent))).all()
            }

        second_total = await worker.run_memory_injection_signal_scan()
        assert second_total == 0

        async with get_memory_sessionmaker()() as session:
            stamps_after_second = {
                e.id: e.signalsAt
                for e in (await session.scalars(select(MemoryInjectionEvent))).all()
            }
        assert stamps_after_second == stamps_after_first
        reset_settings_caches()

    async def test_skips_when_advisory_lock_not_acquired(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "10")
        monkeypatch.setenv("PERIODIC_PRUNE_MAX_BATCHES_PER_TICK", "5")
        reset_settings_caches()
        async with get_memory_sessionmaker()() as session:
            session.add(_event(correlationId=None))
            await session.commit()

        @contextlib.asynccontextmanager
        async def _not_acquired(_key: int):
            yield False

        monkeypatch.setattr(worker, "try_advisory_lock", _not_acquired)

        total = await worker.run_memory_injection_signal_scan()

        assert total == 0
        async with get_memory_sessionmaker()() as session:
            event = (await session.scalars(select(MemoryInjectionEvent))).one()
            assert event.signalsAt is None
        reset_settings_caches()

    async def test_touches_heartbeat_once_per_completed_batch(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "2")
        monkeypatch.setenv("PERIODIC_PRUNE_MAX_BATCHES_PER_TICK", "3")
        reset_settings_caches()
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                _event(correlationId=None, ts=f"2026-08-01T00:00:{i:02d}+00:00") for i in range(4)
            )
            await session.commit()

        hb = periodic._heartbeat(worker._LABEL)
        hb["lastTickAt"] = hb["updatedAt"] = _STALE_HEARTBEAT_AT

        await worker.run_memory_injection_signal_scan()

        assert hb["lastTickAt"] > _STALE_HEARTBEAT_AT
        reset_settings_caches()

    async def test_bounded_by_the_batch_cap(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "3")
        monkeypatch.setenv("PERIODIC_PRUNE_MAX_BATCHES_PER_TICK", "2")
        reset_settings_caches()
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                _event(correlationId=None, ts=f"2026-08-01T00:{i:02d}:00+00:00") for i in range(20)
            )
            await session.commit()

        first_total = await worker.run_memory_injection_signal_scan()
        assert first_total == 6

        async with get_memory_sessionmaker()() as session:
            remaining = await session.scalar(
                select(func.count())
                .select_from(MemoryInjectionEvent)
                .where(MemoryInjectionEvent.signalsAt.is_(None))
            )
        assert remaining == 14

        second_total = await worker.run_memory_injection_signal_scan()
        assert second_total == 6
        reset_settings_caches()


class TestEffectiveInjectionSignalBatchSize:
    async def test_reads_fresh_per_call_admin_override_beats_env_with_no_redeploy(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "250")
        reset_settings_caches()
        assert worker.effective_injection_signal_batch_size() == 250

        await set_knobs({"memoryInjectionSignalBatchSize": 42})

        assert worker.effective_injection_signal_batch_size() == 42
        reset_settings_caches()

    async def test_clamps_an_out_of_range_admin_value(self, db_engine) -> None:
        reset_settings_caches()

        await set_knobs({"memoryInjectionSignalBatchSize": 999_999})

        assert worker.effective_injection_signal_batch_size() == 5000
        reset_settings_caches()


class TestDrainOneBatch:
    async def test_seeds_the_adaptive_size_from_the_ceiling_on_first_use(self, db_engine) -> None:
        assert worker._adaptive_batch_size is None
        async with get_memory_sessionmaker()() as session:
            session.add(_event(correlationId=None))
            await session.commit()

        result = await worker._drain_one_batch(get_memory_sessionmaker(), ceiling=50)

        assert result == worker._DrainResult(scored=1, hit_floor=False, drained=True)
        assert worker._adaptive_batch_size == 50

    async def test_a_lowered_ceiling_clamps_the_adaptive_size_down_immediately(
        self, db_engine
    ) -> None:
        worker._adaptive_batch_size = 500  # simulates a prior tick's regrown value
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                _event(correlationId=None, ts=f"2026-08-01T00:00:{i:02d}+00:00") for i in range(10)
            )
            await session.commit()

        result = await worker._drain_one_batch(get_memory_sessionmaker(), ceiling=4)

        assert result == worker._DrainResult(scored=4, hit_floor=False, drained=False)
        assert worker._adaptive_batch_size == 4

    async def test_a_failing_batch_halves_and_a_smaller_window_avoiding_the_bad_row_succeeds(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with get_memory_sessionmaker()() as session:
            events = [
                _event(correlationId=None, ts=f"2026-08-01T00:00:{i:02d}+00:00") for i in range(4)
            ]
            session.add_all(events)
            await session.commit()
            poison_id = events[2].id  # third in order -- excluded once size halves 4 -> 2

        monkeypatch.setattr(worker, "_score_event", _poison({poison_id}))

        result = await worker._drain_one_batch(get_memory_sessionmaker(), ceiling=4)

        assert result == worker._DrainResult(scored=2, hit_floor=False, drained=False)
        assert worker._adaptive_batch_size == 2
        assert worker._consecutive_clean_batches == 0
        async with get_memory_sessionmaker()() as session:
            rows = {
                e.ts: e.signalsAt
                for e in (await session.scalars(select(MemoryInjectionEvent))).all()
            }
        assert rows["2026-08-01T00:00:00+00:00"] is not None
        assert rows["2026-08-01T00:00:01+00:00"] is not None
        assert rows["2026-08-01T00:00:02+00:00"] is None  # the poisoned row, untouched
        assert rows["2026-08-01T00:00:03+00:00"] is None  # never reached within this call

    async def test_regrows_after_a_clean_streak(self, db_engine) -> None:
        worker._adaptive_batch_size = 2
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                _event(correlationId=None, ts=f"2026-08-01T00:00:{i:02d}+00:00") for i in range(10)
            )
            await session.commit()

        sm = get_memory_sessionmaker()
        for _ in range(worker._CLEAN_STREAK_TO_REGROW - 1):
            await worker._drain_one_batch(sm, ceiling=100)
            assert worker._adaptive_batch_size == 2  # not yet a full streak

        await worker._drain_one_batch(sm, ceiling=100)

        assert worker._adaptive_batch_size == 4  # doubled
        assert worker._consecutive_clean_batches == 0

    async def test_regrowth_never_exceeds_the_ceiling(self, db_engine) -> None:
        worker._adaptive_batch_size = 3
        async with get_memory_sessionmaker()() as session:
            session.add_all(
                _event(correlationId=None, ts=f"2026-08-01T00:00:{i:02d}+00:00") for i in range(20)
            )
            await session.commit()

        sm = get_memory_sessionmaker()
        for _ in range(worker._CLEAN_STREAK_TO_REGROW):
            await worker._drain_one_batch(sm, ceiling=4)

        assert worker._adaptive_batch_size == 4  # 3 * 2 = 6, capped at the ceiling


class TestQuarantineRequiresBothSignals:
    """Row quarantine (memory/observability/injection_signal_worker.py) is gated on
    TWO independent signals -- (1) the same event id fails alone across 2+ distinct
    ticks, AND (2) the row immediately behind it scores cleanly in that same tick --
    specifically so a transient DB outage (which would fail BOTH the head and its
    neighbor) can never stamp a healthy row. Each test below holds exactly one signal
    and proves quarantine does NOT fire; the final test holds both and proves it does.
    """

    async def test_signal_2_alone_one_isolated_tick_with_a_healthy_neighbor_does_not_quarantine(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "10")
        monkeypatch.setenv("PERIODIC_PRUNE_MAX_BATCHES_PER_TICK", "5")
        reset_settings_caches()
        async with get_memory_sessionmaker()() as session:
            poison = _event(correlationId=None, ts="2026-08-01T00:00:00+00:00")
            neighbor = _event(correlationId=None, ts="2026-08-01T00:00:01+00:00")
            session.add_all([poison, neighbor])
            await session.commit()
            poison_id, neighbor_id = poison.id, neighbor.id

        monkeypatch.setattr(worker, "_score_event", _poison({poison_id}))

        total = await worker.run_memory_injection_signal_scan()

        assert total == 1  # the neighbor scores -- signal 2 holds, signal 1 does not yet
        assert worker._isolated_failure_ticks == {poison_id: 1}
        async with get_memory_sessionmaker()() as session:
            events = {
                e.id: e.signalsAt
                for e in (await session.scalars(select(MemoryInjectionEvent))).all()
            }
        assert events[poison_id] is None
        assert events[neighbor_id] is not None
        reset_settings_caches()

    async def test_signal_1_alone_two_isolated_ticks_with_a_failing_neighbor_never_quarantines(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "10")
        monkeypatch.setenv("PERIODIC_PRUNE_MAX_BATCHES_PER_TICK", "5")
        reset_settings_caches()
        async with get_memory_sessionmaker()() as session:
            poison = _event(correlationId=None, ts="2026-08-01T00:00:00+00:00")
            also_poison = _event(correlationId=None, ts="2026-08-01T00:00:01+00:00")
            session.add_all([poison, also_poison])
            await session.commit()
            poison_id, also_poison_id = poison.id, also_poison.id

        monkeypatch.setattr(worker, "_score_event", _poison({poison_id, also_poison_id}))

        first_total = await worker.run_memory_injection_signal_scan()
        second_total = await worker.run_memory_injection_signal_scan()

        assert first_total == 0
        assert second_total == 0
        assert worker._isolated_failure_ticks[poison_id] == 2  # signal 1 holds...
        async with get_memory_sessionmaker()() as session:
            events = (await session.scalars(select(MemoryInjectionEvent))).all()
        # ...but signal 2 never does (the neighbor is ALSO always-failing), so neither
        # row is ever quarantined -- proving a systemic (both-rows-fail) condition can
        # never be mistaken for a row-specific one.
        assert all(e.signalsAt is None for e in events)
        reset_settings_caches()

    async def test_both_signals_quarantines_and_makes_progress_past_the_permanently_failing_event(
        self, db_engine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Under the OLD logic (a shared per-batch commit with no per-event handling
        and no select_unscored offset), this poisoned head would wedge the entire
        worker forever: the batch's one shared commit fails, nothing persists, and
        every later tick's select_unscored (ts ASC, no offset) re-picks the identical
        head -- silent zero progress, since the heartbeat is stamped regardless. The
        new logic makes progress past it on tick 1 and resolves it entirely by tick 2.
        """
        monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "10")
        monkeypatch.setenv("PERIODIC_PRUNE_MAX_BATCHES_PER_TICK", "5")
        reset_settings_caches()
        async with get_memory_sessionmaker()() as session:
            poison = _event(correlationId=None, ts="2026-08-01T00:00:00+00:00")
            second = _event(correlationId=None, ts="2026-08-01T00:00:01+00:00")
            third = _event(correlationId=None, ts="2026-08-01T00:00:02+00:00")
            session.add_all([poison, second, third])
            await session.commit()
            poison_id, second_id, third_id = poison.id, second.id, third.id

        monkeypatch.setattr(worker, "_score_event", _poison({poison_id}))

        first_total = await worker.run_memory_injection_signal_scan()
        assert first_total == 1  # `second` scores via the neighbor probe -- real progress
        assert worker._isolated_failure_ticks == {poison_id: 1}

        second_total = await worker.run_memory_injection_signal_scan()
        assert second_total == 1  # `third` scores via the neighbor probe

        async with get_memory_sessionmaker()() as session:
            events = {
                e.id: e.signalsAt
                for e in (await session.scalars(select(MemoryInjectionEvent))).all()
            }
        # All three are resolved: second and third via ordinary scoring, poison via
        # quarantine once both signals finally agreed on tick 2.
        assert events[second_id] is not None
        assert events[third_id] is not None
        assert events[poison_id] is not None
        assert poison_id not in worker._isolated_failure_ticks  # cleared on quarantine
        reset_settings_caches()
