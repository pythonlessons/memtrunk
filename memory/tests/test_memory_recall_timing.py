"""Tests for per-stage recall latency decomposition (memtrunk_memory/shared/recall_timing.py)
and its surface in metrics.py's tenant-keyed ring buffer.

The load-bearing test in here is the fail-open one: recall is awaited inline on the
proxy hot path under a deadline, so a broken recorder must degrade to "no
timings" and never to "no recall". Everything else — populated fields, the
concurrent-leg oversum, no added DB round trip — protects the numbers' MEANING.

Same provider="fake" isolation as the other recall tests: nothing here touches real
fastembed or a live embedder sidecar.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.observability import recall_metrics as memory_metrics
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared import recall_timing
from memtrunk_memory.clients.embedder_client import get_embedder, reset_models_for_testing
from memtrunk_memory.retrieval.recall import recall
from memtrunk_memory.shared.recall_timing import (
    GATHER_WALL,
    STAGES,
    TOTAL,
    RecallStageTimings,
    collect_stages,
    mark_degraded,
    stage,
)


@pytest.fixture(autouse=True)
def _isolate_memory_module_state(monkeypatch):
    """provider=fake for embedder/reranker, lazy singletons reset around every test —
    mirrors the same-named fixture in the other recall tests."""
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    memory_metrics.reset_for_testing()
    yield
    reset_models_for_testing()
    reset_settings_caches()


async def _seed(db_session, count: int) -> list[int]:
    """*count* rows matching "postgres storage" both lexically and densely, so every
    leg of the pipeline has something to do."""
    embedder = get_embedder()
    rows = []
    for i in range(count):
        content = f"postgres storage note number {i}"
        rows.append(
            {
                "sessionContentId": i + 1,
                "userId": "u1",
                "sessionId": f"s{i}",
                "ts": f"2026-07-11T00:{i:02d}:00.000Z",
                "role": "user",
                "content": content,
                "embedding": embedder.embed_documents([content])[0],
                "importance": None,
                "concepts": None,
                "enrichedAt": "2026-07-11T00:00:00.000Z",
            }
        )
    ids = await insert_memories(db_session, rows)
    await db_session.commit()
    return ids


# --- the collector, in isolation --------------------------------------------------


class TestStageCollector:
    def test_stage_is_a_noop_without_an_active_collector(self):
        with stage("lexical"):
            pass  # nothing to assert but "did not raise" — the production default path

    def test_collect_stages_records_the_stages_inside_it(self):
        with collect_stages() as timings:
            with stage("lexical"):
                pass
            with stage("rerank"):
                pass
        assert set(timings.durations) == {"lexical", "rerank"}
        assert all(ms >= 0.0 for ms in timings.durations.values())

    def test_repeated_entry_accumulates_rather_than_overwrites(self):
        timings = RecallStageTimings()
        timings.add("dense_chunk", 5.0)
        timings.add("dense_chunk", 7.5)
        assert timings.durations["dense_chunk"] == 12.5

    def test_a_nested_collector_is_the_same_object_so_a_caller_reads_the_inner_split(self):
        """The seam the eval harness uses: it opens a collector around recall(), recall()
        opens its own, and both see one object."""
        with collect_stages() as outer:
            with collect_stages() as inner:
                with stage("fusion"):
                    pass
            assert inner is outer
        assert "fusion" in outer.durations

    def test_the_contextvar_is_reset_so_a_later_stage_call_is_inert_again(self):
        with collect_stages() as timings:
            pass
        with stage("lexical"):
            pass
        assert timings.durations == {}

    def test_as_row_always_carries_every_stage_plus_both_flags(self):
        row = RecallStageTimings().as_row()
        assert set(row) == {f"{name}_ms" for name in STAGES} | {"dense_skipped", "rerank_failed"}
        assert all(row[f"{name}_ms"] == 0.0 for name in STAGES)
        assert row["dense_skipped"] is False
        assert row["rerank_failed"] is False

    def test_mark_degraded_is_sticky_and_independent_per_flag(self):
        with collect_stages() as timings:
            mark_degraded(dense_skipped=True)
            mark_degraded(rerank_failed=True)
            mark_degraded()  # a later clean call must not clear either
        assert timings.as_row()["dense_skipped"] is True
        assert timings.as_row()["rerank_failed"] is True

    def test_mark_degraded_without_a_collector_is_inert(self):
        mark_degraded(rerank_failed=True)  # must not raise

    def test_stage_records_the_partial_cost_then_reraises_the_blocks_own_error(self):
        """The rerank stage depends on this: it fails open, and the time burnt before
        the failure is real cost that must still land in the split."""
        with collect_stages() as timings:
            with pytest.raises(ValueError, match="boom"):
                with stage("rerank"):
                    raise ValueError("boom")
        assert "rerank" in timings.durations

    async def test_concurrent_legs_oversum_the_gather_wall(self, monkeypatch):
        """The semantics every consumer of these numbers has to know: a leg's figure is
        elapsed-IN-FLIGHT, so two 30 ms legs run concurrently sum to ~60 ms inside a
        ~30 ms gather. Only GATHER_WALL is additive with the sequential stages."""
        clock = 0.0
        monkeypatch.setattr(recall_timing, "time", SimpleNamespace(perf_counter=lambda: clock))
        release = asyncio.Event()

        async def _leg(name: str) -> None:
            with stage(name):
                await release.wait()

        with collect_stages() as timings:
            with stage(GATHER_WALL):
                legs = asyncio.gather(_leg("lexical"), _leg("dense_parent"))
                await asyncio.sleep(0)
                clock += 0.03
                release.set()
                await legs

        assert timings.durations["lexical"] + timings.durations["dense_parent"] == pytest.approx(60)
        assert timings.durations[GATHER_WALL] == pytest.approx(30)

    async def test_a_gathered_leg_records_into_the_collector_set_by_its_parent(self):
        """asyncio.gather copies the context per task, so a leg can only reach the
        parent's collector because the contextvar holds a MUTABLE object — a `set()`
        inside the task would not propagate out."""

        async def _leg() -> None:
            with stage("lexical"):
                await asyncio.sleep(0)

        with collect_stages() as timings:
            await asyncio.gather(_leg())
        assert "lexical" in timings.durations


# --- fail-open: instrumentation may never break recall ----------------------------


class TestInstrumentationCannotBreakRecall:
    async def test_a_raising_recorder_does_not_stop_recall_returning_rows(
        self, db_session, monkeypatch
    ):
        """The whole contract in one test. A recorder that raises on every call must
        cost the timings and nothing else — recall still returns its rows."""
        await _seed(db_session, 5)

        class _Exploding(RecallStageTimings):
            def add(self, stage_name: str, duration_ms: float) -> None:
                raise RuntimeError("recorder exploded")

            def as_row(self) -> dict[str, Any]:
                raise RuntimeError("recorder exploded")

        monkeypatch.setattr(recall_timing, "RecallStageTimings", _Exploding)

        rows = await recall(get_memory_sessionmaker(), user_id="u1", query="postgres storage")

        assert rows, "recall must still return rows when the recorder is broken"
        assert memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]["count"] == 0

    async def test_a_raising_record_recall_stages_does_not_stop_recall(
        self, db_session, monkeypatch
    ):
        await _seed(db_session, 5)

        def _boom(**_kwargs: Any) -> None:
            raise RuntimeError("metrics exploded")

        monkeypatch.setattr(recall_mod.memory_metrics, "record_recall_stages", _boom)

        assert await recall(get_memory_sessionmaker(), user_id="u1", query="postgres storage")

    async def test_record_recall_stages_swallows_a_broken_timings_object(self):
        """metrics.py's own boundary, independent of recall(): the buffer stays empty
        rather than propagating."""

        class _NoRow:
            dense_skipped = False
            rerank_failed = False

            def as_row(self) -> dict[str, Any]:
                raise RuntimeError("nope")

        memory_metrics.record_recall_stages(user_id="u1", timings=_NoRow())  # type: ignore[arg-type]

        assert memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]["count"] == 0

    async def test_record_recall_stages_survives_a_none_timings(self):
        memory_metrics.record_recall_stages(user_id="u1", timings=None)  # type: ignore[arg-type]
        assert memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]["count"] == 0


# --- through the real pipeline ----------------------------------------------------


class TestRecallPopulatesTheStages:
    async def test_every_stage_that_ran_is_timed_and_the_totals_are_consistent(self, db_session):
        await _seed(db_session, 20)

        with collect_stages() as timings:
            rows = await recall(
                get_memory_sessionmaker(),
                user_id="u1",
                query="postgres storage",
                now="2026-07-12T12:00:00.000Z",
            )

        assert rows
        row = timings.as_row()
        # The stages a default-config recall must always walk.
        for name in ("query_embed", "lexical", "dense_parent", "concept", "fetch_memories"):
            assert row[f"{name}_ms"] > 0.0, name
        assert row[f"{GATHER_WALL}_ms"] > 0.0
        assert row[f"{TOTAL}_ms"] >= row[f"{GATHER_WALL}_ms"]
        # Only gather_wall is additive with the sequential tail; the identity must
        # close inside the total, with the legs excluded.
        accounted = row[f"{GATHER_WALL}_ms"] + sum(
            row[f"{name}_ms"] for name in recall_timing.SEQUENTIAL_STAGES
        )
        assert accounted <= row[f"{TOTAL}_ms"] + 1.0
        assert row["dense_skipped"] is False
        assert row["rerank_failed"] is False

    async def test_stages_off_by_default_read_as_zero_not_missing(self, db_session):
        """dense_chunk (chunking off) and reselect_embeddings (MMR/complementarity off)
        contribute 0 ms, and 0.0 is their honest contribution — a results file must not
        need per-row key checks."""
        await _seed(db_session, 5)

        with collect_stages() as timings:
            await recall(get_memory_sessionmaker(), user_id="u1", query="postgres storage")

        row = timings.as_row()
        assert row["dense_chunk_ms"] == 0.0
        assert row["reselect_embeddings_ms"] == 0.0

    async def test_a_failed_rerank_is_flagged_and_still_timed(self, db_session, monkeypatch):
        """The _MAX_DOCS_PER_RERANK 422 shape: recall fails open to unranked fused
        order with only a warn, so an eval arm needs the flag to know it is invalid."""
        await _seed(db_session, 5)

        def _boom(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("422 too many documents")

        monkeypatch.setattr(recall_mod, "rerank_rows", _boom)

        with collect_stages() as timings:
            rows = await recall(get_memory_sessionmaker(), user_id="u1", query="postgres storage")

        assert rows, "rerank failure must stay fail-open"
        row = timings.as_row()
        assert row["rerank_failed"] is True
        assert row["rerank_ms"] > 0.0

    async def test_a_skipped_dense_stream_is_flagged(self, db_session, monkeypatch):
        """A dark embedder sidecar silently produces a lexical-only run that looks
        successful — the flag is what makes it visible per question."""
        await _seed(db_session, 5)
        monkeypatch.setattr(recall_mod, "get_embedder", lambda: None)
        monkeypatch.setattr(recall_mod, "current_embedder_model", lambda: None)

        with collect_stages() as timings:
            await recall(get_memory_sessionmaker(), user_id="u1", query="postgres storage")

        row = timings.as_row()
        assert row["dense_skipped"] is True
        assert row["query_embed_ms"] == 0.0
        assert row["dense_parent_ms"] == 0.0

    async def test_the_timings_add_no_db_round_trip(self, db_session, monkeypatch):
        """Instrumentation may not add DB work. Count executed statements with
        and without a collector open — the totals must match exactly."""
        await _seed(db_session, 20)

        def _counting_sessionmaker() -> tuple[Any, list[str]]:
            statements: list[str] = []
            real_sm = get_memory_sessionmaker()

            class _Wrapper:
                def __call__(self, *args: Any, **kwargs: Any) -> Any:
                    session = real_sm(*args, **kwargs)
                    real_execute = session.execute

                    async def _execute(statement: Any, *a: Any, **kw: Any) -> Any:
                        statements.append(str(statement)[:40])
                        return await real_execute(statement, *a, **kw)

                    session.execute = _execute  # type: ignore[method-assign]
                    return session

            return _Wrapper(), statements

        sm_a, without = _counting_sessionmaker()
        await recall(sm_a, user_id="u1", query="postgres storage")

        sm_b, with_collector = _counting_sessionmaker()
        with collect_stages():
            await recall(sm_b, user_id="u1", query="postgres storage")

        assert without, "non-vacuous: the baseline recall really did query"
        assert len(with_collector) == len(without)


# --- the metrics surface ----------------------------------------------------------


class TestStageMetricsBuffer:
    def _record(self, user_id: str, *, rerank_ms: float) -> None:
        timings = RecallStageTimings()
        timings.add(TOTAL, rerank_ms + 10.0)
        timings.add(GATHER_WALL, 6.0)
        timings.add("lexical", 4.0)
        timings.add("dense_parent", 5.0)
        timings.add("rerank", rerank_ms)
        memory_metrics.record_recall_stages(user_id=user_id, timings=timings)

    def test_stage_splits_are_per_tenant(self):
        self._record("u1", rerank_ms=100.0)
        self._record("u2", rerank_ms=900.0)
        mine = memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]
        theirs = memory_metrics.recall_metrics_snapshot(user_id="u2")["recallStages"]
        assert mine["count"] == theirs["count"] == 1
        assert mine["p50MsByStage"]["rerankMs"] == 100.0
        assert theirs["p50MsByStage"]["rerankMs"] == 900.0

    def test_snapshot_reports_a_p50_per_stage_in_camel_case(self):
        for ms in (10.0, 200.0, 3000.0):
            self._record("u1", rerank_ms=ms)
        snap = memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]
        assert snap["count"] == 3
        assert snap["p50MsByStage"]["rerankMs"] == 200.0
        assert snap["p50MsByStage"]["gatherWallMs"] == 6.0
        assert snap["p50MsByStage"]["fetchMemoriesMs"] == 0.0
        assert set(snap["p50MsByStage"]) == set(memory_metrics._STAGE_KEYS)

    def test_degradation_flags_are_counted_so_a_mixed_buffer_is_readable(self):
        clean = RecallStageTimings()
        degraded = RecallStageTimings()
        degraded.dense_skipped = True
        degraded.rerank_failed = True
        memory_metrics.record_recall_stages(user_id="u1", timings=clean)
        memory_metrics.record_recall_stages(user_id="u1", timings=degraded)
        snap = memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]
        assert snap["count"] == 2
        assert snap["denseSkippedCount"] == 1
        assert snap["rerankFailedCount"] == 1

    def test_buffer_is_bounded_per_tenant(self):
        for _ in range(memory_metrics._MAX_STAGE_SPLITS + 5):
            self._record("u1", rerank_ms=1.0)
        snap = memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]
        assert snap["count"] == memory_metrics._MAX_STAGE_SPLITS

    def test_tenant_map_evicts_oldest_inserted_at_the_cap(self):
        tenants = [f"u{i}" for i in range(memory_metrics._MAX_TENANTS + 1)]
        for tenant in tenants:
            self._record(tenant, rerank_ms=1.0)
        assert len(memory_metrics._stage_splits) == memory_metrics._MAX_TENANTS
        first = memory_metrics.recall_metrics_snapshot(user_id=tenants[0])["recallStages"]
        assert first["count"] == 0
        assert (
            memory_metrics.recall_metrics_snapshot(user_id=tenants[-1])["recallStages"]["count"]
            == 1
        )

    def test_reading_an_unknown_tenant_never_allocates_a_slot(self):
        snap = memory_metrics.recall_metrics_snapshot(user_id="ghost")["recallStages"]
        assert snap == {
            "count": 0,
            "p50MsByStage": dict.fromkeys(memory_metrics._STAGE_KEYS, 0.0),
            "denseSkippedCount": 0,
            "rerankFailedCount": 0,
            "recent": [],
        }
        assert "ghost" not in memory_metrics._stage_splits

    async def test_recall_records_the_split_against_the_recalling_tenant(self, db_session):
        await _seed(db_session, 10)

        await recall(get_memory_sessionmaker(), user_id="u1", query="postgres storage")

        snap = memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]
        assert snap["count"] == 1
        assert snap["recent"][0]["lexicalMs"] > 0.0
        assert memory_metrics.recall_metrics_snapshot(user_id="u2")["recallStages"]["count"] == 0

    async def test_an_empty_query_short_circuits_before_any_stage_is_recorded(self):
        assert await recall(get_memory_sessionmaker(), user_id="u1", query="   ") == []
        assert memory_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]["count"] == 0


def test_the_mcp_stages_stay_outside_the_stage_list_of_the_service_snapshot() -> None:
    assert recall_timing.MCP_STAGES == ("gate_score", "render")
    assert not set(recall_timing.MCP_STAGES) & set(STAGES)
    assert not any(
        f"{name}_ms" in RecallStageTimings().as_row() for name in recall_timing.MCP_STAGES
    )


def test_as_ms_names_every_stage_once_and_rounds_to_a_microsecond() -> None:
    timings = RecallStageTimings()
    timings.add("render", 1.23456)
    timings.add("fusion", 2.0)
    flat = timings.as_ms()
    assert list(flat) == [*STAGES, *recall_timing.MCP_STAGES]
    assert flat["render"] == 1.235 and flat["fusion"] == 2.0 and flat["gate_score"] == 0.0


def test_a_stage_with_no_open_collector_reads_no_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> float:
        raise AssertionError("the clock ran with no collector open")

    monkeypatch.setattr(recall_timing, "time", SimpleNamespace(perf_counter=refuse))
    with stage("render"):
        pass
    with stage("gate_score"):
        pass
