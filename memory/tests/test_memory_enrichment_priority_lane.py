"""The enrichment worker's live-session priority lane.

The worker has a wake and a liveness read. Without the lane they have no consumer: a fresh
turn still queues behind whatever backlog was already in front of it, which is the measured
p90/p99 tail. The lane jumps that queue, and the whole point of these tests is the two things
such a lane gets wrong — starving the backfill it cut in front of, and letting one hot session
take the fast path for itself.

Every test forces provider="fake" for the embedder, exactly as the other memory tests
do, so nothing here touches the real fastembed dependency.
"""

from __future__ import annotations

import ast
import re
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from sqlalchemy import event, select

from tests.settings_support import reset_settings_caches
import memtrunk_memory
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.platform import invalidation as memory_invalidation
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.repositories import session_memory as session_memory_repo
from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import enrichment
from tests.capture_support import insert_capture_turns

_PACKAGE_ROOT = Path(memtrunk_memory.__file__).parent

# The backlog leg's compiled statement, captured from the live tree and pinned. The lane's whole
# design rests on this query being LEFT ALONE — an ordered anti-join whose LIMIT
# short-circuits on ts — so a folded-in liveness term, an extra ORDER BY key or a wrapping
# subquery has to fail here rather than surface later as the memory pool's statement_timeout
# on a path that answers a timeout by returning 0. Whitespace is normalised before
# comparison; the token sequence is not.
_PINNED_BACKLOG_SQL = (
    'SELECT memory_capture_turn.id, memory_capture_turn."captureKey", memory_capture_turn.ts, '
    'memory_capture_turn."userId", memory_capture_turn.project, '
    'memory_capture_turn."sessionId", memory_capture_turn."agentId", memory_capture_turn.role, '
    'memory_capture_turn.content, memory_capture_turn."toolUses", '
    'memory_capture_turn."sessionKind", memory_capture_turn."originClass", '
    'memory_capture_turn."correlationId", memory_capture_turn."retentionExempt" '
    "FROM memory_capture_turn LEFT OUTER JOIN session_memory "
    'ON session_memory."sessionContentId" = memory_capture_turn.id '
    'WHERE session_memory.id IS NULL AND NOT (EXISTS (SELECT session_memory_archive.id '
    "FROM session_memory_archive "
    'WHERE session_memory_archive."sessionContentId" = memory_capture_turn.id)) '
    'AND NOT (EXISTS (SELECT memory_principal_project."userId" '
    "FROM memory_principal_project "
    'WHERE memory_principal_project."userId" = memory_capture_turn."userId" '
    'AND memory_principal_project.project = memory_capture_turn.project '
    'AND memory_principal_project."injectDisabled" IS 1)) '
    "ORDER BY memory_capture_turn.ts ASC, memory_capture_turn.id ASC LIMIT ? OFFSET ?"
)


@pytest.fixture(autouse=True)
def _isolate_enrichment_state(monkeypatch):
    """Force provider=fake and reset every enrichment global these tests move, in both
    directions — the module-level AIMD/stall state is process-wide, so a leak here would
    show up as an unrelated failure three files later."""
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    # The capture floor is off for this whole module. These tests are about
    # lane ORDERING and the backlog's reserved share, and they identify rows by short label
    # contents ("fresh 0", "jan 0") that the default of 20 would filter out —
    # which would make every assertion here about the floor instead of about the lane, and
    # would silently change _PINNED_BACKLOG_SQL's shape. The floor's own behaviour, and the
    # fact that it leaves this query's ordered-anti-join shape intact, are covered in
    # tests/test_memory_min_content_chars.py.
    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", "0")
    reset_settings_caches()
    reset_models_for_testing()
    _zero_enrichment_globals()
    yield
    _zero_enrichment_globals()
    reset_models_for_testing()
    reset_settings_caches()


def _zero_enrichment_globals() -> None:
    enrichment._tick_count = 0
    enrichment._enrich_selection_stall_ticks = 0
    enrichment._enrich_selection_last_error = None
    enrichment._reembed_zero_progress_ticks = 0
    enrichment._reembed_last_error = None
    enrichment._chunk_backfill_stall_ticks = 0
    enrichment._chunk_backfill_last_error = None
    enrichment._reset_batch_state_for_testing()


def _recent(seconds_ago: float) -> str:
    """A ``store.now_iso()``-format timestamp *seconds_ago* in the past — inside the 300 s
    default liveness window, so the session it belongs to reads as LIVE."""
    dt = datetime.now(UTC) - timedelta(seconds=seconds_ago)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def _row(*, ts: str, session_id: str, content: str, user_id: str = "u1") -> dict[str, Any]:
    return {
        "ts": ts,
        "userId": user_id,
        "sessionId": session_id,
        "role": "user",
        "content": content,
        "toolUses": None,
        "model": None,
        "inputTokens": None,
        "outputTokens": None,
    }


async def _enriched_contents(session) -> set[str]:
    return set((await session.scalars(select(SessionMemory.content))).all())


def _normalise_sql(statement: str) -> str:
    return re.sub(r"\s+", " ", statement).strip()


@asynccontextmanager
async def _captured_sql(engine) -> AsyncIterator[list[str]]:
    """Every statement the DBAPI actually executes while the block runs — the only honest
    way to assert a query's SHAPE, since rebuilding it in the test would just assert the
    refactor against itself."""
    seen: list[str] = []

    def _record(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        seen.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", _record)
    try:
        yield seen
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _record)


# --- the core win: live rows jump the queue, backfill still drains -------------------


class TestLanePriorityAndReservation:
    async def test_live_rows_drain_ahead_of_an_older_backlog_which_still_gets_its_share(
        self, db_session
    ):
        """Both halves of the bargain in one tick: two fresh rows from a live session are
        enriched even though six far older rows are queued in front of them, AND the
        backlog still gets the half of the batch reserved for it rather than being cut out.

        Batch 4 at a 50% share = 2 lane slots + 2 guaranteed backlog slots. Without the lane
        all four go to the January rows and neither `fresh` row is touched this tick.
        """
        await knob_store.set_knobs(
            {"memoryEnrichmentBatchSize": 4, "memoryEnrichmentLiveSharePct": 50}
        )
        await insert_capture_turns(
            db_session,
            [
                *(
                    _row(session_id="backlog", ts=f"2026-01-01T00:00:0{i}.000Z", content=f"old {i}")
                    for i in range(6)
                ),
                *(
                    _row(session_id="live", ts=_recent(30 - i), content=f"fresh {i}")
                    for i in range(3)
                ),
            ],
        )
        await db_session.commit()

        assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 4

        enriched = await _enriched_contents(db_session)
        assert enriched == {"fresh 0", "fresh 1", "old 0", "old 1"}

    async def test_the_lane_never_exceeds_its_share_even_with_a_wholly_live_backlog(
        self, db_session
    ):
        """The reservation is the load-bearing half, so it is asserted where it is hardest:
        every pending row belongs to the live session, so an unreserved lane would take the
        whole batch. It takes exactly its two slots; the other two come from the backlog leg
        (the same rows by FIFO here — which is also the case that proves the union fills the
        batch instead of landing half of it on duplicates)."""
        await knob_store.set_knobs(
            {"memoryEnrichmentBatchSize": 4, "memoryEnrichmentLiveSharePct": 50}
        )
        await insert_capture_turns(
            db_session,
            [
                _row(session_id="live", ts=_recent(60 - i), content=f"fresh {i}")
                for i in range(10)
            ],
        )
        await db_session.commit()

        rows = await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=4)

        assert rows is not None
        assert len(rows) == 4, "a duplicate-heavy union must still fill the batch"
        assert len({row["id"] for row in rows}) == 4, "the union must de-duplicate"
        assert [row["content"] for row in rows] == ["fresh 0", "fresh 1", "fresh 2", "fresh 3"]

    async def test_the_share_is_a_cap_not_a_floor_so_an_idle_lane_gives_its_slots_back(
        self, db_session
    ):
        """The reservation runs one way. With no live session at all the lane contributes
        nothing and the backlog takes the FULL batch — a two-way reservation would leave
        half the batch permanently empty on an instance nobody is talking to."""
        await knob_store.set_knobs(
            {"memoryEnrichmentBatchSize": 4, "memoryEnrichmentLiveSharePct": 50}
        )
        await insert_capture_turns(
            db_session,
            [
                _row(session_id="backlog", ts=f"2026-01-01T00:00:0{i}.000Z", content=f"old {i}")
                for i in range(6)
            ],
        )
        await db_session.commit()

        assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 4
        assert await _enriched_contents(db_session) == {"old 0", "old 1", "old 2", "old 3"}


class TestPerSessionFairness:
    async def test_one_hot_live_session_cannot_monopolise_the_lane(self, db_session):
        """Ranking applied per session is what makes the lane fair, so a
        session with ten pending rows and a session with one both get served in the SAME
        tick. Ordered by ts alone the hot session's two oldest rows would take both lane
        slots and `quiet 0` — the newest row of the eleven — would wait three more ticks."""
        await knob_store.set_knobs(
            {"memoryEnrichmentBatchSize": 4, "memoryEnrichmentLiveSharePct": 50}
        )
        await insert_capture_turns(
            db_session,
            [
                *(
                    _row(session_id="hot", ts=_recent(60 - i), content=f"hot {i}")
                    for i in range(10)
                ),
                _row(session_id="quiet", ts=_recent(10), content="quiet 0"),
            ],
        )
        await db_session.commit()

        assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 4

        enriched = await _enriched_contents(db_session)
        assert "quiet 0" in enriched, "the second live session was starved by the hot one"
        assert "hot 0" in enriched, "the hot session's oldest row still leads the lane"

    async def test_the_lane_interleaves_sessions_round_robin_before_deepening_any_one(
        self, db_session
    ):
        """The ranking key itself, read straight off the repository: round 1 is every live
        session's oldest pending row, round 2 their second-oldest. No `rn <=` filter and no
        cross-tick 'served last tick' state — that skip-predicate shape is exactly what
        was removed from the consolidation queue's candidate select."""
        await insert_capture_turns(
            db_session,
            [
                *(_row(session_id="a", ts=_recent(90 - i), content=f"a{i}") for i in range(4)),
                *(_row(session_id="b", ts=_recent(20 - i), content=f"b{i}") for i in range(4)),
            ],
        )
        await db_session.commit()

        rows = await session_memory_repo.get_unenriched_for_sessions(
            get_memory_sessionmaker(), session_ids=["a", "b"], limit=4
        )

        assert [row["content"] for row in rows] == ["a0", "b0", "a1", "b1"]

    async def test_an_empty_session_id_list_short_circuits_without_a_query(self, db_engine):
        async with _captured_sql(db_engine) as statements:
            rows = await session_memory_repo.get_unenriched_for_sessions(
                get_memory_sessionmaker(), session_ids=[], limit=8
            )
        assert rows == []
        assert statements == []


# --- the backlog leg's query is untouched -------------------------------------------


class TestBacklogQueryShape:
    async def test_the_backlog_query_is_byte_identical_to_the_pre_lane_one(self, db_engine):
        """Pinned compiled SQL, not results: the lane's cost model depends entirely on this
        query keeping its plan, and results alone would stay green through exactly the
        rewrite that breaks it."""
        async with _captured_sql(db_engine) as statements:
            await session_memory_repo.get_unenriched(get_memory_sessionmaker(), limit=4)

        assert len(statements) == 1, f"the backlog leg emitted {len(statements)} statements"
        assert _normalise_sql(statements[0]) == _PINNED_BACKLOG_SQL

    async def test_the_backlog_query_carries_no_liveness_or_window_term(self, db_engine):
        """The readable half of the gate above — a named failure for the specific rewrites
        the pinned string would otherwise report as one opaque diff."""
        async with _captured_sql(db_engine) as statements:
            await session_memory_repo.get_unenriched(get_memory_sessionmaker(), limit=4)

        sql = _normalise_sql(statements[0]).upper()
        assert "ROW_NUMBER" not in sql, "the backlog leg must not rank; the lane does that"
        assert " OVER " not in sql, "a window function here loses the LIMIT short-circuit"
        assert '"SESSIONID" IN' not in sql, "liveness belongs in the lane's query, not here"

    async def test_an_empty_live_set_degrades_to_exactly_the_pre_lane_behaviour(
        self, db_engine, db_session
    ):
        """Nobody is talking: the lane runs, finds no live session, issues no ranking query
        at all, and the tick emits the same backlog statement it did without the lane — over the
        same rows, in the same order."""
        await knob_store.set_knobs(
            {"memoryEnrichmentBatchSize": 4, "memoryEnrichmentLiveSharePct": 50}
        )
        await insert_capture_turns(
            db_session,
            [
                _row(session_id="backlog", ts=f"2026-01-01T00:00:0{i}.000Z", content=f"old {i}")
                for i in range(6)
            ],
        )
        await db_session.commit()

        async with _captured_sql(db_engine) as statements:
            rows = await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=4)

        selections = [
            _normalise_sql(s) for s in statements if "FROM memory_capture_turn" in s and "SELECT" in s
        ]
        assert _PINNED_BACKLOG_SQL in selections
        assert not any("ROW_NUMBER" in s.upper() for s in selections), (
            "an empty live set must not issue the ranking query"
        )
        assert rows is not None
        assert [row["content"] for row in rows] == ["old 0", "old 1", "old 2", "old 3"]


# --- knobs ---------------------------------------------------------------------------


class TestLaneKnobs:
    async def test_the_share_knob_resolves_live_and_clamps_at_both_bounds(self, db_session):
        """Resolved per read, never cached (the PUT is served by a web role that runs no
        worker), and clamped at both ends — hi=90 is what keeps the backlog's reserved
        remainder non-empty, so a stored 100 must come back as 90, not as 100."""
        assert enrichment.effective_live_share_pct() == 50  # nothing stored: the env default

        for stored, expected in ((25, 25), (90, 90), (100, 90), (10_000, 90), (-7, 0)):
            await knob_store.set_knobs(
                {"memoryEnrichmentLiveSharePct": stored}
            )
            assert enrichment.effective_live_share_pct() == expected, f"stored={stored}"

    async def test_a_stored_zero_share_is_a_real_off_switch_not_an_unset_row(self, db_session):
        """The optional_int_setting semantic, and the reason the row declares optional=True:
        under plain int_setting's `admin or env_default` a stored 0 would silently resolve
        back to the env default of 50 and the lane an operator turned off would keep
        running."""
        await knob_store.set_knobs({"memoryEnrichmentLiveSharePct": 0})
        assert enrichment.effective_live_share_pct() == 0

    async def test_the_window_knob_resolves_live_and_clamps_at_both_bounds(self, db_session):
        """lo=2 is the recorder's flush debounce and hi=900 the region the liveness query
        was verified index-served over — an operator must not be able to reach the Seq Scan
        window from the UI."""
        assert enrichment.effective_live_window_sec() == 300

        for stored, expected in ((2, 2), (1, 2), (600, 600), (900, 900), (86_400, 900)):
            await knob_store.set_knobs(
                {"memoryEnrichmentLiveWindowSec": stored}
            )
            assert enrichment.effective_live_window_sec() == expected, f"stored={stored}"

    async def test_a_zero_share_turns_the_lane_off_end_to_end(self, db_session, db_engine):
        await knob_store.set_knobs(
            {"memoryEnrichmentBatchSize": 4, "memoryEnrichmentLiveSharePct": 0}
        )
        await insert_capture_turns(
            db_session,
            [
                *(
                    _row(session_id="backlog", ts=f"2026-01-01T00:00:0{i}.000Z", content=f"old {i}")
                    for i in range(6)
                ),
                *(
                    _row(session_id="live", ts=_recent(30 - i), content=f"fresh {i}")
                    for i in range(3)
                ),
            ],
        )
        await db_session.commit()

        async with _captured_sql(db_engine) as statements:
            assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 4

        assert await _enriched_contents(db_session) == {"old 0", "old 1", "old 2", "old 3"}
        assert not any("ROW_NUMBER" in s.upper() for s in statements)


# --- the stall counter ----------------------------------------------------------------


class TestSelectionStallCounter:
    async def test_a_backlog_selection_failure_is_counted(self, db_session, monkeypatch):
        """The gap the stall counter closes: enrich_batch answers a failed selection with a
        warn and a return of 0, which is indistinguishable from a drained backlog — so a memory-pool
        statement_timeout here used to stall the worker in total silence."""

        async def _boom(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            raise TimeoutError("statement timeout")

        monkeypatch.setattr(session_memory_repo, "get_unenriched", _boom)

        assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 0
        assert enrichment._enrich_selection_stall_ticks == 1
        assert enrichment._enrich_selection_last_error == "TimeoutError"

    async def test_a_live_lane_selection_failure_is_counted_too(self, db_session, monkeypatch):
        """A lane that raises every tick means the priority path is permanently off, which
        must not read as 'nobody is active' — even though the backlog leg beside it keeps
        draining and returns a perfectly healthy non-zero count."""
        await insert_capture_turns(
            db_session, [_row(session_id="live", ts=_recent(5), content="fresh")]
        )
        await db_session.commit()

        async def _boom(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            raise TimeoutError("statement timeout")

        monkeypatch.setattr(session_memory_repo, "get_unenriched_for_sessions", _boom)

        assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 1
        assert enrichment._enrich_selection_stall_ticks == 1

    async def test_consecutive_failures_accumulate_and_a_clean_tick_resets(
        self, db_session, monkeypatch
    ):
        async def _boom(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            raise TimeoutError("statement timeout")

        real = session_memory_repo.get_unenriched
        monkeypatch.setattr(session_memory_repo, "get_unenriched", _boom)
        await enrichment.enrich_batch(get_memory_sessionmaker())
        await enrichment.enrich_batch(get_memory_sessionmaker())
        assert enrichment._enrich_selection_stall_ticks == 2

        monkeypatch.setattr(session_memory_repo, "get_unenriched", real)
        await enrichment.enrich_batch(get_memory_sessionmaker())
        assert enrichment._enrich_selection_stall_ticks == 0
        assert enrichment._enrich_selection_last_error is None

    async def test_the_advisory_lock_skip_path_counts_no_stall_on_either_counter(
        self, db_session, monkeypatch
    ):
        """The one skip in this worker that must stay uncounted: the other blue-green colour
        holding the re-embed lock is a NORMAL deploy overlap, not a stuck sweep, so counting
        it would WARN on every routine deploy. The selection-stall counter must not reintroduce that
        under a different name, and the existing re-embed counter must still stay silent."""

        @asynccontextmanager
        async def _never_acquired(_key: int) -> AsyncIterator[bool]:
            yield False

        monkeypatch.setattr(enrichment, "try_advisory_lock", _never_acquired)
        monkeypatch.setattr(enrichment, "current_embedder_model", lambda: "fake-model")

        assert await enrichment.reembed_batch(get_memory_sessionmaker()) == 0
        assert enrichment._enrich_selection_stall_ticks == 0
        assert enrichment._reembed_zero_progress_ticks == 0

    async def test_the_stall_warn_fires_on_the_shared_threshold(self, db_session, monkeypatch):
        """Anti-vacuity for the counter: it has to reach the WARN, not merely increment.
        Shares memoryReembedStallWarnTicks with the other two selection stalls."""
        await knob_store.set_knobs({"memoryReembedStallWarnTicks": 2})
        warnings: list[str] = []
        monkeypatch.setattr(enrichment.logger, "warn", lambda msg, **_kw: warnings.append(msg))

        async def _boom(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            raise TimeoutError("statement timeout")

        monkeypatch.setattr(session_memory_repo, "get_unenriched", _boom)
        await enrichment.enrich_batch(get_memory_sessionmaker())
        assert not [w for w in warnings if "consecutive tick" in w]
        await enrichment.enrich_batch(get_memory_sessionmaker())

        stall_warns = [w for w in warnings if "consecutive tick" in w]
        assert len(stall_warns) == 1
        assert "enrichment failed to select rows for 2 consecutive tick(s)" in stall_warns[0]


# --- heartbeat + handler registration --------------------------------------------------


class TestHeartbeatAndRegistration:
    async def test_the_heartbeat_is_restamped_between_the_two_selection_legs(
        self, db_session, monkeypatch
    ):
        """run_periodic stamps lastTickAt only at tick START, so the second
        selection query widens the window in which the watchdog can judge a mid-flight tick
        stale — and start_periodic CANCELS the running task when it resurrects one. The
        calls are RECORDED rather than proven absent by a raising fake: enrich_batch is
        wrapped in `except Exception` handlers that would swallow the raise."""
        calls: list[Any] = []
        real_live = session_memory_repo.get_unenriched_for_sessions
        real_backlog = session_memory_repo.get_unenriched

        async def _live(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            calls.append("live")
            return await real_live(*args, **kwargs)

        async def _backlog(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            calls.append("backlog")
            return await real_backlog(*args, **kwargs)

        monkeypatch.setattr(session_memory_repo, "get_unenriched_for_sessions", _live)
        monkeypatch.setattr(session_memory_repo, "get_unenriched", _backlog)
        monkeypatch.setattr(
            enrichment, "touch_heartbeat", lambda label: calls.append(("heartbeat", label))
        )
        await insert_capture_turns(
            db_session, [_row(session_id="live", ts=_recent(5), content="fresh")]
        )
        await db_session.commit()

        await enrichment.enrich_batch(get_memory_sessionmaker())

        assert calls == ["live", ("heartbeat", enrichment._WORKER_NAME), "backlog"]

    async def test_the_heartbeat_still_fires_when_the_live_lane_raises(
        self, db_session, monkeypatch
    ):
        """The failure ordering matters more than the happy one: a lane that raises must not
        skip the restamp on its way to the backlog leg, or the very tick most likely to be
        slow is the one running unprotected."""
        calls: list[Any] = []

        async def _boom(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            raise TimeoutError("statement timeout")

        monkeypatch.setattr(session_memory_repo, "get_unenriched_for_sessions", _boom)
        monkeypatch.setattr(
            enrichment, "touch_heartbeat", lambda label: calls.append(("heartbeat", label))
        )

        await enrichment.enrich_batch(get_memory_sessionmaker())

        assert calls == [("heartbeat", enrichment._WORKER_NAME)]

    def test_exactly_one_site_registers_the_session_content_handler(self):
        """register_handler is REPLACE-semantics (`_handlers[domain] = rewarm`), so a second
        registration for this domain would not fail, warn, or show up anywhere — it would
        silently unhook the worker's wake and leave the worker back on its poll interval. An AST
        scan of the live tree, not a mirror of it."""
        session_content_sites, all_sites = [], []
        for path in sorted(_PACKAGE_ROOT.rglob("*.py")):
            label = path.relative_to(_PACKAGE_ROOT).as_posix()
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not (isinstance(node, ast.Call) and node.args):
                    continue
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                if name != "register_handler":
                    continue
                all_sites.append(f"{label}:{node.lineno}")
                domain = node.args[0]
                named = (
                    domain.id
                    if isinstance(domain, ast.Name)
                    else domain.value
                    if isinstance(domain, ast.Constant)
                    else None
                )
                if named in ("SESSION_CONTENT_DOMAIN", memory_invalidation.SESSION_CONTENT_DOMAIN):
                    session_content_sites.append(f"{label}:{node.lineno}")

        assert len(all_sites) > 1, f"the scanner found no other domains: {all_sites}"
        assert len(session_content_sites) == 1, (
            f"expected exactly one session_content registration, found {session_content_sites}"
        )
        assert session_content_sites[0].startswith("ingestion/enrichment.py:"), (
            f"the wake moved out of enrichment.py: {session_content_sites}"
        )

    def test_the_registered_handler_is_c1s_wake(self):
        enrichment.register_enrichment_wake()
        assert (
            memory_invalidation._handlers[memory_invalidation.SESSION_CONTENT_DOMAIN]
            is enrichment._on_session_content_flush
        )
