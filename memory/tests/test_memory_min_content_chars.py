"""The capture floor: turns too short to become a usable memory are never
promoted.

Real-world evidence that this encodes (taken from earlier project history, not this
codebase's own data):
many ``session_memory`` rows whose entire content was a few characters — an
assistant reply legitimately cut short by a caller-supplied ``stop_sequences``, or empty
content from an older capture window. Every one of them sits below
``injection_signals._MIN_COMPARABLE_CHARS``, so the attribution scorer can never compare
it: such a row can only ever spend a recall slot, an embedding and an ``unscored`` label
row.

The filter lives in the SELECTION query rather than in the enrichment worker, and that is
load-bearing rather than stylistic — see ``TestTheFloorDoesNotDisturbTheBacklogQueryShape``.
"""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import pytest
from sqlalchemy import event

from memtrunk_memory.shared.settings import get_memory_settings
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.repositories import session_memory as session_memory_repo
from memtrunk_memory.repositories.session_memory import get_unenriched
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.observability.injection_signals import _MIN_COMPARABLE_CHARS
from tests.capture_support import insert_capture_turns


def _row(*, ts: str, content: str, session_id: str = "s1", user_id: str = "u1") -> dict[str, Any]:
    return {
        "ts": ts,
        "userId": user_id,
        "sessionId": session_id,
        "role": "assistant",
        "content": content,
        "toolUses": None,
        "model": None,
        "inputTokens": None,
        "outputTokens": None,
    }


def _store_settings(monkeypatch, **values: Any) -> None:
    """Pin the admin server-settings snapshot every runtime_config resolver reads — mirrors
    test_memory_recall_suppression.py's helper of the same name."""
    monkeypatch.setattr(knob_store, "knob_snapshot", lambda: dict(values))


def _normalise_sql(statement: str) -> str:
    return re.sub(r"\s+", " ", statement).strip()


@asynccontextmanager
async def _captured_sql(engine) -> AsyncIterator[list[str]]:
    """Every statement the DBAPI actually executes while the block runs — mirrors
    test_memory_enrichment_priority_lane.py's helper of the same name, the only honest way
    to assert a query's SHAPE."""
    seen: list[str] = []

    def _record(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        seen.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", _record)
    try:
        yield seen
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _record)


# The two real shapes taken from earlier project history, not invented ones.
_STOP_SEQUENCE_FRAGMENT = "<severity>3"  # 11 chars
_EMPTY = ""


class TestTheFloorIsAppliedInTheSelectionQuery:
    async def test_short_rows_are_excluded_and_longer_ones_kept(self, db_session):
        await insert_capture_turns(
            db_session,
            [
                _row(ts="2026-08-18T00:00:00.000Z", content=_STOP_SEQUENCE_FRAGMENT),
                _row(ts="2026-08-18T00:00:01.000Z", content=_EMPTY),
                _row(ts="2026-08-18T00:00:02.000Z", content="a real turn worth remembering"),
            ],
        )
        await db_session.commit()

        rows = await get_unenriched(get_memory_sessionmaker(), limit=100, min_content_chars=20)

        assert [r["content"] for r in rows] == ["a real turn worth remembering"]

    @pytest.mark.parametrize(
        ("length", "kept"),
        [(19, False), (20, True), (21, True)],
        ids=["below", "exactly_at", "above"],
    )
    async def test_the_boundary_is_inclusive(self, length: int, kept: bool, db_session):
        """``>=``, so a row of exactly the floor survives — the scorer compares at that
        length too."""
        await insert_capture_turns(
            db_session, [_row(ts="2026-08-18T00:00:00.000Z", content="x" * length)]
        )
        await db_session.commit()

        rows = await get_unenriched(get_memory_sessionmaker(), limit=100, min_content_chars=20)

        assert bool(rows) is kept

    async def test_zero_disables_the_floor_entirely(self, db_session):
        """0 is the operator's real "keep every turn", and it is also the repository
        default — so a caller that does not opt in is byte-identical to before this gate."""
        await insert_capture_turns(
            db_session,
            [
                _row(ts="2026-08-18T00:00:00.000Z", content=_STOP_SEQUENCE_FRAGMENT),
                _row(ts="2026-08-18T00:00:01.000Z", content=_EMPTY),
            ],
        )
        await db_session.commit()

        assert len(await get_unenriched(get_memory_sessionmaker(), limit=100, min_content_chars=0)) == 2
        assert len(await get_unenriched(get_memory_sessionmaker(), limit=100)) == 2

    async def test_a_filtered_row_never_occupies_the_batch(self, db_session):
        """Why the predicate is in the query and not a worker-side skip.

        Eligibility is an anti-join on "has no SessionMemory row yet", and a filtered row
        never gets one — so a worker that fetched it and skipped it would re-fetch the same
        row on every tick forever, holding a batch slot against newer rows. With the filter
        in the query the short rows are not merely skipped, they are not returned at all, so
        a limit-1 batch reaches the real turn behind them.
        """
        await insert_capture_turns(
            db_session,
            [
                _row(ts="2026-08-18T00:00:00.000Z", content=_STOP_SEQUENCE_FRAGMENT),
                _row(ts="2026-08-18T00:00:01.000Z", content=_STOP_SEQUENCE_FRAGMENT),
                _row(ts="2026-08-18T00:00:02.000Z", content="a real turn worth remembering"),
            ],
        )
        await db_session.commit()

        rows = await get_unenriched(get_memory_sessionmaker(), limit=1, min_content_chars=20)

        assert [r["content"] for r in rows] == ["a real turn worth remembering"]


class TestBothSelectionLegsAgree:
    """The priority lane and the FIFO backlog must never disagree on WHICH rows are
    enrichable — a lane that skipped the floor would promote exactly the junk the backlog
    refuses, and would do it on the fast path."""

    async def test_the_priority_lane_applies_the_same_floor(self, db_session):
        await insert_capture_turns(
            db_session,
            [
                _row(
                    ts="2026-08-18T00:00:00.000Z",
                    content=_STOP_SEQUENCE_FRAGMENT,
                    session_id="live",
                ),
                _row(
                    ts="2026-08-18T00:00:02.000Z",
                    content="a real turn worth remembering",
                    session_id="live",
                ),
            ],
        )
        await db_session.commit()

        rows = await session_memory_repo.get_unenriched_for_sessions(
            get_memory_sessionmaker(), session_ids=["live"], limit=100, min_content_chars=20
        )

        assert [r["content"] for r in rows] == ["a real turn worth remembering"]

    async def test_the_priority_lane_defaults_to_zero_same_as_the_backlog_leg(self, db_session):
        await insert_capture_turns(
            db_session,
            [_row(ts="2026-08-18T00:00:00.000Z", content=_STOP_SEQUENCE_FRAGMENT, session_id="live")],
        )
        await db_session.commit()

        rows = await session_memory_repo.get_unenriched_for_sessions(
            get_memory_sessionmaker(), session_ids=["live"], limit=100
        )

        assert [r["content"] for r in rows] == [_STOP_SEQUENCE_FRAGMENT]


class TestTheFloorDoesNotDisturbTheBacklogQueryShape:
    """test_memory_enrichment_priority_lane.py pins the backlog leg's compiled SQL because
    the lane's design rests on it staying an ordered anti-join whose LIMIT short-circuits on
    ``ts`` — a folded-in term, an extra ORDER BY key or a wrapping subquery would surface
    later as the memory pool's statement_timeout. That module runs with the floor off (see
    its own ``_isolate_enrichment_state`` fixture), so this is where the floor-ON shape is
    checked: it may add a WHERE predicate and nothing else.
    """

    async def test_it_adds_only_a_where_predicate(self, db_engine, db_session):
        await insert_capture_turns(
            db_session, [_row(ts="2026-08-18T00:00:00.000Z", content="a real turn, long enough")]
        )
        await db_session.commit()

        async with _captured_sql(db_engine) as statements:
            await get_unenriched(get_memory_sessionmaker(), limit=5, min_content_chars=20)

        assert len(statements) == 1, f"the backlog leg emitted {len(statements)} statements"
        sql = _normalise_sql(statements[0])
        assert (
            "CASE WHEN (length(CAST(memory_capture_turn.content AS BLOB)) >= ?) THEN ? "
            "ELSE length(memory_capture_turn.content) END >= ?"
        ) in sql
        # The three properties the pin exists to protect, unchanged.
        assert "ORDER BY memory_capture_turn.ts ASC, memory_capture_turn.id ASC LIMIT ?" in sql
        assert "LEFT OUTER JOIN session_memory" in sql
        assert "SELECT" in sql.split("FROM memory_capture_turn")[0]


class TestTheDefaultFloor:
    def test_min_content_chars_default_matches_attribution_floor(self, monkeypatch):
        """The value is duplicated rather than imported so ingestion/ takes no dependency on
        observability/, which is exactly why it needs a test holding the two together: a
        memory below the scorer's comparison floor can never be attributed, so storing it
        is pure cost."""
        _store_settings(monkeypatch)
        get_memory_settings.cache_clear()

        assert enrichment.effective_min_content_chars() == _MIN_COMPARABLE_CHARS

    def test_an_operator_stored_zero_is_honoured_not_treated_as_unset(self, monkeypatch):
        """optional_int_setting, not int_setting: a stored 0 is a real choice ("keep every
        turn"), which ``admin or env_default`` would silently read back as the default."""
        _store_settings(monkeypatch, memoryMinContentChars=0)
        get_memory_settings.cache_clear()

        assert enrichment.effective_min_content_chars() == 0

    def test_a_stored_value_wins_over_the_env_default(self, monkeypatch):
        _store_settings(monkeypatch, memoryMinContentChars=50)
        get_memory_settings.cache_clear()

        assert enrichment.effective_min_content_chars() == 50

    @pytest.mark.parametrize(("stored", "expected"), [(99_999, 1_000), (-5, 0)])
    def test_the_clamp_binds_an_out_of_range_stored_value(self, monkeypatch, stored, expected):
        """The clamp is the guard, not a preference, so it binds the admin value too — and
        lo=0 must admit 0, since that is this knob's own "keep every turn" switch."""
        _store_settings(monkeypatch, memoryMinContentChars=stored)
        get_memory_settings.cache_clear()

        assert enrichment.effective_min_content_chars() == expected

    def test_a_malformed_stored_value_falls_back_to_the_env_default(self, monkeypatch):
        _store_settings(monkeypatch, memoryMinContentChars="not-a-number")
        get_memory_settings.cache_clear()

        assert enrichment.effective_min_content_chars() == _MIN_COMPARABLE_CHARS
