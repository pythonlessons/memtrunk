"""The priority lane reads a bounded window of each live session.

A live session keeps turns that never enrich, so an unbounded ``sessionId IN (live)`` read took
them again on every tick. The lane now takes ``captured_since``, and the tick passes one cutoff.
The cascade pair scan needs no bound of its own, because it reads the whole backlog of every
user with an OFF key. The tests pin that a disabled project stays out of every selection leg.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from memtrunk_memory.ingestion import backlog_cursor, enrichment
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.repositories.session_memory import get_unenriched_for_sessions
from memtrunk_memory.shared.models import MemoryPrincipalProject, SessionMemoryArchive
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.capture_support import insert_capture_turns

_FLOOR = 20
_LONG = "a turn long enough to enrich"
_CUTOFF = "2026-07-11T10:30:00.000Z"
_OLD = "2026-07-11T10:29:59.999Z"
_NEW = "2026-07-11T10:30:00.341Z"


def _row(
    *, ts: str, content: str = _LONG, project: str | None = "/repo/p", session_id: str = "live"
) -> dict[str, Any]:
    return {
        "ts": ts,
        "userId": "u1",
        "sessionId": session_id,
        "role": "user",
        "content": content,
        "project": project,
    }


def _hours_ago(hours: float) -> str:
    dt = datetime.now(UTC) - timedelta(hours=hours)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


async def _seed(rows: list[dict[str, Any]]) -> None:
    async with get_memory_sessionmaker()() as session:
        await insert_capture_turns(session, rows)
        await session.commit()


async def _switch_off(project: str) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add(MemoryPrincipalProject(userId="u1", project=project, injectDisabled=True))
        await session.commit()


async def _lane(captured_since: str | None, **kwargs: Any) -> list[int]:
    rows = await get_unenriched_for_sessions(
        get_memory_sessionmaker(),
        session_ids=["live"],
        limit=10,
        captured_since=captured_since,
        **kwargs,
    )
    return [row["id"] for row in rows]


@pytest.fixture(autouse=True)
def _enrichment_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(enrichment, "effective_min_content_chars", lambda: _FLOOR)
    monkeypatch.setattr(enrichment, "effective_live_share_pct", lambda: 50)
    monkeypatch.setattr(enrichment, "_enrich_selection_stall_ticks", 0)
    monkeypatch.setattr(enrichment, "_enrich_selection_last_error", None)

    async def live(_sm: Any) -> list[str]:
        return ["live"]

    monkeypatch.setattr(enrichment, "_live_session_ids", live)


@pytest.mark.usefixtures("db_engine")
class TestLaneCapturedSince:
    async def test_rows_before_the_cutoff_are_excluded_and_later_rows_included(self):
        await _seed([_row(ts=_OLD), _row(ts=_CUTOFF), _row(ts=_NEW)])

        assert await _lane(_CUTOFF) == [2, 3]

    async def test_none_keeps_every_row(self):
        await _seed([_row(ts=_OLD), _row(ts=_NEW)])

        assert await _lane(None) == [1, 2]

    async def test_the_content_floor_still_applies(self):
        await _seed([_row(ts=_NEW, content="short"), _row(ts=_NEW)])

        assert await _lane(_CUTOFF, min_content_chars=_FLOOR) == [2]

    async def test_an_archived_turn_is_still_excluded(self):
        await _seed([_row(ts=_NEW), _row(ts=_NEW)])
        async with get_memory_sessionmaker()() as session:
            session.add(
                SessionMemoryArchive(
                    memoryId=900,
                    sessionContentId=1,
                    userId="u1",
                    project="/repo/p",
                    ts=_NEW,
                    role="user",
                    tier="working",
                    archivedAt=_NEW,
                )
            )
            await session.commit()

        assert await _lane(_CUTOFF) == [2]

    async def test_exclude_pairs_are_still_honoured(self):
        await _seed([_row(ts=_NEW, project="/repo/off"), _row(ts=_NEW, project="/repo/on")])

        assert await _lane(_CUTOFF, exclude_pairs={("u1", "/repo/off")}) == [2]

    async def test_a_directly_disabled_project_is_still_excluded(self):
        await _seed([_row(ts=_NEW, project="/repo/off"), _row(ts=_NEW, project="/repo/on")])
        await _switch_off("/repo/off")

        assert await _lane(_CUTOFF) == [2]


def _assert_seconds_back(cutoff: str, seconds: float, since: datetime) -> None:
    """*cutoff* is *seconds* before an instant from *since* to now, without the part of a second."""
    moment = datetime.strptime(cutoff, "%Y-%m-%dT%H:%M:%S.000Z").replace(tzinfo=UTC)
    back = timedelta(seconds=seconds)
    assert since - back - timedelta(seconds=1) < moment <= datetime.now(UTC) - back


def test_the_cutoff_helper_formats_like_the_ts_column():
    since = datetime.now(UTC)

    cutoff = enrichment._iso_seconds_ago(3600)

    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.000Z", cutoff)
    _assert_seconds_back(cutoff, 3600, since)


@pytest.mark.usefixtures("db_engine")
class TestTickCutoff:
    async def test_a_live_row_older_than_the_lookback_loses_lane_priority(self):
        await _seed(
            [
                _row(ts=_hours_ago(5), project="/repo/filler", session_id="idle"),
                _row(ts=_hours_ago(2), project="/repo/on"),
                _row(ts=_hours_ago(0.01), project="/repo/on"),
            ]
        )

        rows = await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=10)

        assert rows is not None
        assert [row["id"] for row in rows] == [3, 1, 2]

    async def test_the_old_live_row_stays_reachable_through_the_backlog_leg(self):
        await _seed([_row(ts=_hours_ago(2), project="/repo/on")])

        backlog = await session_memory.get_unenriched(get_memory_sessionmaker(), limit=10)

        assert [row["id"] for row in backlog] == [1]

    async def test_the_lane_gets_a_cutoff_that_sits_one_lookback_in_the_past(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        seen: list[Any] = []
        real = session_memory.get_unenriched_for_sessions

        async def spy(*args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs["captured_since"])
            return await real(*args, **kwargs)

        monkeypatch.setattr(session_memory, "get_unenriched_for_sessions", spy)
        since = datetime.now(UTC)

        await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=10)

        (cutoff,) = seen
        _assert_seconds_back(cutoff, enrichment._LANE_ROW_LOOKBACK_SEC, since)

    async def test_the_backlog_leg_gets_no_cutoff(self, monkeypatch: pytest.MonkeyPatch):
        seen: list[dict[str, Any]] = []
        real = session_memory.get_unenriched

        async def spy(*args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs)
            return await real(*args, **kwargs)

        monkeypatch.setattr(session_memory, "get_unenriched", spy)

        await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=10)

        assert "captured_since" not in seen[0]


_DISABLED_ROWS = [
    _row(ts=_hours_ago(5), project="/repo/filler", session_id="idle"),
    _row(ts=_hours_ago(0.01), project="/repo/off"),
    _row(ts=_hours_ago(0.01), project="/repo/off/child"),
    _row(ts=_hours_ago(2), project="/repo/off/old"),
    _row(ts=_hours_ago(0.01), project="/repo/on"),
]
_DISABLED_IDS = {2, 3, 4}


@pytest.mark.usefixtures("db_engine")
class TestDisabledProjectInvariant:
    @pytest.fixture(autouse=True)
    def _no_second_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test the pair scan alone. The second check of the switches would hide a gap in it."""

        async def keep_all(_sm: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return rows

        monkeypatch.setattr(backlog_cursor, "drop_switched_off", keep_all)

    async def _select(self) -> set[int]:
        rows = await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=10)
        assert rows is not None
        return {row["id"] for row in rows}

    async def test_a_disabled_project_row_is_never_selected_old_or_recent(self):
        await _seed(_DISABLED_ROWS)
        await _switch_off("/repo/off")

        assert await self._select() == {1, 5}

    async def test_control_without_the_cascade_exclusion_the_disabled_rows_are_selected(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        await _seed(_DISABLED_ROWS)
        await _switch_off("/repo/off")

        async def no_exclusions(*args: Any, **kwargs: Any) -> set[tuple[str, str]]:
            return set()

        monkeypatch.setattr(enrichment, "_cascade_disabled_pairs", no_exclusions)

        assert await self._select() >= {3, 4}

    async def test_control_a_pair_scan_bounded_like_the_lane_lets_the_old_row_through(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        await _seed(_DISABLED_ROWS)
        await _switch_off("/repo/off")
        real = session_memory.get_unenriched_project_pairs

        async def bounded(*args: Any, **kwargs: Any) -> list[tuple[str, str]]:
            return [pair for pair in await real(*args, **kwargs) if pair != ("u1", "/repo/off/old")]

        monkeypatch.setattr(session_memory, "get_unenriched_project_pairs", bounded)

        assert 4 in await self._select()
