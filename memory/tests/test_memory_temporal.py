"""Deterministic query time-window extraction + the recall candidate-stage temporal filter."""

from __future__ import annotations

from typing import Any

import pytest

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.retrieval.recall import recall
from memtrunk_memory.retrieval.temporal import parse_time_window

NOW = "2023-06-15T12:00:00.000Z"  # a Thursday


def _window(query: str, now: str = NOW) -> tuple[str, str] | None:
    return parse_time_window(query, now=now)


def _covers(window: tuple[str, str], day_iso: str) -> bool:
    start, end = window
    return start <= day_iso <= end


class TestParseTimeWindow:
    def test_no_time_reference_returns_none(self):
        assert _window("what did I say about postgres indexes?") is None

    def test_modal_may_is_not_a_month(self):
        assert _window("you may want to check the config") is None

    def test_unparseable_now_returns_none(self):
        assert parse_time_window("yesterday", now="not-a-date") is None

    def test_yesterday(self):
        w = _window("what did I do yesterday?")
        assert w is not None
        assert _covers(w, "2023-06-14T10:00:00.000Z")
        assert not _covers(w, "2023-06-10T10:00:00.000Z")

    def test_last_week_is_the_previous_calendar_week(self):
        w = _window("what happened last week?")
        assert w is not None
        # NOW is Thu 2023-06-15; last calendar week = Mon 06-05 .. Sun 06-11.
        assert _covers(w, "2023-06-07T10:00:00.000Z")
        assert not _covers(w, "2023-06-14T10:00:00.000Z")

    def test_last_month(self):
        w = _window("the trip I planned last month")
        assert w is not None
        assert _covers(w, "2023-05-20T10:00:00.000Z")
        assert not _covers(w, "2023-04-20T10:00:00.000Z")

    def test_numeric_days_ago(self):
        w = _window("what did I cook 3 days ago?")
        assert w is not None
        assert _covers(w, "2023-06-12T18:00:00.000Z")
        assert not _covers(w, "2023-06-08T18:00:00.000Z")

    def test_word_number_weeks_ago(self):
        w = _window("the concert two weeks ago")
        assert w is not None
        # Two weeks before Thu 06-15 = Thu 06-01; its calendar week = 05-29..06-04.
        assert _covers(w, "2023-06-01T10:00:00.000Z")

    def test_a_month_ago(self):
        w = _window("I mentioned it about a month ago")
        assert w is not None
        assert _covers(w, "2023-05-15T10:00:00.000Z")

    def test_iso_date(self):
        w = _window("the meeting on 2023-03-14")
        assert w is not None
        assert _covers(w, "2023-03-14T09:00:00.000Z")
        assert not _covers(w, "2023-03-20T09:00:00.000Z")

    def test_month_day_with_year(self):
        w = _window("my flight on May 5th, 2023")
        assert w is not None
        assert _covers(w, "2023-05-05T07:00:00.000Z")

    def test_day_month_form(self):
        w = _window("the party on 5 May 2023")
        assert w is not None
        assert _covers(w, "2023-05-05T20:00:00.000Z")

    def test_prep_month_without_year_resolves_to_most_recent_past(self):
        # Asked in June 2023, "in March" means March 2023.
        w = _window("the books I read in March")
        assert w is not None
        assert _covers(w, "2023-03-15T10:00:00.000Z")
        # Asked in January, "in March" means LAST year's March.
        w2 = _window("the books I read in March", now="2023-01-10T00:00:00.000Z")
        assert w2 is not None
        assert _covers(w2, "2022-03-15T10:00:00.000Z")

    def test_month_year_bare(self):
        w = _window("expenses May 2022")
        assert w is not None
        assert _covers(w, "2022-05-20T10:00:00.000Z")
        assert not _covers(w, "2023-05-20T10:00:00.000Z")

    def test_two_dates_produce_the_envelope(self):
        w = _window("between 2023-03-01 and 2023-05-01")
        assert w is not None
        assert _covers(w, "2023-04-01T10:00:00.000Z")
        assert _covers(w, "2023-03-01T10:00:00.000Z")
        assert not _covers(w, "2023-06-10T10:00:00.000Z")

    def test_edges_are_padded_one_day(self):
        w = _window("what did I do yesterday?")
        assert w is not None
        # Yesterday = 06-14; the pad admits late 06-13 and early 06-15.
        assert _covers(w, "2023-06-13T14:00:00.000Z")
        assert _covers(w, "2023-06-15T06:00:00.000Z")

    def test_month_day_not_double_counted_as_prep_month(self):
        # "on May 5th, 2023" must yield the DAY window, not all of May.
        w = _window("my flight on May 5th, 2023")
        assert w is not None
        assert not _covers(w, "2023-05-20T10:00:00.000Z")


def _row(i: int, ts: str, content: str) -> dict[str, Any]:
    return {
        "sessionContentId": i,
        "userId": "u1",
        "sessionId": f"s{i}",
        "ts": ts,
        "role": "user",
        "content": content,
        "embedding": None,
        "importance": 0.5,
        "concepts": [],
        "enrichedAt": ts,
        "tier": "working",
    }


@pytest.mark.usefixtures("db_engine")
class TestRecallTemporalFilter:
    def _seed(self):
        import asyncio

        async def _do():
            sm = get_memory_sessionmaker()
            async with sm() as session:
                await insert_memories(
                    session,
                    [
                        _row(1, "2023-06-14T10:00:00.000Z", "picnic sandwich lunch plans"),
                        _row(2, "2023-01-02T10:00:00.000Z", "picnic sandwich winter plans"),
                        _row(3, "2023-02-03T10:00:00.000Z", "picnic sandwich carnival plans"),
                        _row(4, "2023-03-04T10:00:00.000Z", "picnic sandwich spring plans"),
                    ],
                )
                await session.commit()

        asyncio.run(_do())

    def _recall(self, query: str) -> list[dict[str, Any]]:
        import asyncio

        return asyncio.run(
            recall(get_memory_sessionmaker(), user_id="u1", query=query, now=NOW, k=10)
        )

    def test_filter_off_returns_all_matches(self, monkeypatch):
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
        monkeypatch.setenv("MEMORY_TEMPORAL_FILTER", "false")
        reset_settings_caches()
        self._seed()
        rows = self._recall("picnic sandwich yesterday")
        assert len(rows) == 4

    def test_filter_on_keeps_only_in_window_rows(self, monkeypatch):
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
        monkeypatch.setenv("MEMORY_TEMPORAL_FILTER", "true")
        monkeypatch.setenv("MEMORY_TEMPORAL_MIN_RESULTS", "1")
        reset_settings_caches()
        self._seed()
        rows = self._recall("picnic sandwich yesterday")
        assert [r["id"] for r in rows] == [1]

    def test_filter_falls_back_when_window_too_tight(self, monkeypatch):
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
        monkeypatch.setenv("MEMORY_TEMPORAL_FILTER", "true")
        monkeypatch.setenv("MEMORY_TEMPORAL_MIN_RESULTS", "3")
        reset_settings_caches()
        self._seed()
        # Window matches only row 1 (< min 3) -> unfiltered fallback.
        rows = self._recall("picnic sandwich yesterday")
        assert len(rows) == 4

    def test_no_time_reference_is_byte_identical(self, monkeypatch):
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
        reset_settings_caches()
        self._seed()
        monkeypatch.setenv("MEMORY_TEMPORAL_FILTER", "false")
        reset_settings_caches()
        off = self._recall("picnic sandwich")
        monkeypatch.setenv("MEMORY_TEMPORAL_FILTER", "true")
        reset_settings_caches()
        on = self._recall("picnic sandwich")
        assert [r["id"] for r in on] == [r["id"] for r in off]
