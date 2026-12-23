"""Candidate stages of ``recall()`` with agent reports present. Reports must not push out other rows.

Each report here contains the query words. So every search puts the reports above the turns.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.retrieval.recall import recall
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.agent_recall_support import (
    DAY,
    MATE,
    OWNER,
    PROJECT,
    QUERY,
    add,
    policy,
    set_scores,
)

REPORT = "agent_reported"
_K = 10
_TURNS = ["turn 0", "turn 1", "turn 2"]


@pytest.fixture(autouse=True)
async def knobs(recall_env: pytest.MonkeyPatch) -> None:
    await knob_store.set_knobs(
        {
            "memorySessionVote": False,
            "memoryTemporalKBoost": 0,
            "memoryRecencyWeight": 0.0,
            "memoryAccessWeight": 0.0,
            "memoryMaxPerSession": 3,
            "memoryRowClassRawWeight": 1.0,
            "memoryRowClassDocWeight": 1.0,
            "memoryRecallK": _K,
            "memoryRerankTopN": _K,
        }
    )


async def _recall(query: str = QUERY, **over: Any) -> list[dict[str, Any]]:
    args: dict[str, Any] = {"user_id": OWNER, "project": PROJECT, "agent_policy": policy()}
    return await recall(get_memory_sessionmaker(), query=query, **(args | over))


def _split(rows: list[dict[str, Any]]) -> tuple[list[str], int]:
    """Split *rows* into the sorted texts of the turns and a count of the reports."""
    turns = sorted(row["content"] for row in rows if row["tier"] != REPORT)
    return turns, len(rows) - len(turns)


async def _reports(count: int = 30, **over: Any) -> None:
    for number in range(count):
        await add(f"{QUERY} {number}", tier=REPORT, **over)


async def _turns(count: int = 3, **over: Any) -> None:
    for number in range(count):
        args = {"session": f"turn-{number}", "ts": DAY.format(6)} | over
        await add(f"turn {number} holds many other words about one deploy", **args)


def _turn_names(rows: list[dict[str, Any]]) -> tuple[list[str], int]:
    turns, reports = _split(rows)
    return [turn[:6] for turn in turns], reports


@pytest.mark.parametrize("candidates", [50, 10], ids=["wide-legs", "legs-that-reports-fill"])
async def test_reports_from_before_the_consent_take_no_place(candidates) -> None:
    await knob_store.set_knobs({"memoryRecallCandidates": candidates})
    await _reports(ts=DAY.format(4))
    await _turns()

    rows = await _recall(agent_policy=policy(since=DAY.format(5)))

    assert _turn_names(rows) == (_TURNS, 0)


@pytest.mark.parametrize("candidates", [50, 10], ids=["wide-legs", "legs-that-reports-fill"])
async def test_the_reports_of_a_teammate_take_no_place(candidates) -> None:
    await knob_store.set_knobs({"memoryRecallCandidates": candidates})
    await _reports(user=MATE)
    await _turns()

    rows = await _recall(
        user_id=[OWNER, MATE], share_authorized_projects={OWNER: {PROJECT}, MATE: {PROJECT}}
    )

    assert _turn_names(rows) == (_TURNS, 0)


@pytest.mark.parametrize("candidates", [50, 10], ids=["wide-legs", "legs-that-reports-fill"])
async def test_reports_below_the_minimum_score_take_no_place(recall_env, candidates) -> None:
    await knob_store.set_knobs({"memoryRecallCandidates": candidates})
    await _reports()
    await _turns()
    set_scores(recall_env, {f"{QUERY} {number}": -9.0 for number in range(30)})

    rows = await _recall(agent_policy=policy(min_score=0.5))

    assert _turn_names(rows) == (_TURNS, 0)


@pytest.mark.parametrize("candidates", [50, 10], ids=["wide-legs", "legs-that-reports-fill"])
async def test_the_turns_stay_below_accepted_reports_when_the_block_has_room(candidates) -> None:
    await knob_store.set_knobs({"memoryRecallCandidates": candidates})
    await _reports()
    await _turns()

    rows = await _recall()

    # One session may give three rows only, so the reports cannot fill the whole result.
    assert _turn_names(rows) == (_TURNS, 3)
    assert [row["tier"] for row in rows[:3]] == [REPORT] * 3


@pytest.mark.parametrize(("turns", "documents"), [(3, 3 + _K), (30, 2 * _K)])
async def test_the_rerank_input_grows_by_at_most_the_pool_size(
    recall_env, turns, documents
) -> None:
    await _reports()
    await _turns(turns)
    seen: list[int] = []

    class Counting:
        def rerank(self, query: str, texts: list[str]) -> list[float]:
            seen.append(len(texts))
            return [0.0] * len(texts)

    recall_env.setattr(recall_mod, "get_reranker", Counting)
    await _recall()

    assert seen == [documents]


@pytest.mark.parametrize("min_score", [0.0, 1.0], ids=["admitted", "rejected"])
async def test_reports_in_a_time_window_do_not_narrow_the_turns_away(min_score) -> None:
    await _reports(5, ts=DAY.format(2))
    await _turns(ts="2025-12-20T10:00:00.000Z")

    rows = await _recall(
        f"{QUERY} yesterday", now=DAY.format(3), agent_policy=policy(min_score=min_score)
    )

    assert _turn_names(rows)[0] == _TURNS


async def test_a_report_keeps_the_signals_of_its_own_searches() -> None:
    memory_id = await add(QUERY, tier=REPORT)
    await _turns()
    features: dict[int, dict[str, Any]] = {}
    pool: list[int] = []

    rows = await _recall(features_out=features, pool_out=pool, rerank=False)

    report = next(row for row in rows if row["id"] == memory_id)
    assert report["denseScore"] == pytest.approx(1.0) and memory_id in pool
    assert features[memory_id]["denseRank"] == 1 and features[memory_id]["lexicalRank"] == 1


async def test_without_a_rerank_score_a_weak_report_ranks_below_a_close_turn() -> None:
    await add("one deploy note with many words about other matters entirely", tier=REPORT)
    await add(QUERY)

    rows = await _recall(rerank=False)

    assert [row["tier"] for row in rows] == ["episodic", REPORT]


@pytest.mark.parametrize("candidates", [50, 10], ids=["wide-legs", "legs-that-reports-fill"])
async def test_a_report_of_a_teammate_takes_no_place_of_an_own_report(candidates) -> None:
    await knob_store.set_knobs({"memoryRecallCandidates": candidates})
    await _reports(user=MATE)
    own = await add("one deploy note with many words about other matters", tier=REPORT)

    rows = await _recall(
        user_id=[OWNER, MATE], share_authorized_projects={OWNER: {PROJECT}, MATE: {PROJECT}}
    )

    assert [row["id"] for row in rows] == [own]


async def test_a_report_from_before_the_consent_takes_no_place_of_a_later_report() -> None:
    await _reports(ts=DAY.format(4))
    later = await add(
        "one deploy note with many words about other matters", tier=REPORT, ts=DAY.format(6)
    )

    rows = await _recall(agent_policy=policy(since=DAY.format(5)))

    assert [row["id"] for row in rows] == [later]


async def test_without_a_rerank_score_the_dense_rank_counts_every_row() -> None:
    await add("one deploy note with many words about other matters entirely", tier=REPORT)
    for content in (QUERY, f"{QUERY} now", f"{QUERY} again today"):
        await add(content, session=content)

    rows = await _recall(rerank=False)

    assert [row["tier"] for row in rows].index(REPORT) >= 2


async def test_tiers_without_agent_reports_run_no_report_search(recall_env) -> None:
    await add(QUERY, tier=REPORT)
    await add("turn")
    searched: list[tuple[str, ...]] = []
    real = recall_mod.lexical_search

    async def spy(*args: Any, **kwargs: Any) -> Any:
        searched.append(tuple(kwargs["tiers"]))
        return await real(*args, **kwargs)

    recall_env.setattr(recall_mod, "lexical_search", spy)

    rows = await _recall(tiers=["episodic"])

    assert [row["content"] for row in rows] == ["turn"]
    assert searched == [("episodic",)]


async def test_reports_have_searches_of_their_own_over_the_owner_only(recall_env) -> None:
    await add(QUERY, tier=REPORT)
    await _turns()
    calls: list[tuple[str, Any, bool]] = []
    for leg in ("lexical_search", "dense_search", "concept_search"):
        real = getattr(recall_mod, leg)

        async def spy(*args: Any, _real: Any = real, _leg: str = leg, **kwargs: Any) -> Any:
            calls.append((_leg, kwargs["user_id"], REPORT in kwargs["tiers"]))
            return await _real(*args, **kwargs)

        recall_env.setattr(recall_mod, leg, spy)

    await _recall(user_id=[OWNER, MATE], share_authorized_projects={OWNER: {PROJECT}})

    pool = [OWNER, MATE]
    assert sorted(calls, key=str) == sorted(
        [
            ("lexical_search", pool, False),
            ("lexical_search", OWNER, True),
            ("dense_search", pool, False),
            ("dense_search", OWNER, True),
            ("concept_search", pool, False),
        ],
        key=str,
    )


@pytest.mark.parametrize("leg", ["lexical_search", "dense_search"])
async def test_a_failed_report_search_keeps_the_other_rows(recall_env, leg) -> None:
    await add(QUERY, tier=REPORT)
    await _turns()
    real = getattr(recall_mod, leg)

    async def failing(*args: Any, **kwargs: Any) -> Any:
        if kwargs["tiers"] == [REPORT]:
            raise RuntimeError("report search failed")
        return await real(*args, **kwargs)

    recall_env.setattr(recall_mod, leg, failing)

    assert _turn_names(await _recall())[0] == _TURNS


@pytest.mark.parametrize("agent_policy", [None, policy(include=False)], ids=["none", "excluded"])
async def test_without_reports_each_search_runs_once_and_names_no_report(
    recall_env, agent_policy
) -> None:
    await _reports(3)
    await _turns()
    calls: list[tuple[str, tuple[str, ...]]] = []
    legs = ("lexical_search", "dense_search", "concept_search", "fetch_memories")
    for leg in legs:
        real = getattr(recall_mod, leg)

        async def spy(*args: Any, _real: Any = real, _leg: str = leg, **kwargs: Any) -> Any:
            calls.append((_leg, tuple(kwargs["tiers"])))
            return await _real(*args, **kwargs)

        recall_env.setattr(recall_mod, leg, spy)

    await _recall(agent_policy=agent_policy)

    assert sorted(leg for leg, _tiers in calls) == sorted(legs)
    assert all(REPORT not in tiers for _leg, tiers in calls)
