"""Visibility and rank of agent reports when ``recall()`` runs under a report policy."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.clients.embedder_client import get_embedder
from memtrunk_memory.retrieval import agent_recall
from memtrunk_memory.retrieval.agent_recall import NO_AGENT_ROWS, resolve_agent_policy
from memtrunk_memory.retrieval.recall import recall
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import PrincipalView
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from memtrunk_memory.shared.recall_suppression import RecallSuppressionScope
from tests.agent_recall_support import (
    DAY,
    MATE,
    OTHER,
    OWNER,
    PROJECT,
    QUERY,
    add,
    policy,
    set_scores,
)

REPORT = "agent_reported"
_NO_SCOPE = ProjectInjectScope(frozenset(), frozenset())


@pytest.fixture(autouse=True)
async def knobs(recall_env: pytest.MonkeyPatch) -> None:
    await knob_store.set_knobs(
        {
            "memorySessionVote": False,
            "memoryTemporalKBoost": 0,
            "memoryRecencyWeight": 0.0,
            "memoryAccessWeight": 0.0,
            "memoryMaxPerSession": 0,
            "memoryRowClassRawWeight": 1.0,
            "memoryRowClassDocWeight": 1.0,
        }
    )


async def _recall(**over: Any) -> list[dict[str, Any]]:
    args: dict[str, Any] = {"user_id": OWNER, "project": PROJECT, "agent_policy": policy()}
    return await recall(get_memory_sessionmaker(), query=QUERY, **(args | over))


def _contents(rows: list[dict[str, Any]]) -> list[str]:
    return sorted(row["content"] for row in rows)


@pytest.mark.parametrize("tiers", [None, [REPORT, "episodic"]])
@pytest.mark.parametrize("agent_policy", [None, NO_AGENT_ROWS], ids=["no-policy", "not-included"])
async def test_without_an_including_policy_no_report_takes_part(tiers, agent_policy) -> None:
    await add("own turn")
    report = await add("own report", tier=REPORT)
    pool: list[int] = []

    rows = await _recall(tiers=tiers, agent_policy=agent_policy, pool_out=pool)

    assert _contents(rows) == ["own turn"]
    assert all("agentType" not in row for row in rows)
    assert report not in pool


async def test_an_admitted_report_carries_the_subagent_type() -> None:
    await add("own turn")
    await add("own report", tier=REPORT, agent_type="explorer")
    await add("untyped report", tier=REPORT, agent_type=None)

    rows = await _recall()

    assert {row["content"]: row.get("agentType") for row in rows} == {
        "own turn": None,
        "own report": "explorer",
        "untyped report": None,
    }


async def test_the_type_of_another_users_report_row_is_not_read() -> None:
    memory_id = await add("own report", tier=REPORT)

    async with get_memory_sessionmaker()() as session:
        assert await agent_recall.agent_types(session, user_id=OWNER, memory_ids=[memory_id]) == {
            memory_id: "explorer"
        }
        assert await agent_recall.agent_types(session, user_id=MATE, memory_ids=[memory_id]) == {}


async def test_a_failed_type_read_keeps_the_rows(monkeypatch) -> None:
    await add("own report", tier=REPORT)

    async def failing(*args: Any, **kwargs: Any) -> dict[int, str | None]:
        raise RuntimeError("no table")

    monkeypatch.setattr(agent_recall, "agent_types", failing)
    rows = await _recall()

    assert _contents(rows) == ["own report"] and "agentType" not in rows[0]


async def test_a_share_pool_never_shows_the_report_of_a_teammate() -> None:
    await add("own report", tier=REPORT)
    await add("mate turn", user=MATE)
    await add("mate report", tier=REPORT, user=MATE)

    rows = await _recall(
        user_id=[OWNER, MATE], share_authorized_projects={OWNER: {PROJECT}, MATE: {PROJECT}}
    )

    assert _contents(rows) == ["mate turn", "own report"]


async def test_a_report_of_another_user_is_out_in_every_scope() -> None:
    await add("own report", tier=REPORT)
    await add("mate turn", user=MATE, project=OTHER)
    await add("mate report", tier=REPORT, user=MATE, project=OTHER)

    rows = await _recall(user_id=[OWNER, MATE], project=None)

    assert _contents(rows) == ["mate turn", "own report"]


async def test_a_report_of_another_project_is_out() -> None:
    await add("alpha report", tier=REPORT)
    await add("beta report", tier=REPORT, project=OTHER)

    assert _contents(await _recall(cross_project=False)) == ["alpha report"]


async def test_a_report_with_no_project_is_not_global_knowledge() -> None:
    await add("global rule", tier="semantic", project=None, kind="constraint")
    await add("stray report", tier=REPORT, project=None, kind="constraint")

    assert _contents(await _recall(cross_project=False)) == ["global rule"]


async def test_a_switched_off_project_stays_off() -> None:
    await add("alpha report", tier=REPORT)
    await add("beta report", tier=REPORT, project=OTHER)
    off = ProjectInjectScope(frozenset(), frozenset({OTHER}))

    assert _contents(await _recall(project=None, exclude_scope=off)) == ["alpha report"]


async def test_a_report_of_the_requesting_session_is_out() -> None:
    await add("this session report", tier=REPORT, session="now")
    await add("earlier report", tier=REPORT)

    assert _contents(await _recall(exclude_session_id="now")) == ["earlier report"]


@pytest.mark.parametrize(
    ("since", "expected"),
    [
        (None, ["after", "at", "before"]),
        (DAY.format(5), ["after", "at"]),
        ("2026-01-05T10:00:00+00:00", ["after", "at"]),
        ("not a time", []),
    ],
)
async def test_no_report_from_before_the_consent(since, expected) -> None:
    await add("before", tier=REPORT, ts=DAY.format(4))
    await add("at", tier=REPORT, ts=DAY.format(5))
    await add("after", tier=REPORT, ts=DAY.format(6))
    await add("turn", ts=DAY.format(1))

    rows = await _recall(agent_policy=policy(since=since))

    assert _contents(rows) == sorted([*expected, "turn"])


@pytest.mark.parametrize(
    ("weight", "order"),
    [
        (1.0, ["report", "turn a", "turn b", "turn c"]),
        (0.5, ["turn a", "report", "turn b", "turn c"]),
        (0.0, ["turn a", "turn b", "report", "turn c"]),
    ],
)
async def test_the_weight_moves_a_report_down(recall_env, weight, order) -> None:
    await add("report", tier=REPORT)
    for name in ("turn a", "turn b", "turn c"):
        await add(name)
    set_scores(recall_env, {"report": 5.0, "turn a": 4.0, "turn b": 1.0, "turn c": 0.0})

    rows = await _recall(agent_policy=policy(weight=weight))

    assert [row["content"] for row in rows] == order
    assert rows[order.index("report")]["score"] == pytest.approx(weight)


@pytest.mark.parametrize(
    ("logit", "min_score", "kept"),
    [
        (0.0, 0.5, True),
        (0.0, 0.5000001, False),
        (2.0, 1.0 / (1.0 + math.exp(-2.0)), True),
        (-9.0, 0.0, True),
    ],
)
async def test_a_report_needs_the_minimum_relevance(recall_env, logit, min_score, kept) -> None:
    await add("report", tier=REPORT)
    await add("turn")
    set_scores(recall_env, {"report": logit})

    rows = await _recall(agent_policy=policy(min_score=min_score))

    assert _contents(rows) == (["report", "turn"] if kept else ["turn"])


async def test_the_minimum_never_applies_to_a_turn(recall_env) -> None:
    await add("turn")
    set_scores(recall_env, {"turn": -9.0})

    assert _contents(await _recall(agent_policy=policy(min_score=1.0))) == ["turn"]


@pytest.mark.parametrize(("min_score", "kept"), [(0.99, True), (1.01, False)])
async def test_without_a_rerank_score_the_dense_score_counts(min_score, kept) -> None:
    await add(QUERY, tier=REPORT)

    rows = await _recall(rerank=False, agent_policy=policy(min_score=min_score))

    assert _contents(rows) == ([QUERY] if kept else [])


async def test_a_report_with_only_a_lexical_score_is_out() -> None:
    assert get_embedder() is not None
    await add("deploy tunnel report", tier=REPORT, embed=False)
    await add("deploy tunnel turn", embed=False)

    rows = await _recall(rerank=False)

    assert _contents(rows) == ["deploy tunnel turn"]


async def test_the_gate_runs_before_suppression(recall_env) -> None:
    turn = await add("turn")
    await add("weak report", tier=REPORT)
    set_scores(recall_env, {"weak report": -9.0})
    everything = RecallSuppressionScope(frozenset({str(turn)}))

    rows = await _recall(agent_policy=policy(min_score=0.5), suppress_scope=everything)

    assert _contents(rows) == ["turn"]


async def test_a_report_gives_no_session_vote(recall_env) -> None:
    await knob_store.set_knobs({"memorySessionVote": True, "memorySessionVoteMin": 2})
    await add("report one", tier=REPORT, session="s")
    await add("report two", tier=REPORT, session="s")
    await add("turn of s", session="s")
    set_scores(recall_env, {"report one": 5.0, "report two": 4.0, "turn of s": -5.0})

    rows = await _recall(k=2)

    assert [row["content"] for row in rows] == ["report one", "report two"]


def _view(**over: Any) -> PrincipalView:
    fields: dict[str, Any] = {
        "user_id": OWNER,
        "org_id": None,
        "open": True,
        "links": {},
        "scope": _NO_SCOPE,
        "agent_allowed": True,
        "agent_since": DAY.format(1),
    }
    return PrincipalView(**(fields | over))


def _environment(monkeypatch, *, auth: bool) -> None:
    monkeypatch.setattr(agent_recall, "get_settings", lambda: SimpleNamespace(auth_enabled=auth))


@pytest.mark.parametrize(
    "view",
    [
        None,
        _view(open=False),
        _view(agent_allowed=False),
        _view(agent_since=None),
    ],
    ids=["no-view", "memory-closed", "no-consent", "no-start"],
)
async def test_every_unknown_closes_the_policy(monkeypatch, view) -> None:
    await knob_store.set_knobs({"memoryAgentReportedRecallEnabled": True})
    _environment(monkeypatch, auth=True)

    assert resolve_agent_policy(OWNER, view) is NO_AGENT_ROWS


async def test_the_policy_reads_the_settings_and_the_consent(monkeypatch) -> None:
    await knob_store.set_knobs(
        {
            "memoryAgentReportedRecallEnabled": True,
            "memoryAgentReportedRecallWeight": 0.25,
            "memoryAgentReportedMinScore": 0.75,
        }
    )
    _environment(monkeypatch, auth=True)

    assert resolve_agent_policy(OWNER, _view()) == policy(
        weight=0.25, min_score=0.75, since=DAY.format(1)
    )


async def test_in_local_mode_the_setting_alone_decides(monkeypatch) -> None:
    _environment(monkeypatch, auth=False)
    assert resolve_agent_policy(OWNER, None) is NO_AGENT_ROWS

    await knob_store.set_knobs({"memoryAgentReportedRecallEnabled": True})

    assert resolve_agent_policy(OWNER, None) == policy()


async def test_a_setting_that_cannot_be_read_closes_the_policy(monkeypatch) -> None:
    def failing() -> bool:
        raise RuntimeError("no store")

    monkeypatch.setattr(agent_recall, "agent_reported_recall_enabled", failing)

    assert resolve_agent_policy(OWNER, _view()) is NO_AGENT_ROWS


def test_the_fingerprint_names_only_included_reports() -> None:
    assert NO_AGENT_ROWS.fingerprint_suffix() == ""
    assert policy(weight=0.5, min_score=0.75).fingerprint_suffix() == ";agentReports=0.5,0.75"


def test_a_policy_that_does_not_include_reports_admits_none() -> None:
    row = {"userId": OWNER, "denseScore": 1.0, "ts": DAY.format(2)}

    assert policy().admits(row) and not policy(include=False).admits(row)


async def test_a_weighed_down_report_gives_up_its_place(recall_env) -> None:
    await add("report", tier=REPORT)
    await add("turn")
    await add("filler")
    set_scores(recall_env, {"report": 5.0, "turn": 1.0, "filler": -1.0})

    rows = await _recall(k=1, agent_policy=policy(weight=0.0))

    assert _contents(rows) == ["turn"]


async def test_the_session_vote_adds_no_report() -> None:
    await knob_store.set_knobs({"memorySessionVote": True, "memorySessionVoteMin": 2})
    await add("turn one", session="s")
    await add("turn two", session="s")
    await add("report", tier=REPORT, session="s")

    rows = await _recall(agent_policy=policy(min_score=1.0))

    assert _contents(rows) == ["turn one", "turn two"]


async def test_the_time_window_sweep_adds_no_report() -> None:
    await knob_store.set_knobs({"memoryTemporalKBoost": 20})
    await add("turn", ts=DAY.format(2))
    await add("report", tier=REPORT, ts=DAY.format(2))

    rows = await recall(
        get_memory_sessionmaker(),
        user_id=OWNER,
        query="what did we deploy yesterday",
        now=DAY.format(3),
        project=PROJECT,
        agent_policy=policy(min_score=1.0),
    )

    assert _contents(rows) == ["turn"]


@pytest.mark.parametrize("logit", [-800.0, 800.0])
async def test_an_extreme_rerank_score_keeps_the_recall(recall_env, logit) -> None:
    await add("report", tier=REPORT)
    await add("turn")
    set_scores(recall_env, {"report": logit})

    rows = await _recall()

    assert "turn" in [row["content"] for row in rows]


async def test_a_report_with_no_number_as_its_score_stays_out(recall_env) -> None:
    await add("report", tier=REPORT)
    await add("turn")
    set_scores(recall_env, {"report": math.nan})

    assert [row["content"] for row in await _recall()] == ["turn"]
