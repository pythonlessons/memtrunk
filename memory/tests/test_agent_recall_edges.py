"""Agent reports at the edges of ``recall()``: the chunk search, the suppression fallback, the
session vote, the requesting session and the time limit of the report search.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import update

from memtrunk_memory.clients.embedder_client import get_embedder
from memtrunk_memory.repositories import session_memory as sm_repo
from memtrunk_memory.repositories.session_memory import dense_search, replace_chunks
from memtrunk_memory.retrieval.recall import recall
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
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
from tests.test_recall_leg_bounds import _fake_sm, _LegSession

REPORT = "agent_reported"


@pytest.fixture(autouse=True)
async def knobs(recall_env: pytest.MonkeyPatch) -> None:
    await knob_store.set_knobs(
        {
            "memoryChunkingEnabled": True,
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


async def _chunk(memory_id: int, *, user: str = OWNER, project: str = PROJECT) -> None:
    """Give the row one chunk that matches the query, as the chunk backfill does for a long row."""
    embedder = get_embedder()
    assert embedder is not None
    async with get_memory_sessionmaker()() as db:
        await replace_chunks(
            db,
            memory_id=memory_id,
            chunks=[(0, QUERY, embedder.embed_documents([QUERY])[0])],
            embedding_model="fake",
            user_id=user,
            project=project,
        )
        await db.commit()


async def test_the_chunk_search_never_brings_in_the_report_of_a_teammate() -> None:
    report = await add("mate report", tier=REPORT, user=MATE)
    await _chunk(report, user=MATE)
    await add("own turn")
    pool: list[int] = []

    rows = await _recall(
        user_id=[OWNER, MATE],
        share_authorized_projects={OWNER: {PROJECT}, MATE: {PROJECT}},
        pool_out=pool,
    )

    # Only the chunk search reads the reports of a teammate, so the pool shows that it did.
    assert report in pool
    assert _contents(rows) == ["own turn"]


async def _before_the_consent() -> dict[str, Any]:
    await _chunk(await add("report", tier=REPORT, ts=DAY.format(2)))
    return {"agent_policy": policy(since=DAY.format(5))}


async def _below_the_minimum() -> dict[str, Any]:
    await _chunk(await add("report", tier=REPORT))
    return {"agent_policy": policy(min_score=0.9)}


async def _of_another_project() -> dict[str, Any]:
    await _chunk(await add("report", tier=REPORT, project=OTHER), project=OTHER)
    return {"cross_project": False}


async def _of_a_switched_off_project() -> dict[str, Any]:
    await _chunk(await add("report", tier=REPORT, project=OTHER), project=OTHER)
    off = ProjectInjectScope(frozenset(), frozenset({OTHER}))
    return {"project": None, "exclude_scope": off}


async def _superseded() -> dict[str, Any]:
    report = await add("report", tier=REPORT)
    await _chunk(report)
    async with get_memory_sessionmaker()() as db:
        await db.execute(
            update(SessionMemory).where(SessionMemory.id == report).values(isLatest=False)
        )
        await db.commit()
    return {}


async def _without_a_policy() -> dict[str, Any]:
    await _chunk(await add("report", tier=REPORT))
    return {"agent_policy": None}


@pytest.mark.parametrize(
    "arrange",
    [
        _before_the_consent,
        _below_the_minimum,
        _of_another_project,
        _of_a_switched_off_project,
        _superseded,
        _without_a_policy,
    ],
)
async def test_a_chunked_report_passes_no_other_rule_of_the_gate(arrange) -> None:
    await add("turn", project=PROJECT)

    over = await arrange()

    assert _contents(await _recall(**over)) == ["turn"]


@pytest.mark.parametrize("report_suppressed", [False, True], ids=["report-kept", "report-dropped"])
async def test_an_admitted_report_leaves_the_suppression_fallback(report_suppressed) -> None:
    turn = await add("turn")
    report = await add("report", tier=REPORT)
    ids = {turn, report} if report_suppressed else {turn}
    scope = RecallSuppressionScope(frozenset(map(str, ids)))

    rows = await _recall(suppress_scope=scope)

    assert _contents(rows) == (["turn"] if report_suppressed else ["report", "turn"])
    assert _contents(await _recall(suppress_scope=scope, agent_policy=None)) == ["turn"]


async def test_suppressed_reports_come_back_when_there_is_no_other_row() -> None:
    report = await add("report", tier=REPORT)

    rows = await _recall(suppress_scope=RecallSuppressionScope(frozenset({str(report)})))

    assert _contents(rows) == ["report"]


async def test_a_report_takes_no_place_in_the_session_vote_window(recall_env) -> None:
    await knob_store.set_knobs(
        {"memorySessionVote": True, "memorySessionVoteMin": 2, "memorySessionVoteSessions": 1}
    )
    scores = {"report a": 5.0, "report b": 4.5, "report c": 4.0}
    for number, content in enumerate(scores):
        await add(content, tier=REPORT, session=f"report-{number}")
    for content in ("turn a", "turn b", "turn c"):
        await add(content, session="s")
    set_scores(recall_env, scores | {"turn a": 3.0, "turn b": 2.0, "turn c": -5.0})

    rows = await _recall(k=5)

    assert _contents(rows) == sorted([*scores, "turn a", "turn b", "turn c"])


async def test_a_report_of_the_requesting_session_takes_no_place(recall_env) -> None:
    await add("own session report", tier=REPORT, session="now")
    await add("turn a")
    await add("turn b")
    set_scores(recall_env, {"own session report": 5.0, "turn a": 2.0, "turn b": 1.0})

    rows = await _recall(k=2, exclude_session_id="now")

    assert _contents(rows) == ["turn a", "turn b"]


async def test_an_old_report_of_the_requesting_session_never_comes_back() -> None:
    await add("own session report", tier=REPORT, session="now")

    rows = await _recall(exclude_session_id="now", now=DAY.format(3))

    assert rows == []


@pytest.mark.parametrize(
    ("tiers", "bounded"), [([REPORT], True), (["episodic"], False), (None, False)]
)
async def test_only_the_report_search_takes_the_side_search_time_limit(
    monkeypatch, tiers, bounded
) -> None:
    async def no_gucs(session: Any) -> None:
        return None

    monkeypatch.setattr(sm_repo, "_apply_hnsw_scan_gucs", no_gucs)
    session = _LegSession()

    await dense_search(
        _fake_sm(session), user_id=OWNER, query_vector=[0.0] * 384, embedding_model="m", tiers=tiers
    )

    limit = f"SET LOCAL statement_timeout = {sm_repo._RECALL_SIDE_LEG_TIMEOUT_MS}"
    # The limit comes first, so it also bounds the count that picks the plan.
    *before, count, _search = session.sql
    assert before == ([limit] if bounded else []) and "count(*)" in count
    assert "session_memory" in session.sql[-1]
