"""The own-session fallback of ``recall`` can limit itself to the requester's own rows.

The root and its subagents share one ``sessionId``. The strict self-exclusion drop removes all of
their rows. When nothing else survives, the fallback re-admits own-session rows older than the age
cut-off. With ``agent_scoped_readmit`` it re-admits only rows the requester wrote.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.injection.loop_reading import execute_service_hop, run_hop
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared.memory_service_wire import (
    HopServiceRequest,
    RecallServiceResponse,
    WireFormatError,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

NOW = "2026-09-30T12:00:00Z"
AGED = "2026-09-30T10:00:00Z"
YOUNG = "2026-09-30T11:55:00Z"
OWN = "own-session"
CHILD = "agent-a"
OTHER_CHILD = "agent-b"


@pytest.fixture(autouse=True)
def providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    monkeypatch.setattr(recall_mod, "effective_session_vote", lambda: False)
    monkeypatch.setattr(recall_mod, "effective_temporal_k_boost", lambda: 0)
    yield
    reset_models_for_testing()
    reset_settings_caches()


def _row(
    content_id: int, *, ts: str = AGED, agent_id: str | None = None, kind: str | None = None
) -> dict[str, Any]:
    return {
        "sessionContentId": content_id,
        "userId": "u1",
        "sessionId": OWN,
        "ts": ts,
        "role": "user",
        "content": f"postgres storage note {content_id}",
        "embedding": None,
        "importance": None,
        "concepts": None,
        "enrichedAt": "2026-07-11T00:00:00.000Z",
        "project": "p",
        "tier": "episodic",
        "agentId": agent_id,
        "sessionKind": kind,
    }


async def _seed(db_session, *rows: dict[str, Any]) -> dict[int, int]:
    """Insert *rows* and map each ``sessionContentId`` to its memory id."""
    ids = await insert_memories(db_session, list(rows))
    await db_session.commit()
    return {row["sessionContentId"]: memory_id for row, memory_id in zip(rows, ids, strict=True)}


async def _recalled(**overrides: Any) -> set[int]:
    rows = await recall_mod.recall(
        get_memory_sessionmaker(),
        user_id="u1",
        query="postgres storage",
        project="p",
        now=NOW,
        max_per_session=0,
        exclude_session_id=OWN,
        **overrides,
    )
    return {row["id"] for row in rows}


async def test_an_own_child_never_gets_aged_root_rows(db_session):
    await _seed(db_session, _row(1), _row(2, kind="interactive"))
    assert await _recalled(requester_agent_id=CHILD, agent_scoped_readmit=True) == set()


async def test_an_own_child_gets_back_its_own_aged_row(db_session):
    ids = await _seed(
        db_session,
        _row(1),
        _row(2, agent_id=CHILD, kind="subagent"),
        _row(3, agent_id=OTHER_CHILD, kind="subagent"),
    )
    assert await _recalled(requester_agent_id=CHILD, agent_scoped_readmit=True) == {ids[2]}


async def test_a_root_request_excludes_an_aged_subagent_row_and_keeps_an_aged_root_row(db_session):
    ids = await _seed(
        db_session, _row(1, kind="interactive"), _row(2, agent_id=CHILD, kind="subagent")
    )
    assert await _recalled(agent_scoped_readmit=True) == {ids[1]}


async def test_a_subagent_row_with_no_agent_id_reaches_neither_an_own_child_nor_the_root(
    db_session,
):
    ids = await _seed(db_session, _row(1, kind="subagent"), _row(2, kind="interactive"))
    assert await _recalled(requester_agent_id=CHILD, agent_scoped_readmit=True) == set()
    assert await _recalled(agent_scoped_readmit=True) == {ids[2]}


async def test_a_row_with_no_agent_id_and_no_kind_belongs_to_the_root_only(db_session):
    ids = await _seed(db_session, _row(1))
    assert await _recalled(requester_agent_id=CHILD, agent_scoped_readmit=True) == set()
    assert await _recalled(agent_scoped_readmit=True) == {ids[1]}


async def test_a_row_with_an_agent_id_is_never_a_root_row_whatever_its_kind(db_session):
    ids = await _seed(db_session, _row(1, agent_id=CHILD, kind="interactive"), _row(2))
    assert await _recalled(agent_scoped_readmit=True) == {ids[2]}


async def test_young_rows_never_come_back_for_either_requester(db_session):
    await _seed(db_session, _row(1, ts=YOUNG), _row(2, ts=YOUNG, agent_id=CHILD, kind="subagent"))
    assert await _recalled(requester_agent_id=CHILD, agent_scoped_readmit=True) == set()
    assert await _recalled(agent_scoped_readmit=True) == set()


async def test_without_the_flag_every_aged_own_session_row_comes_back(db_session):
    ids = await _seed(
        db_session, _row(1), _row(2, agent_id=CHILD, kind="subagent"), _row(3, ts=YOUNG)
    )
    expected = {ids[1], ids[2]}
    assert await _recalled() == expected
    assert await _recalled(requester_agent_id=CHILD) == expected


async def test_the_fallback_still_waits_for_an_empty_strict_drop(db_session):
    other = {**_row(2, kind="interactive"), "sessionId": "other-session"}
    ids = await _seed(db_session, _row(1, agent_id=CHILD, kind="subagent"), other)
    assert await _recalled(requester_agent_id=CHILD, agent_scoped_readmit=True) == {ids[2]}


async def test_recall_returns_rows_without_the_internal_agent_keys(db_session):
    await _seed(db_session, _row(1, agent_id=CHILD, kind="subagent"))
    rows = await recall_mod.recall(
        get_memory_sessionmaker(),
        user_id="u1",
        query="postgres storage",
        project="p",
        now=NOW,
        max_per_session=0,
    )
    assert rows
    assert all("agentId" not in row and "sessionKind" not in row for row in rows)


async def test_a_session_vote_row_of_a_subagent_never_reaches_the_root(db_session, monkeypatch):
    monkeypatch.setattr(recall_mod, "get_embedder", lambda: None)
    monkeypatch.setattr(recall_mod, "effective_session_vote", lambda: True)
    monkeypatch.setattr(recall_mod, "effective_session_vote_min", lambda: 2)
    monkeypatch.setattr(recall_mod, "effective_session_vote_extra", lambda: 10)
    subagent = {**_row(3, agent_id=CHILD, kind="subagent"), "content": "unrelated voted turn"}
    ids = await _seed(db_session, _row(1), _row(2), subagent | {"importance": 0.9})
    rows = await recall_mod.recall(
        get_memory_sessionmaker(),
        user_id="u1",
        query="postgres storage",
        project="p",
        now=NOW,
        max_per_session=0,
        exclude_session_id=OWN,
        agent_scoped_readmit=True,
    )
    assert {row["id"] for row in rows} == {ids[1], ids[2]}


async def test_a_temporal_boost_row_of_a_subagent_never_reaches_the_root(db_session, monkeypatch):
    monkeypatch.setattr(recall_mod, "get_embedder", lambda: None)
    monkeypatch.setattr(recall_mod, "effective_temporal_k_boost", lambda: 10)
    subagent = {**_row(3, agent_id=CHILD, kind="subagent"), "content": "unrelated temporal turn"}
    ids = await _seed(db_session, _row(1), _row(2), subagent)
    rows = await recall_mod.recall(
        get_memory_sessionmaker(),
        user_id="u1",
        query="postgres storage today",
        project="p",
        now=NOW,
        max_per_session=0,
        exclude_session_id=OWN,
        agent_scoped_readmit=True,
    )
    assert {row["id"] for row in rows} == {ids[1], ids[2]}


async def _hop(**overrides: Any) -> str | None:
    return await run_hop(
        get_memory_sessionmaker(),
        user_id="u1",
        query="postgres storage",
        project="p",
        now=NOW,
        seen_ids=set(),
        exclude_session_id=OWN,
        **overrides,
    )


async def test_a_hop_from_an_own_child_applies_the_same_rule(db_session):
    await _seed(db_session, _row(1))
    assert await _hop(requester_agent_id=CHILD, agent_scoped_readmit=True) is None
    assert await _hop() is not None


async def test_a_hop_from_an_own_child_reads_back_its_own_row(db_session):
    await _seed(db_session, _row(1), _row(2, agent_id=CHILD, kind="subagent"))
    hop = await _hop(requester_agent_id=CHILD, agent_scoped_readmit=True)
    assert hop is not None
    assert "note 2" in hop
    assert "note 1" not in hop


async def test_a_service_hop_carries_the_two_wire_fields_into_the_rule(db_session):
    await _seed(db_session, _row(1))
    base = {"user_id": "u1", "query": "postgres storage", "project": "p", "now": NOW}
    base |= {"exclude_session_id": OWN}
    scoped = HopServiceRequest.from_wire_dict(
        base | {"requester_agent_id": CHILD, "agent_scoped_readmit": True}
    )
    assert (await execute_service_hop(scoped)).rendered is None
    legacy = HopServiceRequest.from_wire_dict(base)
    assert legacy.requester_agent_id is None
    assert legacy.agent_scoped_readmit is False
    assert (await execute_service_hop(legacy)).rendered is not None


@pytest.mark.parametrize(
    ("field", "value"), [("requester_agent_id", 7), ("agent_scoped_readmit", "yes")]
)
def test_the_wire_rejects_a_mistyped_rule_field(field, value):
    hop = {"user_id": "u1", "query": "q", field: value}
    with pytest.raises(WireFormatError):
        HopServiceRequest.from_wire_dict(hop)
    loop = {"user_id": "u1", "max_hops": 2, "exclude_scope": {}, field: value}
    with pytest.raises(WireFormatError):
        RecallServiceResponse.from_wire_dict({"loop": loop})


def test_the_recall_response_accepts_the_rule_fields_on_the_loop():
    loop = {
        "user_id": "u1",
        "max_hops": 2,
        "exclude_scope": {},
        "requester_agent_id": CHILD,
        "agent_scoped_readmit": True,
    }
    assert RecallServiceResponse.from_wire_dict({"loop": loop}).loop == loop
