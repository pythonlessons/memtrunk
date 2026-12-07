"""``memorySubagentRecallMode``: a nested subagent copies its parent ledger (seed), runs its own
recall (own), or gets a stable arm by agent id (ab).

The tests drive ``_build_recalled_memory`` with the real ledger, so the seed, the pin key and the
event rows are the ones that production builds. Only the gates, the recall and the renderer are
replaced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Request

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import recall_injection, subagent_recall
from memtrunk_memory.injection.subagent_recall import (
    NO_SUBAGENT,
    resolve_subagent_recall,
    subagent_recall_arm,
)
from memtrunk_memory.repositories import injection_event
from memtrunk_memory.shared.models import MemoryInjectionEvent
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.subagent_recall_support import (
    CHILD_FACT,
    CHILD_PIN,
    GRANDCHILD_FACT,
    PARENT_MARKER,
    PARENT_PIN,
    QUESTIONS,
    ROOT_MARKER,
    ROOT_PIN,
    SESSION,
    SIBLING_FACT,
    Env,
    build,
    ledger_keys,
    recorded_events,
    replay_text,
    request_body,
)


async def test_seed_mode_copies_the_parent_block_into_a_nested_child(env: Env) -> None:
    env.set_mode("seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    child = await build(
        "child",
        pin_key=CHILD_PIN,
        agent_id="agent-child",
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
    )
    assert env.recall.await_count == 1, "the child is seeded and never recalls"
    assert child is not None and PARENT_MARKER in replay_text(child)
    assert CHILD_FACT not in replay_text(child)


async def test_own_mode_runs_the_childs_own_recall_with_its_own_query(env: Env) -> None:
    env.set_mode("own")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    child = await build(
        "child", pin_key=CHILD_PIN, agent_id="agent-child", parent_pin_key=PARENT_PIN
    )
    assert env.recall.await_count == 2
    assert QUESTIONS["child"] in env.recall.await_args.kwargs["query"]
    assert child is not None and len(child.replay) == 1
    assert CHILD_FACT in replay_text(child)
    assert PARENT_MARKER not in replay_text(child)
    assert child.replay[0].turn_index == 0, "pinned at the child's own tail user turn"
    parent_ledger = ledger_module.get_ledger(user_id="u", pin_key=PARENT_PIN)
    assert parent_ledger is not None and len(parent_ledger.entries) == 1


@pytest.mark.parametrize(
    ("mode", "marker_expected"),
    [("own", False), ("seed", True)],
    ids=["own-never-leaks", "seed-control-leaks"],
)
async def test_the_parent_marker_reaches_the_child_only_in_seed_mode(
    env: Env, mode: str, marker_expected: bool
) -> None:
    """The ``seed`` case is the negative control. It must find the marker, so the ``own`` result
    is not an empty pass."""
    env.set_mode(mode)
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    for turns in (1, 2, 3):
        child = await build(
            "child",
            pin_key=CHILD_PIN,
            agent_id="agent-child",
            parent_pin_key=PARENT_PIN,
            turns=turns,
        )
        assert child is not None
        assert (PARENT_MARKER in json.dumps([e.text for e in child.replay])) is marker_expected


async def test_a_grandchild_in_own_mode_never_receives_the_childs_or_the_roots_text(
    env: Env,
) -> None:
    env.set_mode("own")
    grandchild_pin = f"{SESSION}:agent-grandchild"
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    await build("child", pin_key=CHILD_PIN, agent_id="agent-child", parent_pin_key=ROOT_PIN)
    for turns in (1, 2):
        grandchild = await build(
            "grandchild",
            pin_key=grandchild_pin,
            agent_id="agent-grandchild",
            parent_pin_key=CHILD_PIN,
            turns=turns,
        )
        assert grandchild is not None
        text = replay_text(grandchild)
        assert GRANDCHILD_FACT in text
        assert CHILD_FACT not in text and ROOT_MARKER not in text


async def test_two_parallel_siblings_in_own_mode_each_get_their_own_ledger_and_block(
    env: Env,
) -> None:
    env.set_mode("own")
    sibling_pin = f"{SESSION}:agent-sibling"
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    child = await build(
        "child", pin_key=CHILD_PIN, agent_id="agent-child", parent_pin_key=PARENT_PIN
    )
    sibling = await build(
        "sibling", pin_key=sibling_pin, agent_id="agent-sibling", parent_pin_key=PARENT_PIN
    )
    assert env.recall.await_count == 3
    assert CHILD_FACT in replay_text(child) and SIBLING_FACT not in replay_text(child)
    assert SIBLING_FACT in replay_text(sibling) and CHILD_FACT not in replay_text(sibling)
    assert ledger_keys() == {PARENT_PIN, CHILD_PIN, sibling_pin}


async def test_with_the_split_on_own_mode_keeps_the_given_pin_key(env: Env) -> None:
    env.set_mode("own")
    await build("child", pin_key=CHILD_PIN, agent_id="agent-child")
    assert ledger_keys() == {CHILD_PIN}


async def test_split_off_own_mode_gives_the_child_the_session_agent_key_and_keeps_the_parents(
    env: Env,
) -> None:
    """With the split off every pin key is the plain session id, so the parent and the child
    would share one ledger. The own arm moves the child to ``<session_id>:<agent_id>``."""
    env.set_mode("own")
    first = await build("parent", pin_key=SESSION, agent_id=None)
    child = await build("child", pin_key=SESSION, agent_id="agent-child", parent_pin_key=SESSION)
    parent_next = await build("parent", pin_key=SESSION, agent_id=None, turns=2)
    assert ledger_keys() == {SESSION, CHILD_PIN}
    assert CHILD_FACT in replay_text(child) and PARENT_MARKER not in replay_text(child)
    assert env.recall.await_count == 2, "the parent's next request replays and does not recall"
    assert parent_next.replay == first.replay and PARENT_MARKER in replay_text(parent_next)


async def test_split_off_seed_mode_shares_the_key_for_one_conversation(env: Env) -> None:
    """Two requests of ONE conversation share the key and the ledger. This test sends the parent
    body for both calls, so it cannot show what a child with its own first message does. The test
    ``test_split_off_seed_mode_resets_the_shared_ledger_for_a_child_with_its_own_message``
    covers that case."""
    env.set_mode("seed")
    first = await build("parent", pin_key=SESSION, agent_id="agent-parent")
    second = await build(
        "parent", pin_key=SESSION, agent_id="agent-child", parent_pin_key=SESSION, turns=2
    )
    assert env.recall.await_count == 1, "one shared ledger, one eager recall for the pair"
    assert second.replay == first.replay
    assert ledger_keys() == {SESSION}


async def test_split_off_seed_mode_resets_the_shared_ledger_for_a_child_with_its_own_message(
    env: Env,
) -> None:
    """``seed`` is the opt-in mode. A child that shares the root session key resets the shared
    ledger when its first message differs, because the ledger fails validation. The child recalls
    for itself. The parent's next request recalls again instead of replaying."""
    env.set_mode("seed")
    first = await build("parent", pin_key=SESSION, agent_id=None)
    child = await build("child", pin_key=SESSION, agent_id="agent-child", parent_pin_key=SESSION)
    assert env.recall.await_count == 2, "the child recalls for itself"
    assert CHILD_FACT in replay_text(child) and PARENT_MARKER not in replay_text(child)
    assert ledger_keys() == {SESSION}
    shared = ledger_module.peek_ledger(user_id="u", pin_key=SESSION)
    assert CHILD_FACT in "".join(e.text for e in shared.entries), "the parent ledger is gone"

    parent_next = await build("parent", pin_key=SESSION, agent_id=None, turns=2)
    assert env.recall.await_count == 3, "the parent recalls again"
    assert parent_next.replay != first.replay and CHILD_FACT not in replay_text(parent_next)


async def test_the_childs_pinned_block_bytes_are_identical_on_requests_two_and_three(
    env: Env,
) -> None:
    env.set_mode("own")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    results = [
        await build(
            "child",
            pin_key=CHILD_PIN,
            agent_id="agent-child",
            parent_pin_key=PARENT_PIN,
            turns=turns,
        )
        for turns in (1, 2, 3)
    ]
    assert env.recall.await_count == 2, "the child recalls once, then replays"
    assert CHILD_FACT in replay_text(results[1])
    assert results[1].replay == results[2].replay


async def test_a_request_with_no_session_id_keeps_the_given_pin_key_in_own_mode(
    env: Env,
) -> None:
    env.set_mode("own")
    await build("child", pin_key="legacy-pin", agent_id="agent-child", session_id=None)
    assert ledger_keys() == {"legacy-pin"}


def test_the_arm_is_stable_and_splits_close_to_half() -> None:
    assert len({subagent_recall_arm("agent-fixed") for _ in range(20)}) == 1
    arms = [subagent_recall_arm(f"agent-{i}") for i in range(200)]
    own_share = arms.count("own") / len(arms)
    assert 0.35 <= own_share <= 0.65 and set(arms) == {"own", "seed"}


@pytest.mark.parametrize(
    ("agent_id", "arm"),
    [
        ("ab", "own"),
        ("a", "own"),
        ("agent-parent", "own"),
        ("agent-x", "seed"),
        ("agent-child", "seed"),
    ],
)
def test_the_arm_matches_pinned_vectors(agent_id: str, arm: str) -> None:
    assert subagent_recall_arm(agent_id) == arm


def test_the_arm_digest_uses_a_memtrunk_person_string_and_no_regex() -> None:
    source = Path(subagent_recall.__file__).read_text(encoding="utf-8")
    assert 'b"mt-subrecall-v1"' in source
    assert "import re" not in source


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("seed", ("seed", False)), ("own", ("own", True)), ("bogus", ("own", True))],
)
def test_resolve_follows_the_mode(env: Env, mode: str, expected: tuple[str, bool]) -> None:
    env.set_mode(mode)
    result = resolve_subagent_recall("agent-1")
    assert (result.label, result.own) == expected


def test_resolve_ab_labels_follow_the_arm(env: Env) -> None:
    env.set_mode("ab")
    for i in range(20):
        agent_id = f"agent-{i}"
        arm = subagent_recall_arm(agent_id)
        result = resolve_subagent_recall(agent_id)
        assert (result.label, result.own) == (f"ab:{arm}", arm == "own")


@pytest.mark.parametrize("mode", ["seed", "own", "ab"])
@pytest.mark.parametrize("agent_id", [None, ""])
def test_a_request_without_an_agent_id_never_reads_the_mode(
    env: Env, monkeypatch: pytest.MonkeyPatch, mode: str, agent_id: str | None
) -> None:
    env.set_mode(mode)
    read = MagicMock(side_effect=AssertionError("the mode must not be read"))
    monkeypatch.setattr(subagent_recall, "subagent_recall_mode", read)
    assert resolve_subagent_recall(agent_id) == NO_SUBAGENT
    assert (NO_SUBAGENT.label, NO_SUBAGENT.own) == (None, False)
    read.assert_not_called()


@pytest.mark.parametrize("gate", ["injection_off", "project_gate_off", "no_attribution_session"])
async def test_the_mode_is_never_read_before_the_gate_chain_passes(
    env: Env, monkeypatch: pytest.MonkeyPatch, gate: str
) -> None:
    m = recall_injection
    env.set_mode("own")
    reads = MagicMock(side_effect=resolve_subagent_recall)
    monkeypatch.setattr(m, "resolve_subagent_recall", reads)
    monkeypatch.setattr(m, "memory_injection_enabled", lambda: gate != "injection_off")
    monkeypatch.setattr(
        m, "_project_memory_enabled", AsyncMock(return_value=gate != "project_gate_off")
    )
    body = request_body("child")
    result = await m._build_recalled_memory(
        Request({"type": "http"}),
        lambda: QUESTIONS["child"],
        "u",
        "/repo",
        pin_key=CHILD_PIN,
        session_id=SESSION,
        messages=body["messages"],
        attribution_session_id=None if gate == "no_attribution_session" else SESSION,
        agent_id="agent-child",
    )
    assert result is None
    assert reads.call_count == 0


async def test_ab_mode_applies_the_arm_per_agent_id_through_the_request_path(env: Env) -> None:
    env.set_mode("ab")
    own_id = next(f"a-{i}" for i in range(200) if subagent_recall_arm(f"a-{i}") == "own")
    seed_id = next(f"a-{i}" for i in range(200) if subagent_recall_arm(f"a-{i}") == "seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    own = await build(
        "child", pin_key=f"{SESSION}:{own_id}", agent_id=own_id, parent_pin_key=PARENT_PIN
    )
    seed = await build(
        "sibling", pin_key=f"{SESSION}:{seed_id}", agent_id=seed_id, parent_pin_key=PARENT_PIN
    )
    assert PARENT_MARKER not in replay_text(own) and CHILD_FACT in replay_text(own)
    assert PARENT_MARKER in replay_text(seed)


async def test_a_seeded_child_writes_one_counts_only_seeded_event_in_seed_mode(
    env: Env,
) -> None:
    env.set_mode("seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    child = await build(
        "child",
        pin_key=CHILD_PIN,
        agent_id="agent-child",
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
    )
    await build(
        "child",
        pin_key=CHILD_PIN,
        agent_id="agent-child",
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
        turns=2,
    )
    events = await recorded_events()
    assert len(events) == 2, "one parent event and one seeded row, not one per child turn"
    parent_event, seeded = events
    assert parent_event.outcome != "seeded" and seeded.outcome == "seeded"
    assert (parent_event.subagentRecallMode, parent_event.recallOrigin) == ("seed", "own")
    assert (seeded.subagentRecallMode, seeded.recallOrigin) == ("seed", "seed")
    assert (seeded.agentId, seeded.parentAgentId, seeded.sessionId) == (
        "agent-child",
        "agent-parent",
        SESSION,
    )
    assert seeded.renderedIds == [] and seeded.renderedChars == []
    assert seeded.candidateIds == [] and seeded.candidateScores == [] and seeded.poolIds == []
    assert seeded.topRelevance is None and seeded.configFingerprint is None
    assert seeded.injectedChars == sum(len(e.text) + len(e.directive) for e in child.replay)
    assert seeded.rowCount >= 1


async def test_the_seeded_event_counts_come_from_the_ledger_at_schedule_time(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.set_mode("seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    real_schedule = recall_injection._schedule
    at_schedule: dict[str, int] = {}

    def schedule_then_grow(factory: Any) -> None:
        ledger = ledger_module._ledgers[("u", CHILD_PIN)]
        at_schedule["rows"] = len(ledger.seen_ids)
        at_schedule["chars"] = sum(len(e.text) + len(e.directive) for e in ledger.entries)
        real_schedule(factory)
        ledger.entries.append(
            ledger_module.LedgerEntry(turn_index=99, role="user", turn_hash="late", text="L" * 500)
        )
        ledger.seen_ids.update({10**6, 10**6 + 1})

    monkeypatch.setattr(recall_injection, "_schedule", schedule_then_grow)
    await build(
        "child",
        pin_key=CHILD_PIN,
        agent_id="agent-child",
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
    )
    (seeded,) = [e for e in await recorded_events() if e.outcome == "seeded"]
    assert at_schedule["rows"] >= 1
    assert (seeded.rowCount, seeded.injectedChars) == (at_schedule["rows"], at_schedule["chars"])


async def test_the_seeded_event_carries_the_ab_label_in_ab_mode(env: Env) -> None:
    env.set_mode("ab")
    seed_id = next(f"a-{i}" for i in range(200) if subagent_recall_arm(f"a-{i}") == "seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    await build(
        "sibling", pin_key=f"{SESSION}:{seed_id}", agent_id=seed_id, parent_pin_key=PARENT_PIN
    )
    seeded = [e for e in await recorded_events() if e.outcome == "seeded"]
    assert len(seeded) == 1
    assert (seeded[0].subagentRecallMode, seeded[0].recallOrigin) == ("ab:seed", "seed")


async def test_an_own_recall_event_records_the_mode_and_the_own_origin(env: Env) -> None:
    env.set_mode("own")
    await build("child", pin_key=CHILD_PIN, agent_id="agent-child")
    (event,) = await recorded_events()
    assert event.outcome != "seeded"
    assert (event.subagentRecallMode, event.recallOrigin) == ("own", "own")


async def test_a_request_without_an_agent_id_records_null_mode_columns(env: Env) -> None:
    env.set_mode("own")
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    (event,) = await recorded_events()
    assert (event.subagentRecallMode, event.recallOrigin) == (None, None)


async def test_a_seed_attempt_with_no_parent_ledger_writes_no_seeded_event(env: Env) -> None:
    env.set_mode("seed")
    await build("child", pin_key=CHILD_PIN, agent_id="agent-child", parent_pin_key=PARENT_PIN)
    events = await recorded_events()
    assert [e.outcome for e in events] != ["seeded"]
    assert all(e.outcome != "seeded" for e in events)
    assert env.recall.await_count == 1


async def test_the_event_repository_stores_the_two_columns(db_engine_concurrent) -> None:
    async with get_memory_sessionmaker()() as session:
        event_id = await injection_event.record(
            session,
            ts="2026-12-03T10:00:00.000Z",
            correlation_id="c1",
            user_id="u",
            session_id="s",
            agent_id="a",
            parent_agent_id="p",
            project="/repo",
            outcome=injection_event.SEEDED_OUTCOME,
            top_relevance=None,
            row_count=1,
            injected_chars=4,
            candidate_ids=[],
            candidate_scores=[],
            candidate_dense_scores=[],
            rendered_ids=[],
            pool_ids=[],
            config_fingerprint=None,
            subagent_recall_mode="ab:seed",
            recall_origin="seed",
        )
        await session.commit()
        stored = await session.get(MemoryInjectionEvent, event_id)
    assert stored is not None
    assert (stored.outcome, stored.subagentRecallMode, stored.recallOrigin) == (
        "seeded",
        "ab:seed",
        "seed",
    )


async def _store_event(session: Any, *, ts: str, outcome: str, session_id: str = "s") -> int:
    return await injection_event.record(
        session,
        ts=ts,
        correlation_id=None,
        user_id="u",
        session_id=session_id,
        agent_id="a",
        parent_agent_id=None,
        project=None,
        outcome=outcome,
        top_relevance=None,
        row_count=0,
        injected_chars=0,
        candidate_ids=[],
        candidate_scores=[],
        candidate_dense_scores=[],
        rendered_ids=[],
        pool_ids=[],
        config_fingerprint=None,
    )


async def test_the_unscored_selector_skips_the_seeded_event(db_engine_concurrent) -> None:
    async with get_memory_sessionmaker()() as session:
        kept = await _store_event(session, ts="2026-12-03T10:00:00.000Z", outcome="injected")
        await _store_event(session, ts="2026-12-03T10:00:01.000Z", outcome="seeded")
        await session.commit()
        selected = await injection_event.select_unscored(session, limit=10)
    assert [event.id for event in selected] == [kept]


async def test_the_next_event_lookup_skips_the_seeded_event(db_engine_concurrent) -> None:
    async with get_memory_sessionmaker()() as session:
        first = await _store_event(session, ts="2026-12-03T10:00:00.000Z", outcome="injected")
        await _store_event(session, ts="2026-12-03T10:00:01.000Z", outcome="seeded")
        later = await _store_event(session, ts="2026-12-03T10:00:02.000Z", outcome="injected")
        await session.commit()
        events = list(await injection_event.select_unscored(session, limit=10))
        next_ts = await injection_event.select_next_event_ts(
            session, events, horizon_ts="2026-12-03T11:00:00.000Z"
        )
    assert next_ts == {first: "2026-12-03T10:00:02.000Z"}
    assert later not in next_ts
