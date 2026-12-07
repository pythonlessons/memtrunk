"""Under ``own`` and the ``own`` arm of ``ab`` no path gives a subagent the root agent's block.

The tests drive ``_build_recalled_memory`` with the real ledger. The side-request tests send a fork
that carries the root history, because that is the one request shape that can validate against the
root ledger. ``seed`` is the opt-in mode: the tests that name it set it explicitly and document what
it does.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from memtrunk_memory.injection import recall_injection, subagent_recall
from memtrunk_memory.injection.subagent_recall import resolve_subagent_recall, subagent_recall_arm
from tests.subagent_recall_support import (
    CHILD_FACT,
    CHILD_PIN,
    PARENT_MARKER,
    PARENT_PIN,
    QUESTIONS,
    ROOT_MARKER,
    ROOT_PIN,
    SESSION,
    Env,
    build,
    ledger_keys,
    ledger_state,
    replay_text,
    request_body,
)

SIDE_REQUEST = "Describe your most recent action in 3-5 words"
OWN_AGENT = next(f"a-{i}" for i in range(200) if subagent_recall_arm(f"a-{i}") == "own")
SEED_AGENT = next(f"a-{i}" for i in range(200) if subagent_recall_arm(f"a-{i}") == "seed")
SPLITS = pytest.mark.parametrize("split", [False, True], ids=["split-off", "split-on"])
PARENT_HEADER = pytest.mark.parametrize(
    "parent_header", [False, True], ids=["no-parent-header", "parent-header"]
)


def _fork(history_of: str, last_user: str | None = None) -> list[dict[str, Any]]:
    """A request that carries *history_of*'s first user turn, then one more exchange."""
    first = request_body(history_of)["messages"]
    final = {"type": "text", "text": last_user or QUESTIONS[history_of]}
    return [
        *first,
        {"role": "assistant", "content": [{"type": "text", "text": "working"}]},
        {"role": "user", "content": [final]},
    ]


def _keys(agent_id: str, split: bool, parent_header: bool) -> dict[str, str | None]:
    """The pin key and parent key the gateway sends for *agent_id*."""
    if split:
        return {
            "pin_key": f"{SESSION}:{agent_id}",
            "parent_pin_key": PARENT_PIN if parent_header else None,
        }
    return {"pin_key": SESSION, "parent_pin_key": SESSION if parent_header else None}


@SPLITS
@pytest.mark.parametrize("mode", ["own", "ab"])
async def test_a_forked_context_child_never_receives_the_root_block_under_own(
    env: Env, mode: str, split: bool
) -> None:
    agent = OWN_AGENT if mode == "ab" else "agent-child"
    env.set_mode(mode)
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    root_ledger = ledger_state(ROOT_PIN)

    child = await build(
        "child",
        pin_key=f"{SESSION}:{agent}" if split else SESSION,
        agent_id=agent,
        messages=_fork("root", QUESTIONS["child"]),
    )

    assert ROOT_MARKER not in replay_text(child) and CHILD_FACT in replay_text(child)
    assert ledger_state(ROOT_PIN) == root_ledger


async def test_a_forked_context_child_under_explicit_seed_and_the_split_off_replays_the_root_block(
    env: Env,
) -> None:
    """``seed`` is the opt-in mode. With the split off the child shares the root key and the root
    block replays to it. This test documents that behavior and does not ask for it."""
    env.set_mode("seed")
    await build("root", pin_key=ROOT_PIN, agent_id=None)

    child = await build(
        "child", pin_key=SESSION, agent_id="agent-child", messages=_fork("root", QUESTIONS["child"])
    )

    assert ROOT_MARKER in replay_text(child)
    assert env.recall.await_count == 1


@SPLITS
@PARENT_HEADER
@pytest.mark.parametrize("mode", ["own", "ab"])
async def test_a_side_request_fork_of_an_own_subagent_never_replays_the_root_block(
    env: Env, mode: str, split: bool, parent_header: bool
) -> None:
    agent = OWN_AGENT if mode == "ab" else "agent-child"
    env.set_mode(mode)
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    root_ledger = ledger_state(ROOT_PIN)
    keys = _keys(agent, split, parent_header)

    fork = await build(
        "child",
        agent_id=agent,
        messages=_fork("root", SIDE_REQUEST),
        is_side_request=True,
        **keys,
    )

    assert fork is not None and fork.block is None and fork.replay == ()
    assert ROOT_MARKER not in replay_text(fork)
    assert ledger_state(ROOT_PIN) == root_ledger
    assert env.recall.await_count == 1, "a side request never recalls"
    assert ledger_keys() == {ROOT_PIN}, "a side request writes no ledger"


@SPLITS
async def test_a_side_request_fork_of_an_own_subagent_replays_its_own_block(
    env: Env, split: bool
) -> None:
    """The fork reads only the subagent's own ledger key. With the split off that key is
    ``<session_id>:<agent_id>`` and not the shared root key."""
    env.set_mode("own")
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    own = await build(
        "child", pin_key=CHILD_PIN if split else SESSION, agent_id="agent-child", turns=1
    )
    own_ledger = ledger_state(CHILD_PIN)

    fork = await build(
        "child",
        pin_key=CHILD_PIN if split else SESSION,
        agent_id="agent-child",
        messages=_fork("child", SIDE_REQUEST),
        is_side_request=True,
    )

    assert fork.replay == own.replay and CHILD_FACT in replay_text(fork)
    assert ROOT_MARKER not in replay_text(fork)
    assert ledger_state(CHILD_PIN) == own_ledger
    assert env.recall.await_count == 2


@SPLITS
@PARENT_HEADER
@pytest.mark.parametrize("mode", ["seed", "ab"])
async def test_a_side_request_fork_under_seed_keeps_its_behavior(
    env: Env, mode: str, split: bool, parent_header: bool
) -> None:
    """``seed`` and the ``seed`` arm of ``ab`` are unchanged. With the split off the fork reads
    the shared root key and replays the root block. With the split on it has its own empty key."""
    agent = SEED_AGENT if mode == "ab" else "agent-child"
    env.set_mode(mode)
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    root_ledger = ledger_state(ROOT_PIN)

    fork = await build(
        "child",
        agent_id=agent,
        messages=_fork("root", SIDE_REQUEST),
        is_side_request=True,
        **_keys(agent, split, parent_header),
    )

    assert (ROOT_MARKER in replay_text(fork)) is (not split)
    assert ledger_state(ROOT_PIN) == root_ledger
    assert env.recall.await_count == 1


@pytest.mark.parametrize("agent_id", [None, ""], ids=["no-agent-id", "empty-agent-id"])
@pytest.mark.parametrize("mode", ["seed", "own", "ab"])
async def test_a_root_side_request_replays_the_root_block_and_never_reads_the_mode(
    env: Env, monkeypatch: pytest.MonkeyPatch, mode: str, agent_id: str | None
) -> None:
    """An empty agent id is a root request. ``resolve_subagent_recall`` returns ``own=False`` for
    it, so the key helper is never reached and the root key never changes."""
    env.set_mode(mode)
    first = await build("root", pin_key=ROOT_PIN, agent_id=None)
    read = MagicMock(side_effect=AssertionError("the mode must not be read"))
    monkeypatch.setattr(subagent_recall, "subagent_recall_mode", read)
    rekey = MagicMock(side_effect=AssertionError("the key must not change"))
    monkeypatch.setattr(recall_injection, "_own_recall_keys", rekey)
    root_ledger = ledger_state(ROOT_PIN)

    fork = await build(
        "root",
        pin_key=ROOT_PIN,
        agent_id=agent_id,
        messages=_fork("root", SIDE_REQUEST),
        is_side_request=True,
    )

    assert fork.replay == first.replay and ROOT_MARKER in replay_text(fork)
    read.assert_not_called()
    rekey.assert_not_called()
    assert ledger_state(ROOT_PIN) == root_ledger and ledger_keys() == {ROOT_PIN}


@pytest.mark.parametrize(
    ("session_id", "agent_id", "pin_key", "expected"),
    [
        ("S", "a", "S", "S:a"),
        ("S", "a", "S:a", "S:a"),
        ("S:a", "a", "S:a", "S:a:a"),
        ("S:a", "a", "S:a:a", "S:a:a"),
        (None, "a", None, None),
        ("S", "a", None, None),
    ],
    ids=["split-off", "split-on", "session-ends-in-agent", "split-on-session-ends-in-agent",
         "no-session", "no-ledger"],
)  # fmt: skip
def test_the_own_recall_key_is_agent_scoped_whatever_the_session_id_ends_with(
    session_id: str | None, agent_id: str, pin_key: str | None, expected: str | None
) -> None:
    """The gateway sends the session id as the key with the split off and ``<session>:<agent>`` with
    it on. A session id that itself ends in ``:<agent id>`` must still be rekeyed."""
    assert recall_injection._own_recall_keys(agent_id, session_id, pin_key) == (expected, None)


async def test_a_normal_subagent_request_reads_the_mode_once(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.set_mode("own")
    reads = MagicMock(side_effect=resolve_subagent_recall)
    monkeypatch.setattr(recall_injection, "resolve_subagent_recall", reads)

    await build("child", pin_key=CHILD_PIN, agent_id="agent-child")

    assert reads.call_count == 1


@pytest.mark.parametrize("mode", ["own", "ab"])
async def test_a_side_request_fork_that_names_a_parent_never_replays_the_parent_block(
    env: Env, mode: str
) -> None:
    """With the split on, a parent subagent ledger exists at its own key. A fork that carries the
    parent's history and names the parent must not replay that ledger to an own child."""
    child = OWN_AGENT if mode == "ab" else "agent-child"
    env.set_mode(mode)
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    root_ledger, parent_ledger = ledger_state(ROOT_PIN), ledger_state(PARENT_PIN)

    fork = await build(
        "child",
        pin_key=f"{SESSION}:{child}",
        agent_id=child,
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
        messages=_fork("parent", SIDE_REQUEST),
        is_side_request=True,
    )

    assert fork.replay == ()
    assert ROOT_MARKER not in replay_text(fork) and PARENT_MARKER not in replay_text(fork)
    assert ledger_state(ROOT_PIN) == root_ledger and ledger_state(PARENT_PIN) == parent_ledger
    assert ledger_keys() == {ROOT_PIN, PARENT_PIN}


async def test_a_side_request_fork_under_seed_replays_the_parent_block(env: Env) -> None:
    """``seed`` is the opt-in mode. It is the control that shows the fork above can find the
    parent block when the mode allows it."""
    env.set_mode("seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")

    fork = await build(
        "child",
        pin_key=CHILD_PIN,
        agent_id="agent-child",
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
        messages=_fork("parent", SIDE_REQUEST),
        is_side_request=True,
    )

    assert PARENT_MARKER in replay_text(fork)
