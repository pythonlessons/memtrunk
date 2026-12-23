"""A child with its own recall must not write under a pin key of its parent, in any key form."""

from __future__ import annotations

from memtrunk_memory.injection import recall_injection
from tests.subagent_recall_support import (
    CHILD_FACT,
    CHILD_PIN,
    PARENT_MARKER,
    SESSION,
    Env,
    build,
    ledger_keys,
    ledger_state,
    replay_text,
    request_body,
)

SHARED = f"ns:{SESSION}"


def test_a_shared_key_of_another_form_gets_the_session_agent_key() -> None:
    assert recall_injection._own_recall_keys("a", "S", "ns:S") == ("S:a", None)


async def test_a_child_with_a_shared_key_of_another_form_keeps_the_parents_state(env: Env) -> None:
    env.set_mode("own")
    first = await build("parent", pin_key=SHARED, agent_id=None)
    parent_state = ledger_state(SHARED)

    child = await build("child", pin_key=SHARED, agent_id="agent-child", parent_pin_key=SHARED)

    assert ledger_keys() == {SHARED, CHILD_PIN}
    assert ledger_state(SHARED) == parent_state
    assert CHILD_FACT in replay_text(child) and PARENT_MARKER not in replay_text(child)
    parent_next = await build("parent", pin_key=SHARED, agent_id=None, turns=2)
    assert parent_next.replay == first.replay
    assert env.recall.await_count == 2


async def test_a_side_request_with_a_shared_key_of_another_form_never_replays_the_parent(
    env: Env,
) -> None:
    env.set_mode("own")
    await build("parent", pin_key=SHARED, agent_id=None)
    history = request_body("parent")["messages"]
    fork = [
        *history,
        {"role": "assistant", "content": [{"type": "text", "text": "working"}]},
        {"role": "user", "content": [{"type": "text", "text": "Describe your last action"}]},
    ]

    result = await build(
        "child", pin_key=SHARED, agent_id="agent-child", messages=fork, is_side_request=True
    )

    assert result.replay == ()
