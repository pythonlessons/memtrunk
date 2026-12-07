"""Which requests limit recall's own-session fallback to their own rows, and what a hop inherits.

A root request and a child in ``own`` mode set ``agent_scoped_readmit``. A child in ``ab`` or
``seed`` mode keeps the session-wide fallback. The hop context carries the same two values.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.injection import recall_injection
from memtrunk_memory.injection.subagent_recall import subagent_recall_arm
from tests.subagent_recall_support import CHILD_PIN, ROOT_PIN, Env, build

OWN_ARM_AGENT = next(f"a-{i}" for i in range(200) if subagent_recall_arm(f"a-{i}") == "own")


def _recall_kwargs(env: Env) -> dict[str, Any]:
    assert env.recall.await_count == 1 and (call := env.recall.await_args) is not None
    return dict(call.kwargs)


async def test_a_root_request_scopes_the_fallback_to_root_rows(env: Env) -> None:
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    kwargs = _recall_kwargs(env)
    assert kwargs["requester_agent_id"] is None
    assert kwargs["agent_scoped_readmit"] is True


async def test_an_own_mode_child_scopes_the_fallback_to_its_own_rows(env: Env) -> None:
    env.set_mode("own")
    await build("child", pin_key=CHILD_PIN, agent_id="agent-child")
    kwargs = _recall_kwargs(env)
    assert kwargs["requester_agent_id"] == "agent-child"
    assert kwargs["agent_scoped_readmit"] is True


async def test_a_seed_mode_child_keeps_the_session_wide_fallback(env: Env) -> None:
    env.set_mode("seed")
    await build("child", pin_key=CHILD_PIN, agent_id="agent-child")
    assert _recall_kwargs(env)["agent_scoped_readmit"] is False


async def test_an_ab_mode_child_keeps_the_session_wide_fallback_even_in_the_own_arm(
    env: Env,
) -> None:
    env.set_mode("ab")
    await build("child", pin_key=f"s:{OWN_ARM_AGENT}", agent_id=OWN_ARM_AGENT)
    assert _recall_kwargs(env)["agent_scoped_readmit"] is False


@pytest.mark.parametrize(
    ("mode", "agent_id", "scoped"),
    [(None, None, True), ("own", "agent-child", True), ("seed", "agent-child", False)],
)
async def test_the_hop_context_carries_the_rule_of_its_request(
    env: Env, monkeypatch: pytest.MonkeyPatch, mode: str | None, agent_id: str | None, scoped: bool
) -> None:
    monkeypatch.setattr(recall_injection, "loop_reading_enabled", lambda: True)
    if mode is not None:
        env.set_mode(mode)
    result = await build("child", pin_key=CHILD_PIN if agent_id else ROOT_PIN, agent_id=agent_id)
    assert result is not None and result.loop is not None
    assert result.loop.requester_agent_id == agent_id
    assert result.loop.agent_scoped_readmit is scoped
    wire = recall_injection._loop_to_wire(result.loop)
    assert wire["requester_agent_id"] == agent_id
    assert wire["agent_scoped_readmit"] is scoped
