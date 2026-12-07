"""The ``seeded`` injection event of a child that copies its parent ledger.

``test_subagent_recall_mode.py`` holds the first cases: one event, counts at schedule time, the
``ab`` label and no parent ledger. These tests cover the edges. They are: a request with no agent id, the one
event per request, a reseed after the child diverges, a grandchild and a failing event writer.
They use the fixtures in ``subagent_recall_support.py``. Those fixtures drive
``_build_recalled_memory`` with the real ledger.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.repositories import injection_event
from tests.subagent_recall_support import (
    CHILD_FACT,
    CHILD_PIN,
    PARENT_MARKER,
    PARENT_PIN,
    ROOT_MARKER,
    ROOT_PIN,
    SESSION,
    SIBLING_FACT,
    Env,
    build,
    recorded_events,
    replay_text,
)

GRANDCHILD_PIN = f"{SESSION}:agent-grandchild"


async def _seeded() -> list:
    return [e for e in await recorded_events() if e.outcome == injection_event.SEEDED_OUTCOME]


@pytest.mark.parametrize("agent_id", [None, ""], ids=["none", "empty"])
async def test_a_request_with_no_agent_id_writes_no_seeded_event(env: Env, agent_id) -> None:
    """With no agent id the mode is never read, so the arm label is None and no event is written.
    The ledger copy itself still happens when a parent key is given."""
    env.set_mode("seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")

    child = await build("child", pin_key=CHILD_PIN, agent_id=agent_id, parent_pin_key=PARENT_PIN)

    assert child is not None and PARENT_MARKER in replay_text(child)
    assert env.recall.await_count == 1
    assert await _seeded() == []


async def test_one_child_request_writes_exactly_one_seeded_event_and_no_recall_event(
    env: Env,
) -> None:
    env.set_mode("seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    before = len(await recorded_events())

    await build(
        "child",
        pin_key=CHILD_PIN,
        agent_id="agent-child",
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
    )

    events = (await recorded_events())[before:]
    assert [e.outcome for e in events] == [injection_event.SEEDED_OUTCOME]
    assert events[0].agentId == "agent-child"


async def test_a_child_that_diverges_is_reseeded_from_the_current_parent_ledger(
    env: Env,
) -> None:
    """The child ledger resets when its history diverges. The reseed copies the parent ledger as
    it is now, not as it was at the first seed, and writes a second seeded event."""
    env.set_mode("seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    first = await build(
        "child",
        pin_key=CHILD_PIN,
        agent_id="agent-child",
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
    )
    assert PARENT_MARKER in replay_text(first)
    await build("sibling", pin_key=PARENT_PIN, agent_id="agent-parent")
    assert SIBLING_FACT in "".join(
        e.text for e in ledger_module.peek_ledger(user_id="u", pin_key=PARENT_PIN).entries
    ), "the parent ledger was rebuilt from a different conversation"

    second = await build(
        "diverged",
        pin_key=CHILD_PIN,
        agent_id="agent-child",
        parent_pin_key=PARENT_PIN,
        parent_agent_id="agent-parent",
    )

    assert SIBLING_FACT in replay_text(second) and PARENT_MARKER not in replay_text(second)
    assert len(await _seeded()) == 2


async def test_a_grandchild_seeds_from_its_own_parent_and_not_from_the_root(env: Env) -> None:
    env.set_mode("seed")
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    await build("child", pin_key=CHILD_PIN, agent_id="agent-child")

    grandchild = await build(
        "grandchild",
        pin_key=GRANDCHILD_PIN,
        agent_id="agent-grandchild",
        parent_pin_key=CHILD_PIN,
        parent_agent_id="agent-child",
    )

    assert grandchild is not None
    assert CHILD_FACT in replay_text(grandchild) and ROOT_MARKER not in replay_text(grandchild)
    assert env.recall.await_count == 2, "the grandchild runs no recall"
    (seeded,) = await _seeded()
    assert (seeded.agentId, seeded.parentAgentId) == ("agent-grandchild", "agent-child")


async def test_a_failing_event_writer_does_not_fail_the_recall(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    env.set_mode("seed")
    await build("parent", pin_key=PARENT_PIN, agent_id="agent-parent")
    failing = AsyncMock(side_effect=RuntimeError("event store down"))
    monkeypatch.setattr(injection_event, "record", failing)

    with caplog.at_level("DEBUG", logger="memtrunk_memory"):
        child = await build(
            "child",
            pin_key=CHILD_PIN,
            agent_id="agent-child",
            parent_pin_key=PARENT_PIN,
            parent_agent_id="agent-parent",
        )

    assert failing.await_count == 1, "the writer ran and failed"
    assert "seeded-event persist failed: RuntimeError" in caplog.text, "the handler logged it"
    assert child is not None and PARENT_MARKER in replay_text(child)
    assert await _seeded() == []
