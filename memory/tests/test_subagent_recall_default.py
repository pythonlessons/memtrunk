"""``own`` is the shipped default of ``memorySubagentRecallMode``.

A stored value wins over the default, and a missing or invalid stored value reads as ``own``.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.injection.subagent_recall import resolve_subagent_recall
from memtrunk_memory.shared import runtime_config
from memtrunk_memory.shared.knob_defaults import MEMORY_KNOB_DEFAULTS
from tests.subagent_recall_support import (
    CHILD_FACT,
    CHILD_PIN,
    MODE,
    QUESTIONS,
    ROOT_MARKER,
    ROOT_PIN,
    SESSION,
    Env,
    build,
    ledger_keys,
    ledger_state,
    recorded_events,
    replay_text,
)

SPLITS = pytest.mark.parametrize("split", [False, True], ids=["split-off", "split-on"])


def test_the_shipped_default_is_own(env: Env) -> None:
    env.unset_mode()
    assert runtime_config.DEFAULT_MEMORY_SUBAGENT_RECALL_MODE == "own"
    assert MEMORY_KNOB_DEFAULTS[MODE] == "own"
    assert runtime_config.subagent_recall_mode() == "own"
    assert runtime_config.SUBAGENT_RECALL_MODES == ("seed", "own", "ab")
    resolved = resolve_subagent_recall("agent-1")
    assert (resolved.label, resolved.own) == ("own", True)


@pytest.mark.parametrize("stored", ["seed", "own", "ab"])
def test_a_stored_value_overrides_the_default(env: Env, stored: str) -> None:
    env.set_mode(stored)
    assert runtime_config.subagent_recall_mode() == stored


def test_a_stored_seed_overrides_the_default(env: Env) -> None:
    env.set_mode("seed")
    resolved = resolve_subagent_recall("agent-1")
    assert (resolved.label, resolved.own) == ("seed", False)


@pytest.mark.parametrize("bad", ["OWN", "Seed", "", "bogus", None, 7, True, ["seed"]])
def test_an_invalid_stored_value_falls_back_to_own(env: Env, bad: Any) -> None:
    env.set_mode(bad)
    assert runtime_config.subagent_recall_mode() == "own"
    assert resolve_subagent_recall("agent-1").own is True


@SPLITS
async def test_a_subagent_with_no_stored_setting_recalls_from_its_own_query(
    env: Env, split: bool
) -> None:
    """The setting is never stored. The subagent gets its own memory and no root memory."""
    env.unset_mode()
    await build("root", pin_key=ROOT_PIN, agent_id=None)
    root_ledger = ledger_state(ROOT_PIN)
    child_pin = CHILD_PIN if split else SESSION

    child = await build("child", pin_key=child_pin, agent_id="agent-child", parent_pin_key=None)

    assert env.recall.await_count == 2
    assert QUESTIONS["child"] in env.recall.await_args.kwargs["query"]
    assert CHILD_FACT in replay_text(child) and ROOT_MARKER not in replay_text(child)
    assert ledger_state(ROOT_PIN) == root_ledger
    assert ledger_keys() == {ROOT_PIN, CHILD_PIN}
    (_root_event, child_event) = await recorded_events()
    assert (child_event.subagentRecallMode, child_event.recallOrigin) == ("own", "own")
