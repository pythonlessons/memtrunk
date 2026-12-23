"""Positions of the recalled block, the mechanism note and the directive in the upstream request.

``fixtures/recall_placement_cases.json`` holds each client request and the bytes that must result.
``Session.send`` in ``tests.recall_session_support`` applies the reply of the service.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.recall_session_support import Session, expand, fixture, system_blocks

_CASES = fixture("recall_placement_cases")


def _named(group: str) -> Any:
    return pytest.mark.parametrize("case", _CASES[group], ids=[c["name"] for c in _CASES[group]])


@_named("placement")
async def test_only_the_last_user_turn_can_get_the_block(
    recall_session: Session, case: dict[str, Any]
) -> None:
    await recall_session.configure({})
    await recall_session.seed(_CASES["rows"])

    out, _ = await recall_session.send(case["messages"], query=case["query"])

    assert recall_session.recall_queries == case["queries"]
    assert out["messages"] == expand(case["expected"])


@_named("mechanism_note")
async def test_loop_and_note_settings_decide_where_the_instructions_go(
    recall_session: Session, case: dict[str, Any]
) -> None:
    await recall_session.configure(case["settings"])
    if case["seed"]:
        await recall_session.seed(_CASES["rows"])
    messages = [{"role": "user", "content": "deploy tunnel"}]

    out, _ = await recall_session.send(messages, query="deploy tunnel", system=case["system"])

    assert system_blocks(out["system"]) == expand(case["expected_system"])
    assert out["messages"] == expand(case["expected_messages"])
