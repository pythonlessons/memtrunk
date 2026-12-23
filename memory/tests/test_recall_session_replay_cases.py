"""Conversations that run over several requests, with the ledger putting earlier blocks back.

``fixtures/recall_session_replay_cases.json`` lists the requests of each session in order. For every
request it gives what the client sends, what recall is asked and what must go upstream.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from memtrunk_memory.injection import loop_reading
from memtrunk_memory.injection.placement import place_block
from tests.recall_session_support import TEXTS, Session, expand, fixture, hop

_CASES = fixture("recall_session_replay_cases")


class _SentHistory:
    """The messages that each conversation of one session sent last, one encoded string each.

    A provider reuses its prompt cache only for an unchanged head. So a later request of a
    conversation has to begin with all the bytes of the one before, in the same order.
    """

    def __init__(self) -> None:
        self._last: dict[str, list[str]] = {}

    def follow(self, step: dict[str, Any], messages: list[dict[str, Any]]) -> None:
        """Log the request of *step*. A step marked ``rewrites_history`` may change the head."""
        conversation = step.get("conversation", "")
        encoded = [json.dumps(message) for message in messages]
        if not step.get("rewrites_history"):
            self._assert_keeps_head(step["name"], self._last.get(conversation, []), encoded)
        self._last[conversation] = encoded

    @staticmethod
    def _assert_keeps_head(label: str, earlier: list[str], later: list[str]) -> None:
        assert later[: len(earlier)] == earlier, f"{label}: an already sent message changed"


async def _requests(
    session: Session, case: dict[str, Any]
) -> AsyncIterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Play the steps of *case* in order. Give each step with the body that it sent upstream."""
    for step in case["steps"]:
        await session.seed(step.get("seed_before", []))
        # Each step is judged on its own lookups.
        session.recall_queries.clear()
        lineage = {key: step.get(key) for key in ("parent_pin_key", "agent_id", "parent_agent_id")}
        body, _ = await session.send(
            step["messages"],
            query=step["query"],
            system=case.get("system"),
            pin_key=step["pin_key"],
            **lineage,
        )
        yield step, body


@pytest.mark.parametrize("case", _CASES["sessions"], ids=[c["name"] for c in _CASES["sessions"]])
async def test_session_replay(recall_session: Session, case: dict[str, Any]) -> None:
    await recall_session.configure(case["settings"])
    if case["seed"]:
        await recall_session.seed(_CASES["rows"])
    history = _SentHistory()

    async for step, body in _requests(recall_session, case):
        label = step["name"]
        assert recall_session.recall_queries == step["queries"], label
        assert body["system"] == case.get("system"), label
        assert body["messages"] == expand(step["expected"]), label
        history.follow(step, body["messages"])


async def test_a_hop_on_a_later_turn_is_frozen_and_replayed(recall_session: Session) -> None:
    case = _CASES["hop"]
    await recall_session.configure(case["settings"])
    await recall_session.seed(_CASES["rows"])
    await recall_session.send(case["first"], query="deploy tunnel")
    await recall_session.seed(case["late_rows"])

    out, response = await recall_session.send(case["second"], query="more")
    rendered = (await hop(response, case["search"], case["second"])).rendered
    assert rendered is not None and response.loop is not None
    block = loop_reading.wrap_hop_block(rendered)
    turn = response.loop["ledger"]["turn_index"]
    place_block(out["messages"], turn, block + loop_reading.message_loop_directive())
    third, _ = await recall_session.send(case["third"], query="thanks")

    assert block == TEXTS["hop_only"]
    assert out["messages"] == expand(case["expected_reissue"])
    assert third["messages"] == expand(case["expected_third"])
    assert recall_session.recall_queries == ["deploy tunnel"]
