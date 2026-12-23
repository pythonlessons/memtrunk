"""When a model reply asks for another lookup, and which block that lookup produces.

``fixtures/recall_hop_cases.json`` gives complete reply texts for the tag parser. It also gives
requests that run one hop, with the exact block that must come out.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.injection import loop_reading
from tests.recall_session_support import Session, expand, fixture, hop

_CASES = fixture("recall_hop_cases")


@pytest.mark.parametrize(
    "case", _CASES["search_tags"], ids=[c["name"] for c in _CASES["search_tags"]]
)
async def test_search_tag(recall_session: Session, case: dict[str, Any]) -> None:
    await recall_session.configure(_CASES["settings"])

    assert loop_reading.parse_search_query(case["reply"]) == case["hop_query"]
    if (expected := case.get("without_pair")) is not None:
        window = loop_reading.loop_sentinel_window_chars()
        assert loop_reading.strip_search_pair(case["reply"], window_chars=window) == expected


@pytest.mark.parametrize("case", _CASES["evidence"], ids=[c["name"] for c in _CASES["evidence"]])
async def test_a_hop_grows_the_block_with_what_it_finds(
    recall_session: Session, case: dict[str, Any]
) -> None:
    await recall_session.configure(_CASES["settings"] | case["settings"])
    await recall_session.seed(case["rows"])

    out, response = await recall_session.send(case["messages"], query=case["query"])

    if case["first"] is None:
        assert out["messages"] == case["messages"]
    else:
        assert out["messages"][0]["content"][0]["text"] == expand(case["first"])
    reply = f"<memory_search>{case['search']}</memory_search>"
    assert (query := loop_reading.parse_search_query(reply)) == case["search"]
    rendered = (await hop(response, query, case["messages"])).rendered
    assert rendered is not None
    grown = (
        loop_reading.grow_block(response.block, rendered)
        if response.block
        else loop_reading.wrap_hop_block(rendered)
    )
    assert grown + loop_reading.message_loop_directive() == expand(case["second"])
    assert recall_session.hop_queries == [case["search"]]
