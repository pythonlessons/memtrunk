"""Requests that a client makes on its own, such as a side request or a harness turn.

``fixtures/recall_request_class_cases.json`` gives each such request, the class that it must get
and the text that the ledger puts back into it.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.shared.content_filters import classify_client_utility
from tests.recall_session_support import Session, expand, fixture

_CASES = fixture("recall_request_class_cases")
_NAMED = pytest.mark.parametrize("case", _CASES["cases"], ids=[c["name"] for c in _CASES["cases"]])


def _user(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def _query(content: Any) -> str:
    return content if isinstance(content, str) else content[-1]["text"]


@_NAMED
def test_request_class(case: dict[str, Any]) -> None:
    body = {"system": case["system"], "messages": [_user(case["content"])]}

    assert classify_client_utility(body) == case["class"]


@_NAMED
async def test_the_request_runs_no_recall(recall_session: Session, case: dict[str, Any]) -> None:
    await recall_session.configure(_CASES["settings"])
    await recall_session.seed(_CASES["rows"])
    messages = [_user(case["content"])]

    out, _ = await recall_session.send(
        messages, query=_query(case["content"]), system=case["system"]
    )

    assert recall_session.recall_queries == []
    assert out["messages"] == messages


@_NAMED
async def test_the_request_replays_the_ledger_only(
    recall_session: Session, case: dict[str, Any]
) -> None:
    await recall_session.configure(_CASES["settings"] | {"memoryLedgerEnabled": True})
    await recall_session.seed(_CASES["rows"])
    opening = _user(_CASES["first_message"])
    await recall_session.send([opening], query=_CASES["first_message"])
    history = [opening, {"role": "assistant", "content": "ready"}, _user(case["content"])]

    out, _ = await recall_session.send(
        history, query=_query(case["content"]), system=case["system"]
    )

    assert recall_session.recall_queries == [_CASES["first_message"]]
    frozen = expand(_CASES["with_ledger"][case["class"]])
    assert out["messages"][0]["content"][0]["text"] == frozen
    assert out["messages"][1:] == history[1:]


async def test_an_ordinary_request_runs_a_recall(recall_session: Session) -> None:
    """Without this, an empty query list could just mean that this setup never recalls."""
    await recall_session.configure(_CASES["settings"])
    await recall_session.seed(_CASES["rows"])

    out, _ = await recall_session.send([_user(_CASES["control"])], query=_CASES["control"])

    assert recall_session.recall_queries == [_CASES["control"]]
    assert out["messages"][0]["content"][0]["text"].startswith("<recalled_memory>")
