"""Shared fixtures and helpers for the subagent recall tests.

``env`` drives ``_build_recalled_memory`` with the real ledger, so the seed, the pin key and the
event rows are the ones that production builds. Only the gates, the recall and the renderer are
replaced. ``conftest.py`` registers the fixture.
"""

from __future__ import annotations

import copy
import dataclasses
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Request
from sqlalchemy import select

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared import extensions, knob_store
from memtrunk_memory.shared.models import MemoryInjectionEvent
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.project_scope import ProjectInjectScope

MODE = "memorySubagentRecallMode"
SESSION = "session-abc"
ROOT_PIN = SESSION
PARENT_PIN = f"{SESSION}:agent-parent"
CHILD_PIN = f"{SESSION}:agent-child"
PARENT_MARKER = "PARENT-LEDGER-MARKER-9c41d2"
ROOT_MARKER = "ROOT-LEDGER-MARKER-5b7e08"
CHILD_FACT = "child-only-fact-3a91"
SIBLING_FACT = "sibling-only-fact-77c2"
GRANDCHILD_FACT = "grandchild-only-fact-e410"

QUESTIONS = {
    "root": "How does the root agent deploy the alpha service?",
    "parent": "How does the parent agent deploy the beta service?",
    "child": "How does the child agent deploy the gamma service?",
    "sibling": "How does the sibling agent deploy the delta service?",
    "grandchild": "How does the grandchild agent deploy the epsilon service?",
    "diverged": "How does the diverged child agent deploy the zeta service?",
}
FACTS = {
    QUESTIONS["root"]: f"root fact {ROOT_MARKER}",
    QUESTIONS["parent"]: f"parent fact {PARENT_MARKER}",
    QUESTIONS["child"]: CHILD_FACT,
    QUESTIONS["sibling"]: SIBLING_FACT,
    QUESTIONS["grandchild"]: GRANDCHILD_FACT,
}


class Env(SimpleNamespace):
    recall: AsyncMock
    set_mode: Any
    unset_mode: Any
    gate_reads: MagicMock


def request_body(who: str, turns: int = 1) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": QUESTIONS[who]}]}
    ]
    for i in range(turns - 1):
        messages += [
            {"role": "assistant", "content": [{"type": "text", "text": f"calling tool {i}"}]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok"}],
            },
        ]
    return {"messages": messages}


@pytest.fixture(name="env")
def subagent_recall_env(db_engine_concurrent, monkeypatch: pytest.MonkeyPatch) -> Env:
    m = recall_injection
    ledger_module.reset_for_testing()
    scope = m._RecallScope(
        "/repo", "/repo", ProjectInjectScope(frozenset(), frozenset()), "u", False, None, {}
    )

    async def fake_recall(*_args: Any, query: str, **_kwargs: Any) -> list[dict[str, Any]]:
        content = next(fact for question, fact in FACTS.items() if question in query)
        return [
            {"id": list(FACTS.values()).index(content) + 1, "content": content, "tier": "semantic"}
        ]

    def render(
        rows: list[dict[str, Any]], now: str, query: str | None = None, pack_order: bool = False
    ) -> SimpleNamespace:
        return SimpleNamespace(
            text="recalled: " + " | ".join(row["content"] for row in rows),
            rendered_ids=[row["id"] for row in rows],
            rendered_chars=[len(row["content"]) for row in rows],
        )

    recall = AsyncMock(side_effect=fake_recall)
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [])
    monkeypatch.setattr(m, "memory_injection_enabled", lambda: True)
    monkeypatch.setattr(m, "_memory_opt_in", lambda request: True)
    monkeypatch.setattr(m, "_project_memory_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(m, "_recall_scope", AsyncMock(return_value=scope))
    monkeypatch.setattr(m, "memory_ledger_enabled", lambda: True)
    monkeypatch.setattr(m, "loop_reading_enabled", lambda: False)
    monkeypatch.setattr(m, "mechanism_note_armed", lambda: False)
    monkeypatch.setattr(m, "recall", recall)
    monkeypatch.setattr(m, "effective_injection_max_chars", lambda: 1000)
    monkeypatch.setattr(m, "build_recalled_memory_block_with_ids", render)
    monkeypatch.setattr(session_memory, "record_access", AsyncMock())
    monkeypatch.setattr(m.low_confidence_alert, "maybe_alert_low_confidence", AsyncMock())

    def set_mode(mode: Any) -> None:
        knob_store._cache = {"memoryAbstainEnabled": False, MODE: mode}
        knob_store._normalized_cache = None

    def unset_mode() -> None:
        knob_store._cache = {"memoryAbstainEnabled": False}
        knob_store._normalized_cache = None

    set_mode("seed")
    yield Env(recall=recall, set_mode=set_mode, unset_mode=unset_mode)
    m._reset_state()
    ledger_module.reset_for_testing()


async def build(
    who: str,
    *,
    pin_key: str | None,
    agent_id: str | None,
    parent_pin_key: str | None = None,
    parent_agent_id: str | None = None,
    session_id: str | None = SESSION,
    turns: int = 1,
    messages: list[dict[str, Any]] | None = None,
    is_side_request: bool = False,
) -> Any:
    body = {"messages": messages} if messages is not None else request_body(who, turns)
    result = await recall_injection._build_recalled_memory(
        Request({"type": "http"}),
        lambda: QUESTIONS[who],
        "u",
        "/repo",
        pin_key=pin_key,
        parent_pin_key=parent_pin_key,
        session_id=session_id,
        messages=body["messages"],
        attribution_session_id=SESSION,
        agent_id=agent_id,
        parent_agent_id=parent_agent_id,
        is_side_request=is_side_request,
    )
    await recall_injection.drain_pending_writes()
    return result


def replay_text(result: Any) -> str:
    return "".join(entry.text for entry in result.replay)


async def recorded_events() -> list[MemoryInjectionEvent]:
    async with get_memory_sessionmaker()() as session:
        return list(
            await session.scalars(select(MemoryInjectionEvent).order_by(MemoryInjectionEvent.id))
        )


def ledger_keys() -> set[str]:
    return {key for _user, key in ledger_module._ledgers}


def ledger_state(pin_key: str) -> dict[str, Any] | None:
    """The ledger fields a reader can change, without ``updated_at`` (a replay refreshes it)."""
    if (ledger := ledger_module.peek_ledger(user_id="u", pin_key=pin_key)) is None:
        return None
    return {
        f.name: copy.deepcopy(getattr(ledger, f.name))
        for f in dataclasses.fields(ledger)
        if f.name != "updated_at"
    }
