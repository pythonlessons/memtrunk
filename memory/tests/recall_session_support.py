"""Helpers for tests that put one or more client requests through the recall service.

``Session.send`` edits the request body by the reply of the service, in this order:

1. If the reply arms the mechanism note for ``system``, the note goes there.
2. Ledger entries go back in. They keep their directive only if the reply has a loop context and
   ``system`` did not get the note.
3. The new block goes in last. It carries the directive only if the reply has a loop context and
   the ledger gave nothing back.

A side request is flagged as one. A harness turn is sent with an empty query.

Expected values sit in ``tests/fixtures/recall_*.json``. There, ``{name}`` stands for the entry of
that name in ``recall_session_texts.json``.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Sequence
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.clients.embedder_client import get_embedder
from memtrunk_memory.injection import ledger, loop_reading, recall_injection
from memtrunk_memory.injection.injection import inject_memory
from memtrunk_memory.injection.placement import place_system_note
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.shared.content_filters import classify_client_utility
from memtrunk_memory.shared.memory_service_wire import (
    HopServiceRequest,
    HopServiceResponse,
    RecallServiceRequest,
    RecallServiceResponse,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.recall_block_support import BASE_SETTINGS, PROJECT, USER, store_settings

SESSION = "session-new"
# The expected texts were made with these two switched on.
RENDER_SETTINGS = {"memoryRenderDirectiveRulesEnabled": True, "memoryRenderCurrencyEnabled": True}


def fixture(name: str) -> Any:
    path = Path(__file__).parent / "fixtures" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


TEXTS: dict[str, str] = fixture("recall_session_texts")


_TOKEN = re.compile(r"\{(\w+)\}")


def expand(value: Any) -> Any:
    """Copy *value* and write out the ``{name}`` references in all of its strings."""
    if isinstance(value, str):
        return _TOKEN.sub(lambda found: TEXTS.get(found[1], found[0]), value)
    if isinstance(value, list):
        return [expand(item) for item in value]
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    return value


def system_blocks(system: Any) -> Any:
    """Give a plain-string ``system`` the list form, so that both forms compare alike."""
    return [{"type": "text", "text": system}] if isinstance(system, str) else system


class Session:
    """One test's way into the recall service. It notes each query that reaches ``recall``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._seed_numbers = count()
        self.recall_queries: list[str] = []
        self.hop_queries: list[str] = []
        monkeypatch.setattr(recall_injection, "now_iso", lambda: TEXTS["now"])
        for module, queries in (
            (recall_injection, self.recall_queries),
            (loop_reading, self.hop_queries),
        ):
            self._record(monkeypatch, module, queries)
        ledger.reset_for_testing()

    def _record(self, monkeypatch: pytest.MonkeyPatch, module: Any, queries: list[str]) -> None:
        original = module.recall

        async def recording(*args: Any, **kwargs: Any) -> Any:
            queries.append(kwargs["query"])
            return await original(*args, **kwargs)

        monkeypatch.setattr(module, "recall", recording)

    async def configure(self, settings: dict[str, Any]) -> None:
        await store_settings(BASE_SETTINGS | RENDER_SETTINGS | settings)

    async def seed(self, rows: Sequence[dict[str, Any]]) -> None:
        """Add *rows* to the memory of ``USER``. No two rows share a session."""
        if not rows:
            return
        embedder = get_embedder()
        assert embedder is not None
        stored = [
            {
                **row,
                "userId": USER,
                "project": PROJECT,
                "sessionId": f"seed-{next(self._seed_numbers)}",
                "embedding": embedder.embed_documents([row["content"]])[0],
                "enrichedAt": "2020-01-01T00:00:00.000Z",
            }
            for row in rows
        ]
        async with get_memory_sessionmaker()() as db:
            await insert_memories(db, stored, current_model="fake")
            await db.commit()

    async def send(
        self,
        messages: list[dict[str, Any]],
        *,
        query: str,
        system: Any = None,
        pin_key: str = SESSION,
        parent_pin_key: str | None = None,
        agent_id: str | None = None,
        parent_agent_id: str | None = None,
    ) -> tuple[dict[str, Any], RecallServiceResponse]:
        """Ask the service about *messages*.

        Return the request body with the reply applied to it, and the reply itself.
        """
        utility = classify_client_utility({"system": system, "messages": messages})
        response = await recall_injection.execute_service_recall(
            RecallServiceRequest(
                user_id=USER,
                project=PROJECT,
                query_text="" if utility == "harness_turn" else query,
                is_side_request=utility == "side_request",
                pin_key=pin_key,
                parent_pin_key=parent_pin_key,
                session_id=SESSION,
                attribution_session_id=SESSION,
                agent_id=agent_id,
                parent_agent_id=parent_agent_id,
                messages=copy.deepcopy(messages),
            )
        )
        await recall_injection.drain_pending_writes()
        out = {"system": system, "messages": copy.deepcopy(messages)}
        loop_reading.set_mechanism_note_arm(response.note_arm)
        if loop_reading.mechanism_note_armed():
            place_system_note(out, loop_reading.MEMORY_MECHANISM_NOTE)
        entries: Sequence[ledger.LedgerEntry] = [ledger.LedgerEntry(**e) for e in response.replay]
        if response.loop is None or loop_reading.mechanism_note_armed():
            entries = ledger.strip_directives(entries)
        ledger.replay_entries(out, entries)
        if response.block:
            armed = response.loop is not None and not entries
            directive = loop_reading.message_loop_directive() if armed else ""
            inject_memory(out, response.block + directive)
        return out, response


async def hop(
    response: RecallServiceResponse, query: str, messages: list[dict[str, Any]]
) -> HopServiceResponse:
    """Run a single hop on the loop context of *response*.

    If that context names a ledger turn, take the hashes of the turn from *messages*.
    """
    assert response.loop is not None
    loop = dict(response.loop)
    if target := loop.pop("ledger"):
        target = target | {
            "turn_hash": ledger.canonical_turn_hash(messages[target["turn_index"]]),
            "anchor_hash": ledger.canonical_turn_hash(messages[0]),
            "messages_len": len(messages),
        }
    request = HopServiceRequest.from_wire_dict(loop | {"query": query, "ledger": target})
    return await loop_reading.execute_service_hop(request)


@pytest.fixture
def recall_session(recall_env: pytest.MonkeyPatch) -> Session:
    return Session(recall_env)
