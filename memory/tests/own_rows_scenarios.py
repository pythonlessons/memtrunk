"""The main case of a recall for the rows of the caller alone.

This module has no test of its own. ``test_own_rows_recall.py`` runs the case on SQLite, and
``test_project_share_pg.py`` runs it on PostgreSQL. The caller of the case runs ``setup`` first.

The other member of the pool has many long rows that match the question better and are newer. So in
a pooled recall they rank first and fill the character budget.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.shared.models import MemoryInjectionEvent
from memtrunk_memory.shared.platform.clock import iso_after_seconds
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.project_pool_support import ANN, BOB, GIT, ask, remove, sent, tool_recall, tool_text
from tests.test_recall_loop_scope import PROJECT, QUESTION, _found, _row, _seed

THEIR_ROWS = {f"a{number:02}" for number in range(40)}
OWN_ROWS = {f"b{number:02}" for number in range(4)}
_PADDING = "more words about the schema and the index of that store. " * 5


def _long_row(marker: str, *, user_id: str, match: int, age_seconds: int) -> dict[str, Any]:
    row = _row(marker, user_id=user_id, session_id=f"s-{user_id}", age_seconds=age_seconds)
    return row | {"content": f"{f'{QUESTION} ' * match}note zq-{marker} {_PADDING}"}


async def _seed_pool() -> None:
    rows = [_long_row(m, user_id=ANN, match=4, age_seconds=-60) for m in sorted(THEIR_ROWS)]
    rows += [_long_row(m, user_id=BOB, match=1, age_seconds=-86400) for m in sorted(OWN_ROWS)]
    async with get_memory_sessionmaker()() as session:
        await _seed(session, *rows)


async def _block_recall(**request: Any) -> tuple[dict[str, Any], list[int]]:
    """The reply of one recall of a new session and the ids of its block, in block order."""
    ledger_module.reset_for_testing()
    reply = await ask(**request)
    async with get_memory_sessionmaker()() as session:
        events = select(MemoryInjectionEvent).where(MemoryInjectionEvent.userId == BOB)
        latest = (await session.scalars(events.order_by(MemoryInjectionEvent.id.desc()))).first()
    assert latest is not None
    assert sent(reply)
    return reply.to_wire_dict(), latest.renderedIds


async def an_own_rows_recall_equals_one_outside_a_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    await _seed_pool()
    now = iso_after_seconds(0)
    monkeypatch.setattr(recall_injection, "now_iso", lambda: now)

    pooled, _ = await _block_recall()
    pooled_text = "".join(entry["text"] for entry in pooled["replay"])
    assert _found(pooled_text, THEIR_ROWS) and not _found(pooled_text, OWN_ROWS)
    pooled_tool = await tool_recall()
    assert all(item["shared"] for item in pooled_tool["items"])

    own, own_ids = await _block_recall(own_rows_only=True)
    own_tool = await tool_recall(own_rows_only=True)
    for user_id in (ANN, BOB):
        for project in (PROJECT, GIT):
            await remove(user_id, project)
    outside, outside_ids = await _block_recall()
    outside_tool = await tool_recall()

    text = "".join(entry["text"] for entry in outside["replay"])
    assert _found(text, OWN_ROWS) == OWN_ROWS and not _found(tool_text(outside_tool), THEIR_ROWS)
    assert own == outside | {"own_rows_only": True}
    assert own_ids == outside_ids and len(own_ids) >= len(OWN_ROWS)
    assert own_tool == outside_tool | {"ownRowsOnly": True}
