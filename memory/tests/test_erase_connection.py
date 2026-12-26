"""An erase that runs beside a recall needs a connection for each session.

On one shared connection, the rollback of a session that closes ends the transaction of the erase.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.repositories import memory_project_share, session_erasure
from tests.erase_gate_support import _Gate
from tests.test_content_settings_erase import (
    READER,
    _checked_erase,
    _prepare,
    _recall_call,
)
from tests.test_recall_loop_scope import providers  # noqa: F401


async def test_a_gate_refuses_a_shared_connection(db_session, monkeypatch):
    async def step() -> None:
        return None

    calls = SimpleNamespace(step=step)
    gate = _Gate(monkeypatch, calls, "step")
    waiting = calls.step()

    with pytest.raises(AssertionError, match="Use install_session"):
        await gate.run(waiting, lambda: asyncio.sleep(0))

    waiting.close()


async def test_a_read_session_that_closes_inside_the_savepoint_keeps_the_erase(
    install_session, monkeypatch
):
    await _prepare(install_session)
    reached, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    org_members = memory_project_share.org_members

    async def hold_the_read_session(db: Any, project: str, user_id: str) -> Any:
        rows = await org_members(db, project, user_id)
        if not reached.is_set():
            close = db.close

            async def close_and_tell() -> None:
                await close()
                closed.set()

            monkeypatch.setattr(db, "close", close_and_tell)
            reached.set()
            await release.wait()
        return rows

    monkeypatch.setattr(memory_project_share, "org_members", hold_the_read_session)
    recall = asyncio.ensure_future(_recall_call(READER))
    await asyncio.wait_for(reached.wait(), 30)
    remove = session_erasure.remove

    async def remove_while_the_read_session_closes(*args: Any, **kwargs: Any) -> Any:
        counts = await remove(*args, **kwargs)
        release.set()
        await asyncio.wait_for(closed.wait(), 30)
        return counts

    monkeypatch.setattr(session_erasure, "remove", remove_while_the_read_session_closes)

    try:
        await _checked_erase("remove_session_memory")
    finally:
        release.set()
        await recall
