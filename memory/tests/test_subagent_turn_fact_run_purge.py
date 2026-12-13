"""A user purge deletes the user's subagent turn-facts ledger rows and no other user's."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.repositories import purge
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.models import SubagentTurnFactRun
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_TS = "2026-10-15T10:00:00.000Z"


def _run(row_id: int, owner: str) -> SubagentTurnFactRun:
    return SubagentTurnFactRun(
        id=row_id,
        userId=owner,
        reportId=row_id,
        mode="shadow",
        arm="shadow",
        status="ok",
        createdAt=_TS,
    )


async def _surviving() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(SubagentTurnFactRun.id)))


def test_the_purge_covers_the_ledger_table() -> None:
    assert "subagent_turn_fact_run" in purge.PURGE_TABLES


async def test_a_user_purge_deletes_that_users_ledger_rows_and_no_other(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extensions, "_registered", [])
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all([_run(1, "a"), _run(2, "a"), _run(3, "b")])

    dry = await purge.purge_user(get_memory_sessionmaker(), "a", dry_run=True)
    assert dry.deleted["subagent_turn_fact_run"] == 2
    assert await _surviving() == {1, 2, 3}

    report = await purge.purge_user(get_memory_sessionmaker(), "a")

    assert report.failed_table is None
    assert report.deleted["subagent_turn_fact_run"] == 2
    assert report.remaining is not None and report.remaining["subagent_turn_fact_run"] == 0
    assert await _surviving() == {3}
