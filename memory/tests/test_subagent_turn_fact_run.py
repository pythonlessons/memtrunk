"""The subagent turn-facts ledger: one counts-only row for each (report, mode), owner scoped."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from memtrunk_memory.repositories import subagent_turn_fact_run as ledger
from memtrunk_memory.shared.models import SubagentTurnFactRun
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

ROW_TEXT_COLUMNS = {"content", "text", "project", "sessionId"}


def _run(report_id: int, mode: str = "shadow", **change: Any) -> dict[str, Any]:
    return {
        "userId": "u1",
        "reportId": report_id,
        "mode": mode,
        "arm": mode,
        "status": "ok",
        "costUsd": 0.5,
    } | change


async def _write(*rows: dict[str, Any]) -> list[bool]:
    async with get_memory_sessionmaker()() as session:
        written = [await ledger.insert_run(session, row) for row in rows]
        await session.commit()
    return written


async def test_a_second_run_for_the_same_report_and_mode_is_refused(db_engine):
    assert await _write(_run(1), _run(1), _run(1, "on", arm="on"), _run(2)) == [
        True,
        False,
        True,
        True,
    ]
    async with get_memory_sessionmaker()() as session:
        assert await ledger.count_by_user(session, "u1") == 3


async def test_the_unique_key_is_enforced_by_the_table_itself(db_engine):
    async with get_memory_sessionmaker()() as session:
        session.add_all([SubagentTurnFactRun(**_run(7), createdAt="t") for _ in range(2)])
        with pytest.raises(IntegrityError):
            await session.flush()


async def test_the_insert_fills_the_counters_and_the_time(db_engine):
    await _write(_run(1))
    async with get_memory_sessionmaker()() as session:
        row = (await session.scalars(select(SubagentTurnFactRun))).one()
    assert (row.items, row.rejects, row.folded, row.newRows, row.wouldSupersede) == (0,) * 5
    assert (row.inputChars, row.windows, row.truncatedWindows) == (0, 0, 0)
    assert row.createdAt.endswith("Z")


async def test_the_ledger_keeps_no_text_column():
    assert not ROW_TEXT_COLUMNS & set(SubagentTurnFactRun.__table__.c.keys())


async def test_reads_are_scoped_to_the_owner(db_engine):
    await _write(_run(1), _run(2, "on", arm="on"), _run(3, userId="u2"))
    async with get_memory_sessionmaker()() as session:
        assert await ledger.run_exists(session, "u1", 1, "shadow")
        assert not await ledger.run_exists(session, "u1", 1, "on")
        assert not await ledger.run_exists(session, "u2", 1, "shadow")
        assert await ledger.report_ids_for_mode(session, "u1", "shadow") == {1}
        assert await ledger.report_ids_for_mode(session, "u1", "on") == {2}
        assert await ledger.count_by_user(session, "u2") == 1


async def test_the_cost_average_counts_paid_runs_only(db_engine):
    await _write(
        _run(1, costUsd=1.0),
        _run(2, status="no_items", costUsd=3.0),
        _run(3, status="skipped", costUsd=0.0),
        _run(4, "on", arm="on", costUsd=9.0),
    )
    async with get_memory_sessionmaker()() as session:
        assert await ledger.cost_stats(session, "u1", "shadow") == (2, 2.0)
        assert await ledger.cost_stats(session, "u1", "holdout") == (0, 0.0)


async def test_a_purge_may_take_a_report_with_a_hidden_arm_and_no_live_arm(db_engine):
    await _write(
        _run(1),
        _run(2, "holdout", arm="holdout"),
        _run(3),
        _run(3, "on", arm="on"),
        _run(4, "on", arm="on"),
        _run(5, userId="u2"),
    )
    async with get_memory_sessionmaker()() as session:
        assert await ledger.hidden_report_ids(session, "u1") == {1, 2}


async def test_deleting_hidden_runs_never_touches_a_live_run_or_another_owner(db_engine):
    await _write(
        _run(1),
        _run(1, "on", arm="on"),
        _run(2, "holdout", arm="holdout"),
        _run(3, userId="u2"),
    )
    async with get_memory_sessionmaker()() as session:
        assert await ledger.count_hidden_runs(session, "u1", [1, 2]) == 2
        assert await ledger.delete_hidden_runs(session, "u1", [1, 2]) == 2
        await session.commit()
    async with get_memory_sessionmaker()() as session:
        assert await ledger.count_by_user(session, "u1") == 1
        assert await ledger.run_exists(session, "u1", 1, "on")
        assert await ledger.run_exists(session, "u2", 3, "shadow")


async def test_hidden_runs_are_counted_and_deleted_beyond_one_chunk(db_engine):
    ids = list(range(1, 1203))
    async with get_memory_sessionmaker()() as session:
        session.add_all(SubagentTurnFactRun(**_run(i), createdAt="t") for i in ids)
        await session.commit()
    async with get_memory_sessionmaker()() as session:
        assert await ledger.count_hidden_runs(session, "u1", ids) == len(ids)
        assert await ledger.delete_hidden_runs(session, "u1", ids) == len(ids)
        await session.commit()
        assert await ledger.count_by_user(session, "u1") == 0
