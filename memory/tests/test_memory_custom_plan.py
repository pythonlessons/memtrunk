"""The filtered latest-semantic reads pin a custom plan on PostgreSQL.

PgBouncer reuses one server-side prepared statement per query text, so from the sixth execution
PostgreSQL can run a generic plan that cannot use the partial md5 index. `_latest_semantic_rows`
sets ``plan_cache_mode = force_custom_plan`` for the read and restores the default after it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import event

from memtrunk_memory.repositories.session_memory import (
    _custom_plan,
    _latest_semantic_rows,
    get_semantic_facts,
)
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_FORCE = "SET LOCAL plan_cache_mode = force_custom_plan"
_RESTORE = "SET LOCAL plan_cache_mode = DEFAULT"


class _RecordingSession:
    """An AsyncSession stand-in that records each statement and returns no rows."""

    def __init__(self, dialect: str, *, fail_on_select: bool = False) -> None:
        self.bind = SimpleNamespace(dialect=SimpleNamespace(name=dialect))
        self.statements: list[str] = []
        self._fail_on_select = fail_on_select

    async def execute(self, statement: Any) -> Any:
        rendered = str(statement)
        self.statements.append(rendered)
        if self._fail_on_select and rendered.startswith("SELECT"):
            raise RuntimeError("statement timeout")
        return SimpleNamespace(all=list)


async def _read(session: Any, texts: Any) -> Any:
    return await _latest_semantic_rows(
        session, (SessionMemory.id, SessionMemory.content), "u1", "p1", texts
    )


async def test_postgresql_forces_a_custom_plan_around_the_filtered_read() -> None:
    session = _RecordingSession("postgresql")

    await _read(session, ["a fact"])

    assert [s if s.startswith("SET") else "SELECT" for s in session.statements] == [
        _FORCE,
        "SELECT",
        _RESTORE,
    ]


async def test_sqlite_runs_the_filtered_read_without_a_plan_statement() -> None:
    session = _RecordingSession("sqlite")

    await _read(session, ["a fact"])

    assert [s.split()[0] for s in session.statements] == ["SELECT"]


@pytest.mark.parametrize("texts", [None, []])
async def test_a_read_that_runs_no_filtered_query_sets_nothing(texts: Any) -> None:
    session = _RecordingSession("postgresql")

    await _read(session, texts)

    assert not any("plan_cache_mode" in s for s in session.statements)


async def test_a_failed_read_keeps_its_error_and_issues_no_restore() -> None:
    session = _RecordingSession("postgresql", fail_on_select=True)

    with pytest.raises(RuntimeError, match="statement timeout"):
        await _read(session, ["a fact"])

    assert [s.split()[0] for s in session.statements] == ["SET", "SELECT"]


async def test_the_context_restores_the_default_only_after_the_body() -> None:
    session = _RecordingSession("postgresql")

    async with _custom_plan(session):  # type: ignore[arg-type]
        assert session.statements == [_FORCE]

    assert session.statements == [_FORCE, _RESTORE]


async def test_a_special_character_claim_that_reads_in_full_still_runs_under_the_custom_plan() -> (
    None
):
    session = _RecordingSession("postgresql")

    await _read(session, ["Straße rules apply"])

    assert [s if s.startswith("SET") else "SELECT" for s in session.statements] == [
        _FORCE,
        "SELECT",
        _RESTORE,
    ]


async def test_the_real_sqlite_read_emits_no_plan_statement(db_engine: Any) -> None:
    seen: list[str] = []

    @event.listens_for(db_engine.sync_engine, "before_cursor_execute")
    def _capture(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        seen.append(statement)

    try:
        rows = await get_semantic_facts(get_memory_sessionmaker(), user_id="u1", texts=["a fact"])
    finally:
        event.remove(db_engine.sync_engine, "before_cursor_execute", _capture)

    assert rows == []
    assert seen
    assert not any("plan_cache_mode" in s for s in seen)
