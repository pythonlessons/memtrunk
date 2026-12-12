"""The session_memory UPDATE paths sort their ids before slicing, and the recall counter bump
never waits on a row lock.

Order tests record the statements that a repository function sends. Behaviour tests run on
SQLite, where ``FOR UPDATE`` renders as nothing. The PostgreSQL text is checked by compiling the
recorded statement with the postgresql dialect.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.sql import ClauseElement

from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

STAMP = "2026-01-10T12:00:00.000Z"


class _RecordingSession:
    def __init__(self, dialect: str = "sqlite") -> None:
        self.statements: list[ClauseElement] = []
        self.dialect = dialect

    def get_bind(self) -> Any:
        return SimpleNamespace(dialect=SimpleNamespace(name=self.dialect))

    async def __aenter__(self) -> _RecordingSession:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def execute(self, statement: ClauseElement) -> Any:
        self.statements.append(statement)
        return SimpleNamespace(rowcount=0)

    async def commit(self) -> None:
        return None


def _in_lists(statements: list[ClauseElement]) -> list[list[int]]:
    return [
        next(value for value in statement.compile().params.values() if isinstance(value, list))
        for statement in statements
    ]


def _memory(i: int) -> SessionMemory:
    return SessionMemory(
        userId="u1",
        sessionId="s1",
        project="/w/acme",
        ts="2026-01-01T00:00:00.000Z",
        role="assistant",
        content=f"row {i}",
        tier="working",
        enrichedAt="2026-01-01T00:00:10.000Z",
    )


async def _seed(db_session, count: int) -> list[int]:
    rows = [_memory(i) for i in range(count)]
    db_session.add_all(rows)
    await db_session.commit()
    return [row.id for row in rows]


@pytest.fixture
def updates(db_engine) -> Iterator[list[tuple[str, Any]]]:
    seen: list[tuple[str, Any]] = []

    def capture(_conn, _cursor, statement, parameters, _context, _executemany) -> None:
        if statement.upper().startswith("UPDATE SESSION_MEMORY"):
            seen.append((statement, parameters))

    event.listen(db_engine.sync_engine, "before_cursor_execute", capture)
    yield seen
    event.remove(db_engine.sync_engine, "before_cursor_execute", capture)


async def _counts(db_session, ids: list[int]) -> list[tuple[int, str | None]]:
    await db_session.rollback()
    rows = await db_session.scalars(
        select(SessionMemory).where(SessionMemory.id.in_(ids)).order_by(SessionMemory.id)
    )
    return [(row.accessCount, row.lastAccessedAt) for row in rows]


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql"])
async def test_record_access_slices_the_sorted_distinct_ids(dialect: str) -> None:
    session = _RecordingSession(dialect)
    ids = [*range(130, 0, -1), 5, 5, 77]
    await session_memory.record_access(lambda: session, memory_ids=ids, stamp_iso=STAMP)  # type: ignore[arg-type]
    expected = sorted(set(ids))
    assert _in_lists(session.statements) == [expected[0:50], expected[50:100], expected[100:130]]


async def test_record_access_renders_a_skip_locked_ordered_subselect_on_postgres() -> None:
    session = _RecordingSession("postgresql")
    await session_memory.record_access(lambda: session, memory_ids=[3, 1, 2], stamp_iso=STAMP)  # type: ignore[arg-type]
    (statement,) = session.statements
    sql = str(statement.compile(dialect=postgresql.dialect()))
    assert sql.startswith('UPDATE session_memory SET "accessCount"=')
    assert "WHERE session_memory.id IN (SELECT session_memory.id" in sql
    assert "ORDER BY session_memory.id FOR UPDATE SKIP LOCKED)" in sql


async def test_record_access_renders_the_plain_sorted_id_list_on_sqlite() -> None:
    session = _RecordingSession("sqlite")
    await session_memory.record_access(lambda: session, memory_ids=[3, 1, 2], stamp_iso=STAMP)  # type: ignore[arg-type]
    (statement,) = session.statements
    sql = str(statement.compile(dialect=sqlite.dialect()))
    assert "SELECT" not in sql and "FOR UPDATE" not in sql
    assert "WHERE session_memory.id IN (" in sql
    assert _in_lists([statement]) == [[1, 2, 3]]


async def test_record_access_ignores_an_empty_list(updates) -> None:
    await session_memory.record_access(get_memory_sessionmaker(), memory_ids=[], stamp_iso=STAMP)
    assert updates == []


async def test_record_access_bumps_every_row_on_sqlite_across_slices(db_session, updates) -> None:
    ids = await _seed(db_session, 120)
    await session_memory.record_access(
        get_memory_sessionmaker(), memory_ids=ids[::-1], stamp_iso=STAMP
    )
    assert len(updates) == 3
    assert await _counts(db_session, ids) == [(1, STAMP)] * 120


async def test_record_access_counts_a_duplicated_id_once(db_session) -> None:
    ids = await _seed(db_session, 2)
    sm = get_memory_sessionmaker()
    await session_memory.record_access(sm, memory_ids=[ids[0], ids[0], ids[1]], stamp_iso=STAMP)
    await session_memory.record_access(sm, memory_ids=[ids[0]], stamp_iso=STAMP)
    assert await _counts(db_session, ids) == [(2, STAMP), (1, STAMP)]


async def test_record_access_leaves_other_rows_alone(db_session) -> None:
    ids = await _seed(db_session, 3)
    await session_memory.record_access(
        get_memory_sessionmaker(), memory_ids=ids[:2], stamp_iso=STAMP
    )
    assert await _counts(db_session, ids) == [(1, STAMP), (1, STAMP), (0, None)]


async def test_stamp_agent_report_locks_each_slice_in_ascending_id_order() -> None:
    session = _RecordingSession()
    ids = [90, 3, 41, *range(100, 160), 7]
    await session_memory.stamp_agent_report(
        session,  # type: ignore[arg-type]
        user_id="u1",
        memory_ids=ids,
        stamp_iso=STAMP,
    )
    expected = sorted(ids)
    step = session_memory.AGENT_REPORT_STAMP_SLICE
    assert _in_lists(session.statements) == [
        expected[start : start + step] for start in range(0, len(expected), step)
    ]
    assert len(session.statements) == 3


@pytest.mark.parametrize(
    ("function", "values"),
    [
        (session_memory.promote_and_stamp, {"tier": "episodic"}),
        (session_memory.stamp_consolidated, {}),
    ],
)
async def test_consolidation_stamps_slice_the_sorted_ids(function, values) -> None:
    session = _RecordingSession()
    await function(
        session,  # type: ignore[arg-type]
        memory_ids=[9, 2, 7, 1, 8, 3, 6],
        stamp_iso=STAMP,
        chunk_size=3,
        **values,
    )
    assert _in_lists(session.statements) == [[1, 2, 3], [6, 7, 8], [9]]


@pytest.mark.parametrize(
    "function", [session_memory.promote_and_stamp, session_memory.stamp_consolidated]
)
async def test_consolidation_stamps_accept_an_empty_list(function) -> None:
    session = _RecordingSession()
    values = {"tier": "episodic"} if function is session_memory.promote_and_stamp else {}
    await function(session, memory_ids=[], stamp_iso=STAMP, **values)  # type: ignore[arg-type]
    assert session.statements == []
