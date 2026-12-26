"""The write of a project before a retention delete, on PostgreSQL.

``test_memory_retention_pg.py`` imports and runs it, with its database fixtures.
"""

from __future__ import annotations

from sqlalchemy import event, select

from memtrunk_memory import api
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories.erase_guard import lock_for_erase
from memtrunk_memory.shared.models import SessionMemory
from tests.test_memory_retention_batches import _seed, _stamp, _turn


async def test_the_sweep_writes_the_project_under_its_locks_on_postgresql(pg_sessionmaker) -> None:
    """While an erase of the user holds its lock, the batch deletes nothing. After it, the batch
    locks the rows to delete, then writes the project, then deletes."""
    await api.set_memory_settings(
        {
            "memoryRetentionDays": 1,
            "memoryRetentionMode": "calendar-days",
            "memoryRetentionAction": "delete",
            "memoryConsolidationEnabled": True,
        }
    )
    turns = [
        _turn("anchor", days_ago=10, project="/work/project-a", consolidatedAt=_stamp(9)),
        _turn("loose", days_ago=0, project=None),
    ]
    for turn in turns:
        turn.sessionId = "s"
    anchor, loose = await _seed(*turns)
    rows = select(SessionMemory.id, SessionMemory.project).order_by(SessionMemory.id)

    async with pg_sessionmaker() as erase, erase.begin():
        await lock_for_erase(erase, "a")
        assert await enrichment.run_memory_sweep(pg_sessionmaker) == 0
    async with pg_sessionmaker() as session:
        assert list(await session.execute(rows)) == [(anchor, "/work/project-a"), (loose, None)]

    statements: list[str] = []

    def record(_conn, _cursor, statement, *_rest) -> None:
        statements.append(statement)

    engine = pg_sessionmaker.kw["bind"].sync_engine
    event.listen(engine, "before_cursor_execute", record)
    try:
        assert await enrichment.run_memory_sweep(pg_sessionmaker) == 1
    finally:
        event.remove(engine, "before_cursor_execute", record)

    async with pg_sessionmaker() as session:
        assert list(await session.execute(rows)) == [(loose, "/work/project-a")]
    steps = [
        next(number for number, text in enumerate(statements) if found(text))
        for found in (
            lambda text: "FROM session_memory" in text and text.rstrip().endswith("FOR UPDATE"),
            lambda text: text.startswith("UPDATE session_memory SET project"),
            lambda text: text.startswith("DELETE FROM session_memory "),
        )
    ]
    assert steps == sorted(steps)
