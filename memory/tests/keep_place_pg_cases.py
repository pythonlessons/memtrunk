"""The write of a project before a retention delete, on PostgreSQL.

``test_memory_retention_pg.py`` imports and runs it, with its database fixtures.
"""

from __future__ import annotations

import uuid

from sqlalchemy import event, select

from memtrunk_memory import api
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories.erase_guard import lock_for_erase
from memtrunk_memory.shared.models import SessionMemory
from tests.test_memory_retention_batches import _seed, _stamp, _turn
from tests.test_migration_revisions_pg import _columns, _execute, _fetch, _migrate, _url, _version

# The inserts of a service of the last release, which names no placedProject.
_OLD_INSERTS = {
    "session_memory": (
        'INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", project) '
        "VALUES ('u', 'n', 'user', 'text', 'n', NULL)"
    ),
    "session_memory_archive": (
        'INSERT INTO session_memory_archive ("memoryId", "userId", ts, role, tier, "archivedAt") '
        "VALUES (1, 'u', 'n', 'user', 'working', 'n')"
    ),
    "memory_capture_turn": (
        'INSERT INTO memory_capture_turn ("captureKey", ts, "userId", role, content) '
        "VALUES (md5(random()::text), 'n', 'u', 'user', 'text')"
    ),
}


def test_revision_0027_adds_the_column_to_filled_tables_on_postgresql() -> None:
    name = f"mtplace_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    url = _url(name)
    try:
        _migrate(url, "upgrade", "0026_consolidation_job_revive")
        for insert in _OLD_INSERTS.values():
            _execute(url, insert)

        _migrate(url, "upgrade", "0027_placed_project")

        assert _version(url) == "0027_placed_project"
        assert _columns(url, "placedProject") == {
            (table, "placedProject", "YES", "") for table in _OLD_INSERTS
        }
        for table, insert in _OLD_INSERTS.items():
            _execute(url, insert)
            assert _fetch(url, f'SELECT "placedProject" FROM {table}') == [(None,), (None,)]
        _migrate(url, "downgrade", "0026_consolidation_job_revive")
        assert _columns(url, "placedProject") == set()
        for table in _OLD_INSERTS:
            assert _fetch(url, f"SELECT count(*) FROM {table}") == [(2,)]
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


async def test_the_sweep_stores_the_place_under_its_locks_on_postgresql(pg_sessionmaker) -> None:
    """While an erase of the user holds its lock, the batch deletes nothing. After it, the batch
    locks the rows to delete, then stores the place, then deletes."""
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
    rows = select(SessionMemory.id, SessionMemory.project, SessionMemory.placedProject).order_by(
        SessionMemory.id
    )

    async with pg_sessionmaker() as erase, erase.begin():
        await lock_for_erase(erase, "a")
        assert await enrichment.run_memory_sweep(pg_sessionmaker) == 0
    async with pg_sessionmaker() as session:
        assert list(await session.execute(rows)) == [
            (anchor, "/work/project-a", None),
            (loose, None, None),
        ]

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
        assert list(await session.execute(rows)) == [(loose, None, "/work/project-a")]
    steps = [
        next(number for number, text in enumerate(statements) if found(text))
        for found in (
            lambda text: "FROM session_memory" in text and text.rstrip().endswith("FOR UPDATE"),
            lambda text: text.startswith('UPDATE session_memory SET "placedProject"'),
            lambda text: text.startswith("DELETE FROM session_memory "),
        )
    ]
    assert steps == sorted(steps)
