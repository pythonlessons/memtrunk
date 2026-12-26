"""The write of a project before a retention delete, on PostgreSQL.

``test_memory_retention_pg.py`` imports and runs it, with its database fixtures.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from sqlalchemy import event, select, text

from memtrunk_memory import api
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import erased_turns, session_memory
from memtrunk_memory.repositories.erase_guard import lock_for_erase
from memtrunk_memory.shared.models import SessionMemory
from tests import erase_race_support as race
from tests.capture_support import capture_turn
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


async def _waits_for_a_lock(sm, task: asyncio.Task) -> bool:
    """Whether a statement of the database waits for a lock, before *task* ends."""
    waiting = text(
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE datname = current_database() AND wait_event_type = 'Lock'"
    )
    for _ in range(200):
        async with sm() as session:
            if await session.scalar(waiting):
                return True
        if task.done():
            break
        await asyncio.sleep(0.02)
    return False


@pytest.mark.parametrize("first", ["sweep", "enrichment"])
async def test_a_sweep_and_an_enrichment_of_one_turn_see_each_other_on_postgresql(
    pg_sessionmaker, monkeypatch, first: str
) -> None:
    """The sweep has read the places, or the enrichment has read the place of the captured turn,
    and neither has committed. The other one waits, so the new memory row gets the place."""
    race.configure(monkeypatch)
    await api.set_memory_settings(
        {
            "memoryRetentionDays": 1,
            "memoryRetentionMode": "calendar-days",
            "memoryRetentionAction": "delete",
        }
    )
    anchor = _turn("anchor", days_ago=10, project="/work/project-a", consolidatedAt=_stamp(9))
    anchor.sessionId = "s"
    await _seed(anchor)
    async with pg_sessionmaker() as session, session.begin():
        captured = capture_turn(
            userId="a",
            sessionId="s",
            ts=_stamp(0),
            role="user",
            content="The user asked about the invoices of the billing service.",
            project=None,
        )
        session.add(captured)
    paused, resume = asyncio.Event(), asyncio.Event()
    owner, name = (
        (erased_turns, "_through") if first == "sweep" else (session_memory, "carry_places")
    )
    real = getattr(owner, name)

    async def pause(*args: Any) -> Any:
        result = await real(*args)
        paused.set()
        await resume.wait()
        return result

    monkeypatch.setattr(owner, name, pause)

    async def sweep() -> int:
        async with pg_sessionmaker() as session, session.begin():
            return await session_memory.delete_old(session, _stamp(5), limit=10)

    async def enrich() -> int:
        return await enrichment.enrich_batch(pg_sessionmaker)

    one, two = (sweep, enrich) if first == "sweep" else (enrich, sweep)
    held = asyncio.create_task(one())
    await asyncio.wait_for(paused.wait(), timeout=30)
    other = asyncio.create_task(two())
    waited = await _waits_for_a_lock(pg_sessionmaker, other)
    resume.set()

    assert await held == 1 and await asyncio.wait_for(other, timeout=30) == 1
    assert waited
    async with pg_sessionmaker() as session:
        statement = select(SessionMemory.project, SessionMemory.placedProject).where(
            SessionMemory.sessionContentId == captured.id
        )
        assert (await session.execute(statement)).one() == (None, "/work/project-a")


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
