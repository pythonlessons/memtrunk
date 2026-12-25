"""Live-PostgreSQL proof of two purges.

The hidden-row purge: batch deletes, id windows and the marker. SQLite tests cannot show how
PostgreSQL evaluates the hidden marker over a closed row with NULL ``originClass`` or
``sessionKind``. These tests seed their rows under a fresh random owner and delete them afterwards.

The user purge: the add-on rows that a hook stores while it runs, its erase lock and its child
rows. The scenarios are in user_purge_support.py. These tests empty every table afterwards.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py).
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select, text

from memtrunk_memory.ingestion import subagent_turn_facts_purge as purge
from memtrunk_memory.repositories import purge as user_purge
from memtrunk_memory.repositories.erase_guard import try_writer_lock
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryConcept,
    SessionMemory,
    SubagentTurnFactRun,
)
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_migration_revisions_pg import _execute, _migrate, _url
from tests.user_purge_support import (
    NOTES,
    SOURCES,
    USER,
    Sessionmaker,
    check_a_hook_row_goes,
    check_a_stopped_purge_leaves_no_child,
    register,
    seed_sources,
)

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

TS = "2026-01-01T00:00:00Z"


@pytest.fixture(scope="module")
def migrated_url() -> Iterator[str]:
    name = f"mtpurge_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def pg_sessionmaker(monkeypatch, migrated_url):
    monkeypatch.setenv("MEMORY_DATABASE_URL", migrated_url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", migrated_url)
    monkeypatch.setattr(purge, "_BATCH_PAUSE_S", 0)
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    yield db_engine.get_memory_sessionmaker()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    get_memory_settings.cache_clear()


@pytest_asyncio.fixture
async def owner(pg_sessionmaker):
    name = f"test-purge-{uuid.uuid4().hex}"
    yield name
    async with pg_sessionmaker() as session:
        mine = select(SessionMemory.id).where(SessionMemory.userId == name)
        await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId.in_(mine)))
        await session.execute(delete(SessionMemory).where(SessionMemory.userId == name))
        await session.execute(delete(SubagentTurnFactRun).where(SubagentTurnFactRun.userId == name))
        await session.commit()


def _row(owner: str, **change: Any) -> SessionMemory:
    return SessionMemory(
        **{
            "userId": owner,
            "ts": TS,
            "role": "fact",
            "tier": "semantic",
            "content": "text",
            "enrichedAt": TS,
        }
        | change
    )


def _hidden(owner: str, report_id: int, **change: Any) -> SessionMemory:
    marker = {
        "isLatest": False,
        "originClass": "agent",
        "sessionKind": "subagent",
        "sourceIds": [report_id],
    }
    return _row(owner, **marker | change)


def _run(owner: str, report_id: int, **change: Any) -> SubagentTurnFactRun:
    return SubagentTurnFactRun(
        **{
            "userId": owner,
            "reportId": report_id,
            "mode": "shadow",
            "arm": "shadow",
            "status": "ok",
            "createdAt": TS,
        }
        | change
    )


async def _purge(sm, owner: str, capsys: pytest.CaptureFixture[str]) -> str:
    await purge.run_purge(sm, users=[owner], approve=None)
    plan_hash = next(
        line.removeprefix("purge_hash=")
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("purge_hash=")
    )
    await purge.run_purge(sm, users=[owner], approve=plan_hash)
    return capsys.readouterr().out


async def _remaining(sm, owner: str) -> set[int]:
    async with sm() as session:
        return set(
            await session.scalars(select(SessionMemory.id).where(SessionMemory.userId == owner))
        )


async def test_a_large_purge_deletes_in_batches_and_spares_every_other_row(
    pg_sessionmaker, owner, capsys
):
    async with pg_sessionmaker() as session:
        report = _row(owner, tier="working", role="assistant")
        on_report = _row(owner, tier="working", role="assistant")
        session.add_all([report, on_report])
        await session.flush()
        hidden = [_hidden(owner, report.id) for _ in range(1_300)]
        kept = [
            _hidden(owner, report.id, isLatest=True),
            _row(owner, isLatest=False, originClass=None, sessionKind=None),
            _row(owner, isLatest=False, originClass="agent"),
            _hidden(owner, on_report.id),
        ]
        session.add_all([*hidden, *kept])
        await session.flush()
        session.add_all(
            [MemoryConcept(memoryId=hidden[0].id, userId=owner, concept="c")]
            + [MemoryConcept(memoryId=kept[0].id, userId=owner, concept="c")]
        )
        session.add_all(
            [
                _run(owner, report.id),
                _run(owner, on_report.id),
                _run(owner, on_report.id, mode="on", arm="on"),
            ]
        )
        await session.commit()
        survivors = {report.id, on_report.id, *(row.id for row in kept)}
    assert "purged hidden_rows=1300 ledger_rows=1" in await _purge(pg_sessionmaker, owner, capsys)
    assert await _remaining(pg_sessionmaker, owner) == survivors
    async with pg_sessionmaker() as session:
        concepts = (
            select(func.count()).select_from(MemoryConcept).where(MemoryConcept.userId == owner)
        )
        assert await session.scalar(concepts) == 1
        runs = select(func.count()).select_from(SubagentTurnFactRun)
        assert await session.scalar(runs.where(SubagentTurnFactRun.userId == owner)) == 2


async def test_the_purge_finds_hidden_rows_across_id_windows(
    pg_sessionmaker, owner, capsys, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(purge, "_PAGE_IDS", 7)
    async with pg_sessionmaker() as session:
        report = _row(owner, tier="working", role="assistant")
        session.add(report)
        await session.flush()
        rows = []
        for _ in range(30):
            rows += [_hidden(owner, report.id), _row(owner, tier="working", role="assistant")]
        session.add_all([*rows, _run(owner, report.id)])
        await session.commit()
        survivors = {report.id, *(row.id for row in rows[1::2])}
    assert "purged hidden_rows=30 ledger_rows=1" in await _purge(pg_sessionmaker, owner, capsys)
    assert await _remaining(pg_sessionmaker, owner) == survivors


async def _empty(sm: Sessionmaker) -> None:
    async with sm() as session, session.begin():
        for table in [NOTES, *reversed(MemoryBase.metadata.sorted_tables)]:
            await session.execute(table.delete())


@pytest_asyncio.fixture
async def user_bed(pg_sessionmaker):
    """The database with the table of the add-on, emptied after the test."""
    async with pg_sessionmaker() as session, session.begin():
        await session.execute(
            text(
                "CREATE TABLE IF NOT EXISTS addon_purge_note "
                '(id serial PRIMARY KEY, "userId" text NOT NULL)'
            )
        )
    yield pg_sessionmaker
    await _empty(pg_sessionmaker)


@pytest.mark.parametrize("source", SOURCES, ids=lambda m: m.__tablename__)
async def test_a_row_that_a_hook_stored_during_a_user_purge_goes_with_its_source(
    user_bed, monkeypatch, source: Any
) -> None:
    await check_a_hook_row_goes(user_bed, monkeypatch, source, stops=True)


async def test_the_erasure_provider_runs_under_the_erase_lock_of_the_user(
    user_bed, monkeypatch
) -> None:
    addon = register(monkeypatch)
    await seed_sources(user_bed)
    writers: list[bool] = []

    async def writer() -> None:
        async with user_bed() as session, session.begin():
            writers.append(await try_writer_lock(session, USER))

    addon.inside = writer

    await user_purge.delete_by_user(user_bed, USER)

    assert writers == [False, False, False]


async def test_a_user_purge_that_stops_after_any_batch_leaves_no_child_row(
    user_bed, monkeypatch
) -> None:
    await check_a_stopped_purge_leaves_no_child(user_bed, monkeypatch, lambda: _empty(user_bed))
