"""Tier-2 live-PostgreSQL proof of the cross-path twin check.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The module creates its own scratch database with the
tables ``memory_capture_turn``, ``memory_principal`` and ``memory_principal_project`` only, so the
test needs no pgvector extension. The SQLite tests in
test_capture_cross_path_dedupe.py cannot show these facts:

* two writers of one session, one per path, store one row, because the advisory lock of the
  session makes the second writer wait and then read the first row;
* the lock key is the one that the check takes: a writer that holds it blocks the check;
* a database error inside the check rolls back to its savepoint, so the insert still runs.

Every test uses a fresh random ``userId`` and deletes its rows afterwards.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from memtrunk_memory._facade.capture import capture_turns
from memtrunk_memory.ingestion.direct_ingest import execute_service_ingest
from memtrunk_memory.repositories import capture_inbox
from memtrunk_memory.shared.capture import CaptureTurn
from memtrunk_memory.shared.memory_service_wire import IngestServiceRequest
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    MemoryPrincipal,
    MemoryPrincipalProject,
)
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_migration_revisions_pg import _execute, _url

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

SESSION = "s1"
TS = "2026-01-01T10:00:00.000Z"
LATER = "2026-01-01T10:00:05.000Z"


@pytest.fixture(scope="module")
def capture_url() -> Iterator[str]:
    name = f"mtcapture_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        dialect = postgresql.dialect()
        for model in (MemoryCaptureTurn, MemoryPrincipal, MemoryPrincipalProject):
            table = model.__table__
            _execute(_url(name), str(CreateTable(table).compile(dialect=dialect)))
            for index in table.indexes:
                _execute(_url(name), str(CreateIndex(index).compile(dialect=dialect)))
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def pg_sessionmaker(monkeypatch: pytest.MonkeyPatch, capture_url: str):
    monkeypatch.setenv("MEMORY_DATABASE_URL", capture_url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", capture_url)
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    yield db_engine.get_memory_sessionmaker()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    get_memory_settings.cache_clear()


@pytest_asyncio.fixture
async def user(pg_sessionmaker):
    owner = f"test-capture-{uuid.uuid4().hex}"
    yield owner
    async with pg_sessionmaker() as session:
        await session.execute(delete(MemoryCaptureTurn).where(MemoryCaptureTurn.userId == owner))
        await session.commit()


async def _hook(owner: str, content: str, ts: str = TS) -> Any:
    request = IngestServiceRequest(
        user_id=owner,
        project="/work/proj",
        session_id=SESSION,
        turns=[{"role": "user", "content": content, "ts": ts, "turn_id": content}],
        check_capture_consent=False,
    )
    return await execute_service_ingest(request)


def _live(owner: str, content: str, ts: str = TS) -> CaptureTurn:
    return CaptureTurn(
        capture_key=f"rt:{uuid.uuid4().hex}",
        ts=ts,
        user_id=owner,
        role="user",
        content=content,
        session_id=SESSION,
    )


async def _keys(sm, owner: str) -> list[str]:
    async with sm() as session:
        stmt = select(MemoryCaptureTurn.captureKey).where(MemoryCaptureTurn.userId == owner)
        return list(await session.scalars(stmt))


async def test_one_turn_from_two_paths_at_the_same_time_is_stored_once(
    pg_sessionmaker, user: str
) -> None:
    contents = [f"racing sentence {n}" for n in range(12)]
    hooks = [_hook(user, content) for content in contents]
    proxies = [capture_turns([_live(user, content, LATER)]) for content in contents]
    await asyncio.gather(*hooks, *proxies)
    keys = await _keys(pg_sessionmaker, user)
    assert len(keys) == len(contents)


async def test_the_check_waits_for_the_session_lock_and_then_sees_the_committed_row(
    pg_sessionmaker, user: str
) -> None:
    async with pg_sessionmaker() as holder, holder.begin():
        await holder.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
            {"key": f"{user}:{SESSION}"},
        )
        waiting = asyncio.create_task(capture_turns([_live(user, "held sentence", LATER)]))
        await asyncio.sleep(0.5)
        assert not waiting.done()
        hook_row = CaptureTurn(
            capture_key="imp:ingest:s1:x",
            ts=TS,
            user_id=user,
            role="user",
            content="held sentence",
            session_id=SESSION,
        )
        await capture_inbox.insert_turns(holder, [hook_row])
    result = await asyncio.wait_for(waiting, 10)
    assert (result.accepted, result.duplicates) == (0, 1)
    assert await _keys(pg_sessionmaker, user) == ["imp:ingest:s1:x"]


async def test_a_database_error_in_the_check_rolls_back_to_its_savepoint_and_the_turn_is_stored(
    pg_sessionmaker, user: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(session, *_: Any) -> Any:
        await session.execute(text("SELECT 1/0"))

    monkeypatch.setattr(capture_inbox, "_recent_rows", broken)
    result = await capture_turns([_live(user, "stored anyway")])
    assert result.accepted == 1
    assert len(await _keys(pg_sessionmaker, user)) == 1
