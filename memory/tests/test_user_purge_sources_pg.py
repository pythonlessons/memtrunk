"""The user purge of ``test_user_purge_sources.py`` on live PostgreSQL, with its erase lock.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set. The
module migrates its own scratch database to head."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import text

from memtrunk_memory.repositories import purge
from memtrunk_memory.repositories.erase_guard import try_writer_lock
from memtrunk_memory.shared.models import MemoryBase
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)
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

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)


async def _clear(sm: Sessionmaker) -> None:
    async with sm() as session, session.begin():
        for table in [NOTES, *reversed(MemoryBase.metadata.sorted_tables)]:
            await session.execute(table.delete())


@pytest_asyncio.fixture
async def sm(pg_sessionmaker: Sessionmaker) -> AsyncIterator[Sessionmaker]:
    async with pg_sessionmaker() as session, session.begin():
        await session.execute(
            text(
                "CREATE TABLE IF NOT EXISTS addon_purge_note "
                '(id serial PRIMARY KEY, "userId" text NOT NULL)'
            )
        )
    yield pg_sessionmaker
    await _clear(pg_sessionmaker)


@pytest.mark.parametrize("source", SOURCES, ids=lambda m: m.__tablename__)
async def test_a_row_that_a_hook_stored_during_the_purge_goes_with_its_source(
    sm, monkeypatch, source: Any
) -> None:
    await check_a_hook_row_goes(sm, monkeypatch, source, stops=True)


async def test_the_provider_runs_under_the_erase_lock_of_the_user(sm, monkeypatch) -> None:
    addon = register(monkeypatch)
    await seed_sources(sm)
    writers: list[bool] = []

    async def writer() -> None:
        async with sm() as session, session.begin():
            writers.append(await try_writer_lock(session, USER))

    addon.inside = writer

    await purge.delete_by_user(sm, USER)

    assert writers == [False, False, False]


async def test_a_purge_that_stops_after_any_batch_leaves_no_child_row(sm, monkeypatch) -> None:
    await check_a_stopped_purge_leaves_no_child(sm, monkeypatch, lambda: _clear(sm))
