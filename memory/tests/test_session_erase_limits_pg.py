"""PostgreSQL proof of the session erase limits.

Runs ONLY against a live PostgreSQL, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set. SQLite
cannot show these points:

* asyncpg refuses a statement with more than 32767 bind parameters;
* the queries over JSON source lists compile and run;
* a real deadlock ends an erase, and the erase runs again.

The scenarios are in session_erase_support.py.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable
from typing import Any

import asyncpg
import pytest

from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall, AdminResult
from memtrunk_memory.repositories import erase_guard, session_erasure
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings
from tests import session_erase_support as support
from tests.capture_support import capture_turn
from tests.erase_race_support import waits_for_a_lock
from tests.session_erase_support import PROJECT, add, memory, new_user
from tests.test_migration_revisions_pg import _dsn
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)


async def test_a_session_of_more_ids_than_a_statement_can_bind_erases(pg_sessionmaker) -> None:
    # asyncpg binds at most 32767 parameters. SQLAlchemy sends a list of values that a statement
    # uses two times only once, so the set itself must pass the limit.
    await support.large_session_erases(33_000)


async def test_a_large_session_with_mixed_lineage_refuses(pg_sessionmaker) -> None:
    await support.large_session_with_mixed_lineage_refuses(5_001)


@pytest.mark.parametrize("order", [("s1", "s2"), ("s2", "s1")], ids="-".join)
async def test_a_shared_relation_goes_with_its_last_session(
    pg_sessionmaker, order: tuple[str, str]
) -> None:
    await support.shared_relation_goes_with_its_last_session(order)


async def test_an_erase_of_both_sessions_deletes_their_relation(pg_sessionmaker) -> None:
    await support.both_sessions_in_one_erase()


async def test_each_relation_keeps_its_remaining_sources(pg_sessionmaker) -> None:
    await support.each_relation_keeps_its_remaining_sources()


@pytest.mark.parametrize("level", [1, 2])
async def test_a_missing_parent_in_a_chain_of_derived_rows_refuses(
    pg_sessionmaker, level: int
) -> None:
    await support.chain_with_a_missing_parent(level)


async def _deadlocked(url: str, row_id: int, turn_id: int, erase: Awaitable[Any]) -> Any:
    """Run *erase* into a deadlock with a second connection and return its result.

    The writer locks a capture turn, which the erase deletes after its memory rows. When the
    erase waits for that lock, the writer updates a memory row that the erase deleted. Only the
    erase has a short ``deadlock_timeout``, so PostgreSQL ends the erase."""
    writer = await asyncpg.connect(**_dsn(url))
    try:
        async with writer.transaction():
            await writer.execute("SET LOCAL deadlock_timeout = '60s'")
            await writer.execute(
                'UPDATE memory_capture_turn SET project = project WHERE "id" = $1', turn_id
            )
            task = asyncio.ensure_future(erase)
            async with asyncio.timeout(30):
                assert await waits_for_a_lock(get_memory_sessionmaker(), task)
            await writer.execute(
                'UPDATE session_memory SET "content" = "content" WHERE "id" = $1', row_id
            )
        return await task
    finally:
        await writer.close()


@pytest.mark.parametrize("kind", ["session", "project"])
async def test_an_erase_that_a_real_deadlock_ends_runs_again(
    pg_sessionmaker, migrated_url: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    owner = await asyncpg.connect(**_dsn(migrated_url))
    try:
        name = migrated_url.rsplit("/", 1)[1]
        # The writer must join the wait before the deadlock check of the erase.
        await owner.execute(f"ALTER DATABASE \"{name}\" SET deadlock_timeout = '3s'")
    finally:
        await owner.close()
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    get_memory_settings.cache_clear()
    monkeypatch.setattr(erase_guard, "_PAUSE_S", 0)
    user = new_user()
    (row_id,) = await add(memory(user))
    turn = capture_turn(
        userId=user, project=PROJECT, sessionId="s1", role="user", content="t", ts=support.stamp(1)
    )
    async with pg_sessionmaker() as session, session.begin():
        session.add(turn)
    module = session_erasure if kind == "session" else admin_projects
    real = module.lock_for_erase
    attempts: list[str] = []

    async def counted(session: Any, user_id: str) -> None:
        attempts.append(user_id)
        await real(session, user_id)

    monkeypatch.setattr(module, "lock_for_erase", counted)
    actor = support.actor(user)
    body = {"project": PROJECT, "sessionIds": ["s1"]}
    erase = (
        admin_sessions.erase_sessions(actor, AdminCall(body=body))
        if kind == "session"
        else admin_projects.delete_project(actor, AdminCall(body={"project": PROJECT}))
    )

    result: AdminResult = await _deadlocked(migrated_url, row_id, turn.id, erase)

    assert len(attempts) == 2
    if kind == "session":
        assert result.body["deleted"]["session_memory"] == 1
        assert result.body["deleted"]["memory_capture_turn"] == 1
    else:
        assert result.body["deletedMemories"] == 1
    assert await support.memory_ids(user) == set()
