"""The parked expiry statements and their lock, on PostgreSQL.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import select, update

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.repositories import parked_turns, unread_turns
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    MemoryBase,
    MemoryPrincipal,
    SessionMemory,
)
from memtrunk_memory.shared.settings import get_memory_settings
from tests import parked_expiry_support as parked
from tests.erase_race_support import (
    ERASED,
    OTHER_PROJECT,
    PROJECT,
    USER,
    Model,
    configure,
    install,
)
from tests.held_call_support import add_principal
from tests.settings_support import reset_settings_caches
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)


@pytest_asyncio.fixture
async def bed(pg_sessionmaker, monkeypatch):
    """The migrated scratch database in multi-tenant mode, with empty tables after each test."""
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    reset_settings_caches()
    get_memory_settings.cache_clear()
    yield pg_sessionmaker
    async with pg_sessionmaker() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


async def _closed_session(sm) -> list[int]:
    await add_principal(sm)
    await parked.switch(sm, on=False)
    ids = [await parked.turn(sm), await parked.turn(sm, role="assistant")]
    await parked.park(sm)
    return ids


@pytest.mark.parametrize("action", parked.ACTIONS)
@pytest.mark.parametrize("mode", parked.MODES)
async def test_the_turns_of_a_closed_project_expire(bed, mode: str, action: str) -> None:
    ids = await _closed_session(bed)
    await parked.newer_day(bed)
    await parked.settings(mode, action)

    assert await parked.sweep(bed) == 2

    assert await parked.kept(bed, ids) == []
    assert await parked.archived(bed) == (ids if action == "retain-inactive" else [])


async def test_an_open_switch_wakes_the_job_and_keeps_the_turns(bed) -> None:
    ids = await _closed_session(bed)
    await parked.switch(bed, on=True)
    await parked.settings()

    assert await parked.sweep(bed) == 0

    assert await parked.kept(bed, ids) == ids
    old = await parked_turns.old_parked_turns(
        bed, cutoff_iso=parked.NEWER, grace_cutoff_iso=None, deadline=0.0, failures=[]
    )
    assert old == []


async def test_a_switch_waits_for_the_delete_that_read_the_gate(bed, monkeypatch) -> None:
    """The delete transaction holds a shared lock of the mirror row. So a mirror write that opens
    the switch commits after the delete, never between the read of the gate and the delete."""
    ids = await _closed_session(bed)
    await parked.settings()
    entered, release = asyncio.Event(), asyncio.Event()
    real = parked_turns.delete_parked_turns

    async def held(*args: Any, **kwargs: Any) -> int:
        entered.set()
        await release.wait()
        return await real(*args, **kwargs)

    async def write_mirror() -> None:
        async with bed() as session, session.begin():
            await session.execute(
                update(MemoryPrincipal).values(version=MemoryPrincipal.version + 1)
            )

    monkeypatch.setattr(parked_turns, "delete_parked_turns", held)
    swept = asyncio.create_task(parked.sweep(bed))
    await asyncio.wait_for(entered.wait(), timeout=30)
    writing = asyncio.create_task(write_mirror())
    done, _pending = await asyncio.wait({writing}, timeout=1)
    assert not done
    release.set()

    assert await asyncio.wait_for(swept, timeout=30) == 2
    await asyncio.wait_for(writing, timeout=30)
    assert await parked.kept(bed, ids) == []


@pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
async def test_a_session_of_two_projects_is_read_and_expired_by_project(
    bed, monkeypatch, auth: str
) -> None:
    """PROJECT is open and OTHER_PROJECT is off. Each has a turn with no project behind it."""
    monkeypatch.setenv("AUTH_ENABLED", auth)
    configure(monkeypatch)
    await add_principal(bed)
    await parked.switch(bed, on=False, project=OTHER_PROJECT)
    owners = (PROJECT, None, OTHER_PROJECT, None, PROJECT)
    ids = [
        await parked.turn(bed, project=owner, ts=f"2020-01-0{day}T00:00:00.000Z")
        for day, owner in enumerate(owners, 1)
    ]
    async with bed() as session:
        unread = await unread_turns.unread_projects(session, user_id=USER, session_ids=[ERASED])
    assert [(group.project, group.turns) for group in unread[ERASED]] == [
        (PROJECT, 3),
        (OTHER_PROJECT, 2),
    ]
    assert unread[ERASED][0].newest_ts == "2020-01-05T00:00:00.000Z"
    assert unread[ERASED][0].chars > 0
    install(monkeypatch, Model(), "digest")

    assert await consolidation.consolidate_working_to_episodic(bed) == 1
    assert await consolidation.consolidate_working_to_episodic(bed) == 0

    async with bed() as session:
        digest = await session.scalar(select(SessionMemory).where(SessionMemory.role == "summary"))
        job = await session.scalar(select(ConsolidationJob))
    assert (digest.project, digest.sourceIds) == (PROJECT, [ids[0], ids[1], ids[4]])
    assert (job.status, job.lastDeferReason, job.project) == ("pending", "gate_off", OTHER_PROJECT)
    await parked.settings()
    await parked.sweep(bed)
    assert await parked.kept(bed, ids[2:4]) == []
