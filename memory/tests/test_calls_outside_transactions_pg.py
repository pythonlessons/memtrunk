"""PostgreSQL proof that no transaction is open while a writer waits for a slow call.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set. It
also repeats the race scenarios of test_calls_outside_transactions.py on PostgreSQL, where the
two sides use separate connections and READ COMMITTED snapshots.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import text, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import adjudicator
from memtrunk_memory.repositories import digest_spend, session_memory
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryPrincipal,
    MemoryPrincipalOrg,
)
from memtrunk_memory.shared.settings import get_memory_settings
from tests import erase_race_support as race
from tests.held_call_scenarios import (
    PLANNING_CALLS,
    closed_target,
    concurrent_fold,
    erase_inside,
    withdraw_inside,
)
from tests.held_call_support import (
    CALLS,
    PLACES,
    WITHDRAWALS,
    Calls,
    idle_in_transaction,
    writer,
)
from tests.settings_support import reset_settings_caches
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)

APPLIERS = ("digest", "mining", "report", "turns")
_WORKER_TIMEOUT_MS = 120_000


@pytest_asyncio.fixture
async def bed(pg_sessionmaker, monkeypatch):
    """The fake models, a statement timeout that a slow host cannot reach, and empty tables."""
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    get_memory_settings.cache_clear()
    race.configure(monkeypatch)
    await api.set_memory_settings(
        {
            "consolidationMaxRequestsPerMinute": 0.0,
            "consolidationStatementTimeoutMs": _WORKER_TIMEOUT_MS,
        }
    )
    yield pg_sessionmaker
    async with pg_sessionmaker() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


@pytest.mark.parametrize("place", PLACES)
async def test_no_session_is_idle_in_a_transaction_during_a_slow_call(
    bed, monkeypatch, place: str
) -> None:
    calls = Calls(probe=lambda: idle_in_transaction(bed))
    job = await writer(bed, monkeypatch, place, calls)

    await job.run()

    assert set(calls.seen) >= CALLS[place]
    assert calls.readings == dict.fromkeys(calls.readings, 0)
    assert "session_memory.content" in await race.leaks(bed, "yaksecond")


async def test_the_probe_sees_a_session_that_is_idle_in_a_transaction(bed) -> None:
    async with bed() as session:
        await session.execute(text("SELECT 1"))

        assert await idle_in_transaction(bed) == 1

    assert await idle_in_transaction(bed) == 0


@pytest.mark.parametrize("kind", race.ERASES)
@pytest.mark.parametrize("point", PLANNING_CALLS)
@pytest.mark.parametrize("place", PLACES)
async def test_an_erase_inside_a_planning_call_stops_the_write_on_postgresql(
    bed, monkeypatch, place: str, point: str, kind: str
) -> None:
    await erase_inside(bed, monkeypatch, place, point, kind)


@pytest.mark.parametrize("withdrawal", WITHDRAWALS)
@pytest.mark.parametrize("place", PLACES)
async def test_a_consent_that_is_withdrawn_during_a_call_stops_the_write_on_postgresql(
    bed, monkeypatch, place: str, withdrawal: str
) -> None:
    await withdraw_inside(bed, monkeypatch, place, "adjudicator", withdrawal)


@pytest.mark.parametrize("place", APPLIERS)
async def test_a_fold_during_the_calls_of_another_writer_is_not_lost_on_postgresql(
    bed, monkeypatch, place: str
) -> None:
    await concurrent_fold(bed, monkeypatch, place)


@pytest.mark.parametrize("place", APPLIERS)
async def test_a_target_that_another_writer_closed_keeps_its_successor_on_postgresql(
    bed, monkeypatch, place: str
) -> None:
    await closed_target(bed, monkeypatch, place)


@pytest.mark.parametrize("place", ["digest", "report", "turns", "shadow"])
async def test_the_planning_reads_run_at_the_worker_statement_timeout(
    bed, monkeypatch, place: str
) -> None:
    """The reads of the plans and of the adjudicator have the raised timeout that the write
    transaction has."""
    seen: list[tuple[str, str]] = []

    def record(owner: Any, name: str) -> None:
        real = getattr(owner, name)

        async def reading(*args: Any, **kwargs: Any) -> Any:
            found = await real(*args, **kwargs)
            # The admission reads the spend of the day with no session.
            if session := kwargs.get("session"):
                setting = "SELECT setting FROM pg_settings WHERE name = 'statement_timeout'"
                seen.append((name, await session.scalar(text(setting))))
            return found

        monkeypatch.setattr(owner, name, reading)

    job = await writer(bed, monkeypatch, place, Calls())
    reads = (
        (session_memory, "get_semantic_facts"),
        (session_memory, "nearest_semantic_facts"),
        (digest_spend, "get_daily_cost"),
        (adjudicator, "resolve_summarizer_for_user"),
    )
    for owner, name in reads:
        record(owner, name)

    await job.run()

    assert set(seen) == {(name, str(_WORKER_TIMEOUT_MS)) for _, name in reads}


@pytest.mark.parametrize("auth", ["true", "false"], ids=["multi-tenant", "local"])
@pytest.mark.parametrize("mirror", [MemoryPrincipal, MemoryPrincipalOrg], ids=["user", "org"])
async def test_a_mirror_write_waits_for_a_writer_that_checked_the_consent(
    bed, monkeypatch, mirror: Any, auth: str
) -> None:
    """The check locks the mirror rows, so no withdrawal commits between it and the commit."""
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    job = await writer(bed, monkeypatch, "digest", Calls())
    async with bed() as session, session.begin():
        session.add(
            MemoryPrincipalOrg(orgId="org-1", memoryEnabled=True, active=True, syncedAt=race.TS)
        )
        await session.execute(update(MemoryPrincipal).values(orgId="org-1"))
    writes: list[asyncio.Task[None]] = []
    waited: list[bool] = []

    async def mirror_write() -> None:
        async with bed() as session, session.begin():
            await session.execute(update(mirror).values(syncedAt="2026-01-01T00:00:00.000Z"))

    async def start_the_mirror_write() -> None:
        writes.append(asyncio.ensure_future(mirror_write()))
        waited.append(await race.waits_for_a_lock(bed, writes[0]))

    race.during(
        monkeypatch, session_memory, "promote_and_stamp", start_the_mirror_write, before=True
    )

    assert await job.run() == 1
    await writes[0]

    assert waited == [True]
