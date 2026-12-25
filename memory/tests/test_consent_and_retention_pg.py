"""The erase of loose turns, the retention rule of enrichment and a failed read of the parked
expiry, on PostgreSQL.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set.
"""

# ruff: noqa: F401, F811 -- the imported tests and fixtures are collected and requested by name

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator

import pytest
import pytest_asyncio
from sqlalchemy import event

from memtrunk_memory import api
from memtrunk_memory.repositories.erase_guard import try_writer_lock
from memtrunk_memory.shared.models import MemoryBase, SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_engine
from memtrunk_memory.shared.settings import get_memory_settings
from tests import erase_loose_turns_support as loose
from tests import parked_expiry_support as parked
from tests.erase_race_support import USER, configure
from tests.settings_support import reset_settings_caches
from tests.test_digest_chunk_coverage import QUIET
from tests.test_enrichment_retention_skip import (
    test_a_deleted_row_does_not_come_again,
    test_a_late_turn_that_no_digest_covers_gets_its_row,
    test_a_turn_that_no_digest_reads_is_not_made_again,
    test_active_days_count_each_scope_on_its_own,
    test_the_backlog_counts_leave_out_the_skipped_turns,
    test_the_lane_of_live_sessions_skips_the_same_turns,
)
from tests.test_erase_of_loose_turns import (
    test_a_captured_turn_that_waits_for_enrichment_is_erased_too,
    test_a_session_erase_deletes_the_chunks_of_a_turn_that_it_takes,
    test_a_session_erase_takes_the_turns_that_follow_its_project,
    test_an_archived_turn_places_but_does_not_wait,
    test_an_erase_takes_only_the_turns_that_follow_its_project,
    test_captured_turns_of_one_time_keep_their_order,
    test_no_digest_reads_a_turn_of_the_erased_project,
    test_the_project_counts_hold_the_turns_that_an_erase_takes,
    test_the_session_counts_hold_the_turns_that_an_erase_takes,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)
from tests.test_parked_expiry_failures import _parked_user, warnings

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)


@pytest_asyncio.fixture
async def sm(pg_sessionmaker, monkeypatch):
    """The migrated scratch database of one tenant, with empty tables after each test."""
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    configure(monkeypatch)
    reset_settings_caches()
    get_memory_settings.cache_clear()
    await api.set_memory_settings(QUIET)
    yield pg_sessionmaker
    async with pg_sessionmaker() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


async def test_a_session_erase_waits_for_a_writer_before_it_places_the_turns(sm) -> None:
    await loose.add(sm, 1, loose.B)
    follower = "a turn that a writer stores while the erase waits"
    async with sm() as writer:
        assert await try_writer_lock(writer, USER)
        writer.add(
            SessionMemory(
                userId=USER,
                sessionId=loose.SESSION,
                ts=loose.ts(2),
                role="user",
                content=follower,
                tier="working",
                enrichedAt=loose.ts(2),
            )
        )
        await writer.flush()
        erasing = asyncio.create_task(loose.erase_sessions())
        done, _pending = await asyncio.wait({erasing}, timeout=1)
        assert not done
        await writer.commit()

    result = await asyncio.wait_for(erasing, timeout=30)

    assert result["deleted"]["session_memory"] == 2
    assert await loose.stored_texts(sm) == set()


@pytest.fixture
def sql_error(sm) -> Iterator[list]:
    """Replace each statement that an installed rule names with one that PostgreSQL refuses."""
    engine = get_memory_engine().sync_engine
    rules: list = []

    def listener(_conn, _cursor, statement, parameters, _context, _many):
        if any(rule(statement, tuple(parameters)) for rule in rules):
            return "SELECT 1/0", ()
        return statement, parameters

    event.listen(engine, "before_cursor_execute", listener, retval=True)
    yield rules
    event.remove(engine, "before_cursor_execute", listener)


@pytest.mark.parametrize(
    "fails",
    [
        lambda statement, params: (
            "GROUP BY consolidation_job.id" in statement and "healthy" not in params
        ),
        lambda statement, params: "turns_before" in statement and "broken" in params,
    ],
    ids=["first_statement", "placing_pass"],
)
async def test_a_real_sql_error_of_one_user_leaves_the_others(
    sm, sql_error, warnings, fails
) -> None:
    broken = await _parked_user(sm, "broken", loose=True)
    healthy = await _parked_user(sm, "healthy", loose=True)
    await parked.settings()
    sql_error.append(fails)

    assert await parked.sweep(sm) == 2

    assert await parked.kept(sm, broken + healthy) == broken
    assert any("DBAPIError" in line or "ProgrammingError" in line for line in warnings)
    assert not any("quasarmarker" in line for line in warnings)
