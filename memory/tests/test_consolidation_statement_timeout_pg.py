"""Tier-2 integration proof that a SAVEPOINT cannot clobber the worker timeout override.

Runs ONLY against a live Postgres bed — skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set:

    MEMTRUNK_TEST_PG_DIRECT_URL   direct Postgres (no bouncer)   -> DATABASE_URL

It proves the one thing the SQLite/stub Tier-1 suite cannot: that
the two Postgres semantics this bug was made of really hold together on a real server.
The memory-pool ``after_begin`` listener fires for a SAVEPOINT begin as well as a
real one, and Postgres does NOT undo a ``SET LOCAL`` issued inside a savepoint when that
savepoint is RELEASEd — so before the guard, the fail-open GUC savepoint inside
``_apply_hnsw_scan_gucs`` silently dropped the shared digest transaction back to
the 5s default for every statement after it, and the consolidation worker's raised
``consolidationStatementTimeoutMs`` never governed the statements it exists to protect.

The effective timeout is read from ``pg_settings.setting`` rather than ``SHOW``: SHOW
renders 120000 as ``2min``, so an assertion on it would compare formatting, not value.
"""

from __future__ import annotations

import os

import pytest
import pytest_asyncio
from sqlalchemy import text

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

# Distinct from every default in play (the listener's 5000, the knob's 30000) so a stale
# value can never be mistaken for the override.
_WORKER_TIMEOUT_MS = 120_000


@pytest_asyncio.fixture
async def pg_memory_sessionmaker(monkeypatch):
    """Point settings at the live bed and yield the MEMORY sessionmaker — the only one whose
    sessions carry _MemoryPoolSession, hence the after_begin listener under test."""
    monkeypatch.setenv("DATABASE_URL", _DIRECT_URL)
    # Memory shares the bed's one database: these prove pool, lock and index behaviour, not the
    # two-database split.
    monkeypatch.setenv("MEMORY_DATABASE_URL", _DIRECT_URL)

    from memtrunk_memory.shared.platform import engine as db_engine
    from memtrunk_memory.shared.settings import get_memory_settings
    from memtrunk_memory.repositories.session_memory import reset_hnsw_capability_for_testing

    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    reset_hnsw_capability_for_testing()

    yield db_engine.get_memory_sessionmaker()

    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    reset_hnsw_capability_for_testing()
    get_memory_settings.cache_clear()


async def _statement_timeout(session) -> str:
    """This transaction's effective statement_timeout, raw milliseconds as a string."""
    sql = "SELECT setting FROM pg_settings WHERE name = 'statement_timeout'"
    return (await session.execute(text(sql))).scalar()


async def test_the_listener_bounds_a_fresh_memory_pool_transaction(pg_memory_sessionmaker) -> None:
    """Precondition for the two regressions below: the memory-pool listener really does fire on
    this bed, so a later reading of the 5s default means a re-fire — not an unbounded pool."""
    from memtrunk_memory.shared.settings import get_memory_settings

    async with pg_memory_sessionmaker() as session:
        configured = str(get_memory_settings().memory_db_statement_timeout_ms)
        assert await _statement_timeout(session) == configured


async def test_a_bare_savepoint_does_not_clobber_the_worker_override(
    pg_memory_sessionmaker,
) -> None:
    """The escape in its smallest form: any begin_nested() on the shared digest session."""
    from memtrunk_memory.ingestion.consolidation import _apply_worker_statement_timeout

    async with pg_memory_sessionmaker() as session:
        await _apply_worker_statement_timeout(session, _WORKER_TIMEOUT_MS)
        assert await _statement_timeout(session) == str(_WORKER_TIMEOUT_MS)
        async with session.begin_nested():
            pass
        assert await _statement_timeout(session) == str(_WORKER_TIMEOUT_MS)


async def test_the_real_hnsw_guc_savepoint_does_not_clobber_the_worker_override(
    pg_memory_sessionmaker,
) -> None:
    """The escape as production hits it: nearest_semantic_facts -> _apply_hnsw_scan_gucs,
    whose fail-open savepoint runs on the shared digest session."""
    from memtrunk_memory.repositories.session_memory import _apply_hnsw_scan_gucs
    from memtrunk_memory.ingestion.consolidation import _apply_worker_statement_timeout

    async with pg_memory_sessionmaker() as session:
        await _apply_worker_statement_timeout(session, _WORKER_TIMEOUT_MS)
        await _apply_hnsw_scan_gucs(session)
        assert await _statement_timeout(session) == str(_WORKER_TIMEOUT_MS)
