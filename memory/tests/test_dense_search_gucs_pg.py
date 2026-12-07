"""Tier-2 integration proof for the dense leg's HNSW scan GUCs.

Runs ONLY against a live Postgres bed — skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set:

    MEMTRUNK_TEST_PG_DIRECT_URL   direct Postgres (no bouncer)   -> DATABASE_URL

It proves the one thing the SQLite/session-double Tier-1 suite (test_dense_search_sql.py)
cannot: that ``SET LOCAL`` really is TRANSACTION-scoped on Postgres, which is the entire
reason a session-level ``SET`` is forbidden here — under PgBouncer transaction pooling
the backend is un-pinned between transactions, so a GUC that outlived its transaction
would be applied to some other tenant's query and a GUC that didn't reach the transaction
at all would silently leave the dense leg untuned. The direct (un-bounced) DSN is what
makes the proof strong: ``pg_backend_pid()`` is asserted identical across the two
transactions, so the GUC's disappearance can only be transaction scoping — not the pool
handing back a different backend.
"""

from __future__ import annotations

from memtrunk_memory.shared.settings import get_memory_settings
import os

import pytest
import pytest_asyncio
from sqlalchemy import text

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)


@pytest_asyncio.fixture
async def pg_sessionmaker(monkeypatch):
    """Point settings at the live bed and yield the memory sessionmaker, cleaned up after."""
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


async def _scalar(session, sql: str):
    return (await session.execute(text(sql))).scalar()


async def test_set_local_ef_search_does_not_survive_its_transaction(pg_sessionmaker) -> None:
    from memtrunk_memory.repositories.session_memory import _apply_hnsw_scan_gucs

    configured = str(get_memory_settings().memory_hnsw_ef_search)

    async with pg_sessionmaker() as session:
        await _apply_hnsw_scan_gucs(session)
        inside = await _scalar(session, "SELECT current_setting('hnsw.ef_search', true)")
        first_pid = await _scalar(session, "SELECT pg_backend_pid()")
        await session.commit()

    async with pg_sessionmaker() as session:
        after = await _scalar(session, "SELECT current_setting('hnsw.ef_search', true)")
        second_pid = await _scalar(session, "SELECT pg_backend_pid()")

    assert inside == configured, "the GUC must reach the transaction that needs it"
    assert first_pid == second_pid, "same backend — otherwise this proves nothing about scoping"
    assert after != configured, "SET LOCAL must not leak into the next transaction"


async def test_iterative_scan_is_applied_when_the_bed_runs_pgvector_080_or_newer(
    pg_sessionmaker,
) -> None:
    from memtrunk_memory.repositories.session_memory import (
        _apply_hnsw_scan_gucs,
        _iterative_scan_supported,
        _pgvector_at_least,
    )

    async with pg_sessionmaker() as session:
        version = await _scalar(
            session, "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        )
        if not _pgvector_at_least(version, (0, 8)):
            pytest.skip(f"bed runs pgvector {version!r}; hnsw.iterative_scan needs >= 0.8.0")

        assert await _iterative_scan_supported(session) is True
        await _apply_hnsw_scan_gucs(session)
        assert await _scalar(session, "SELECT current_setting('hnsw.iterative_scan', true)") == (
            get_memory_settings().memory_hnsw_iterative_scan
        )
