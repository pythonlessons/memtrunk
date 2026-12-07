"""Tier-2 live-PostgreSQL proof of the dedup sweep read forms.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The module migrates its own scratch database to head,
so the four partial indexes of revision 0012_dedup_sweep_read_indexes exist. The SQLite tests in
test_memory_dedup_sweep_read_forms.py cannot show these facts:

* the literal tier list, the keyset count and the keyset census page compile and run on asyncpg;
* the paged count, the seed read and the census page return what a Python reference returns;
* a whole sweep call, with the cursor, runs end to end on PostgreSQL.

Every test seeds its own rows under a fresh random ``userId`` and deletes them afterwards.
"""

# ruff: noqa: F811 -- the imported autouse fixture is requested by name

from __future__ import annotations

import os
import uuid

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, update

from memtrunk_memory.clients.embedder_client import current_embedder_model
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared.models import SessionMemory
from tests.dedup_sweep_support import (  # noqa: F401 (the fixture is autouse)
    DEPLOY_DEVELOP,
    DEPLOY_MAIN,
    LATER_TS,
    MARIA,
    PRIYA,
    fake_providers,
    script,
    seed,
    settings,
    sweep,
    verdict_per_pair,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

_PROJECT = "pA"


@pytest_asyncio.fixture
async def owner(pg_sessionmaker):
    name = f"test-dedup-reads-{uuid.uuid4().hex}"
    yield name
    async with pg_sessionmaker() as session:
        await session.execute(delete(SessionMemory).where(SessionMemory.userId == name))
        await session.commit()


async def _owner_rows(sm, owner: str) -> list[SessionMemory]:
    async with sm() as session:
        stmt = select(SessionMemory).where(SessionMemory.userId == owner).order_by(SessionMemory.id)
        return list((await session.scalars(stmt)).all())


async def _seed_mixed(sm, owner: str) -> None:
    """Rows of two projects. Two rows are stamped and one is retired, so every filter matters."""
    await seed([MARIA, DEPLOY_MAIN], user_id=owner)
    await seed([PRIYA, DEPLOY_DEVELOP], user_id=owner, project=_PROJECT, event_ts=LATER_TS)
    async with sm() as session:
        stmt = (
            select(SessionMemory.id).where(SessionMemory.userId == owner).order_by(SessionMemory.id)
        )
        ids = list((await session.scalars(stmt)).all())
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id == ids[1])
            .values(dedupCheckedAt="2026-01-01T00:00:00Z")
        )
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == ids[2]).values(isLatest=False)
        )
        await session.commit()


@pytest.mark.parametrize("project", [None, _PROJECT], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("page_rows", [1, 2, 1000])
async def test_the_paged_count_and_the_seed_read_match_the_stored_rows(
    pg_sessionmaker, owner, monkeypatch, page_rows, project
):
    monkeypatch.setattr(session_memory, "_UNSWEPT_COUNT_PAGE_ROWS", page_rows)
    await _seed_mixed(pg_sessionmaker, owner)
    model = current_embedder_model()
    assert model is not None
    stored = await _owner_rows(pg_sessionmaker, owner)
    expected = [
        row.id
        for row in stored
        if row.isLatest
        and row.dedupCheckedAt is None
        and row.embedding is not None
        and row.embeddingModel == model
        and row.tier in ("semantic", "procedural")
        and (project is None or row.project == project)
    ]
    assert expected

    seeds = await session_memory.unswept_derived_rows(
        pg_sessionmaker, user_id=owner, embedding_model=model, project=project
    )
    total = await session_memory.count_unswept_derived(
        pg_sessionmaker, user_id=owner, embedding_model=model, project=project
    )
    capped = await session_memory.count_unswept_derived(
        pg_sessionmaker, user_id=owner, embedding_model=model, project=project, up_to_id=expected[0]
    )
    after = await session_memory.unswept_derived_rows(
        pg_sessionmaker, user_id=owner, embedding_model=model, project=project, after_id=expected[0]
    )

    assert [row["id"] for row in seeds] == expected
    assert total == len(expected)
    assert capped == 1
    assert [row["id"] for row in after] == expected[1:]


@pytest.mark.parametrize("project", [None, _PROJECT], ids=["unscoped", "scoped"])
async def test_the_census_page_walks_the_latest_derived_rows_in_id_order(
    pg_sessionmaker, owner, project
):
    await _seed_mixed(pg_sessionmaker, owner)
    stored = await _owner_rows(pg_sessionmaker, owner)
    expected = [
        (row.id, row.content)
        for row in stored
        if row.isLatest
        and row.tier in ("semantic", "procedural")
        and (project is None or row.project == project)
    ]

    first = await session_memory.latest_derived_text_page(
        pg_sessionmaker, user_id=owner, project=project, after_id=0, limit=1
    )
    rest = await session_memory.latest_derived_text_page(
        pg_sessionmaker, user_id=owner, project=project, after_id=first[-1][0], limit=100
    )

    assert first + rest == expected


async def test_a_whole_sweep_call_with_a_cursor_runs_on_postgres(
    pg_sessionmaker, owner, monkeypatch
):
    settings(monkeypatch, memoryDedupSweepMaxClustersPerCall=1)
    await seed([MARIA, DEPLOY_MAIN], user_id=owner)
    await seed([PRIYA, DEPLOY_DEVELOP], user_id=owner, event_ts=LATER_TS)
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    first = await sweep(user_id=owner, dry_run=True)
    second = await sweep(user_id=owner, dry_run=True, after_id=first["nextAfterId"])

    maria = first["nextAfterId"]
    assert first["debris"] == {"total": 0, "byReason": {}}
    assert first["unsweptBeforeCursor"] == 0 and first["remaining"] == 4
    assert [view["seedId"] for view in first["clusters"]] == [maria]
    assert second["debris"] is None
    assert [view["seedId"] for view in second["clusters"]] == [maria + 1]
    assert second["nextAfterId"] == maria + 1
    assert second["unsweptBeforeCursor"] == 1 and second["remaining"] == 4
