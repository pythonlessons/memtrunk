"""Tier-2 live-PostgreSQL proof of the archive step of the retention batch.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The SQLite tests in test_memory_archive_batch.py cannot
show that on asyncpg:

* the parent delete returns the archive columns and the insert accepts the compressed bytes;
* a failing archive write rolls the parent delete back with the rest of the batch;
* the all-or-none content check lets an owner without consent keep ids and metadata only.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError

from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryPrincipal,
    SessionMemory,
    SessionMemoryArchive,
)
from memtrunk_memory.shared.zstd_codec import decompress_text
from tests.test_memory_archive_batch import (
    _delete_old,
    _principal,
    _seed,
    _stamp,
    _text,
    _turn,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)


@pytest_asyncio.fixture(autouse=True)
async def _empty_tables(pg_sessionmaker, monkeypatch):
    monkeypatch.setattr(extensions, "_registered", [])
    yield
    async with pg_sessionmaker() as session:
        for model in (SessionMemoryArchive, MemoryConcept, SessionMemory, MemoryPrincipal):
            await session.execute(model.__table__.delete())
        await session.commit()


async def _archive(sm) -> list[SessionMemoryArchive]:
    async with sm() as session:
        return list(await session.scalars(select(SessionMemoryArchive).order_by("id")))


async def _count(sm, model) -> int:
    async with sm() as session:
        return await session.scalar(select(func.count()).select_from(model)) or 0


async def test_an_archiving_batch_keeps_the_text_of_a_consenting_owner_and_only_the_metadata_of_another(
    pg_sessionmaker,
) -> None:
    await _principal("a", opted_in=True)
    await _principal("b", opted_in=False)
    await _seed(
        _turn("consented", days_ago=10),
        _turn("withheld secret", days_ago=10, user="b"),
        _turn("new", days_ago=0),
    )

    assert await _delete_old(archive=True) == 2

    rows = {row.userId: row for row in await _archive(pg_sessionmaker)}
    assert _text(rows["a"]) == "consented"
    assert (rows["b"].contentZ, rows["b"].codec, rows["b"].rawBytes) == (None, None, None)
    assert await _count(pg_sessionmaker, SessionMemory) == 1


async def test_a_failing_archive_write_rolls_the_parent_delete_back_on_postgresql(
    pg_sessionmaker, monkeypatch
) -> None:
    await _principal("a", opted_in=True)
    old = await _seed(*(_turn(f"old-{n}", days_ago=10) for n in range(3)))
    async with pg_sessionmaker() as session:
        session.add_all(
            MemoryConcept(memoryId=memory_id, userId="a", concept="c") for memory_id in old
        )
        await session.commit()
    monkeypatch.setattr(session_memory, "_archive_row", lambda *a, **k: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        await _delete_old(archive=True)

    assert await _count(pg_sessionmaker, SessionMemory) == 3
    assert await _count(pg_sessionmaker, MemoryConcept) == 3
    assert await _count(pg_sessionmaker, SessionMemoryArchive) == 0


async def test_a_rejected_archive_insert_rolls_the_parent_delete_back_on_postgresql(
    pg_sessionmaker, monkeypatch
) -> None:
    await _principal("a", opted_in=True)
    await _seed(_turn("old", days_ago=10))
    real = session_memory._archive_row

    def half_content(*args, **kwargs):
        row = real(*args, **kwargs)
        row["codec"] = None
        return row

    monkeypatch.setattr(session_memory, "_archive_row", half_content)

    with pytest.raises(DBAPIError) as info:
        await _delete_old(archive=True)

    assert isinstance(info.value.orig.__cause__, asyncpg.CheckViolationError)
    assert await _count(pg_sessionmaker, SessionMemory) == 1
    assert await _count(pg_sessionmaker, SessionMemoryArchive) == 0


async def test_a_held_memory_is_neither_archived_nor_deleted_on_postgresql(
    pg_sessionmaker, monkeypatch
) -> None:
    await _principal("a", opted_in=True)
    held_id, _other = await _seed(_turn("held", days_ago=10), _turn("expired", days_ago=10))
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(
        extensions,
        "_registered",
        [MemoryExtension(retention_hold=lambda: SessionMemory.id == held_id)],
    )

    assert await _delete_old(archive=True) == 1

    assert [_text(row) for row in await _archive(pg_sessionmaker)] == ["expired"]
    async with pg_sessionmaker() as session:
        assert list(await session.scalars(select(SessionMemory.content))) == ["held"]


async def test_the_stored_frame_round_trips_through_bytea_on_postgresql(pg_sessionmaker) -> None:
    await _principal("a", opted_in=True)
    text = "naïve café 你好 " * 500
    await _seed(_turn(text, days_ago=10))

    assert await _delete_old(archive=True) == 1

    (row,) = await _archive(pg_sessionmaker)
    assert row.contentZ is not None and len(row.contentZ) < len(text.encode())
    assert decompress_text(row.contentZ, row.codec, row.rawBytes) == text


async def _until_a_statement_waits_on_a_lock(sm, blocker_pid: int) -> None:
    blocked = text("SELECT count(*) FROM pg_stat_activity WHERE :pid = ANY(pg_blocking_pids(pid))")
    for _ in range(200):
        # A transaction does not list a connection that opens after its first pg_stat_activity read.
        async with sm() as session:
            if await session.scalar(blocked, {"pid": blocker_pid}):
                return
        await asyncio.sleep(0.05)
    raise AssertionError("no statement waited on a row lock")


@pytest.mark.parametrize("project", ["/p", None])
async def test_an_erase_that_waits_on_an_uncommitted_archiving_batch_leaves_no_archive_row(
    pg_sessionmaker, project: str | None
) -> None:
    await _principal("a", opted_in=True)
    row = _turn("expired", days_ago=10)
    row.project = project
    await _seed(row)

    async def erase() -> int:
        async with pg_sessionmaker() as session:
            erased = await (
                session_memory.delete_null_project(session, user_id="a")
                if project is None
                else session_memory.delete_by_project(session, user_id="a", project=project)
            )
            await session.commit()
            return erased

    async with pg_sessionmaker() as sweep:
        assert (
            await session_memory.delete_old(
                sweep, _stamp(5), limit=100, grace_cutoff_iso=_stamp(5), archive=True
            )
            == 1
        )
        sweep_pid = await sweep.scalar(text("SELECT pg_backend_pid()"))
        erasing = asyncio.create_task(erase())
        await _until_a_statement_waits_on_a_lock(pg_sessionmaker, sweep_pid)
        assert not erasing.done()
        await sweep.commit()
    assert await asyncio.wait_for(erasing, timeout=10) == 0

    assert await _count(pg_sessionmaker, SessionMemory) == 0
    assert await _count(pg_sessionmaker, SessionMemoryArchive) == 0
