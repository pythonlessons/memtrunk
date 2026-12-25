"""Tier-2 live-PostgreSQL proof of the retention batch and of deletes next to graph writers.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The SQLite tests in test_memory_archive_batch.py cannot
show that on asyncpg:

* the parent delete returns the archive columns and the insert accepts the compressed bytes;
* a failing archive write rolls the parent delete back with the rest of the batch;
* the all-or-none content check lets an owner without consent keep ids and metadata only;
* the graph lock of one user does not stop the delete of another user;
* a retention delete and the enrichment mention pass leave no mention of a deleted memory;
* the mention pass runs a timed out transaction again, and a project delete gets in between.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator
from typing import Any

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.ingestion import enrichment, mention_pass
from memtrunk_memory.repositories import graph, lock_wait, session_memory
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryPrincipal,
    SessionMemory,
    SessionMemoryArchive,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings
from memtrunk_memory.shared.zstd_codec import decompress_text
from tests.capture_support import insert_capture_turns
from tests.erase_race_support import waits_for_a_lock
from tests.graph_pg_support import (  # noqa: F401 (fixtures)
    TS,
    delete_project,
    graph_state,
    new_user,
    seed,
    short_timeout,
)
from tests.session_erase_support import actor
from tests.test_entity_orphan_cleanup import _PROJECT, _memory, _store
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
_OLD = "2020-01-01T00:00:00.000Z"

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


@contextlib.asynccontextmanager
async def _writer(user: str) -> AsyncIterator[AsyncSession]:
    """A writer transaction that holds the graph lock of *user* and commits at the end."""
    async with get_memory_sessionmaker()() as session:
        await graph.upsert_entities(session, user_id=user, names=["writer"], ts_iso=TS)
        yield session
        await session.commit()


async def test_a_long_writer_of_one_user_does_not_stop_the_delete_of_another(pg_sessionmaker):
    busy, user = new_user(), new_user()
    await seed(user)

    async with _writer(busy):
        assert await asyncio.wait_for(delete_project(user), timeout=20) == 1

    assert await graph_state(user) == ({}, set(), [])


async def _stored(user: str, count: int) -> list[dict[str, Any]]:
    memories = [
        _memory(userId=user, project="/kept", content=f"We use Kept{n} here.") for n in range(count)
    ]
    await _store(*memories)
    names = ("id", "userId", "content", "ts", "enrichedAt", "role", "project", "sessionId")
    return [{name: getattr(row, name) for name in names} for row in memories]


@pytest.mark.parametrize("deleted", [False, True], ids=["kept", "deleted"])
async def test_a_mention_pass_that_times_out_once_writes_in_the_second_attempt(
    pg_sessionmaker, short_timeout, monkeypatch, deleted
):
    monkeypatch.setattr(lock_wait, "LOCK_WAIT_MS", 0)  # the lock wait ends with the default timeout
    user = new_user()
    rows = await _stored(user, 2)
    attempts: list[str] = []
    held = get_memory_sessionmaker()()
    await graph.lock_entity_graph(held, user, exclusive=True)
    real = mention_pass._write

    async def write(sm, user_id, group) -> None:
        try:
            await real(sm, user_id, group)
        except Exception as exc:
            attempts.append(exc.orig.sqlstate)  # type: ignore[attr-defined]
            if deleted:
                async with sm() as session, session.begin():
                    await session.execute(
                        SessionMemory.__table__.delete().where(SessionMemory.id == rows[0]["id"])
                    )
            await held.close()
            raise

    monkeypatch.setattr(mention_pass, "_write", write)

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    assert attempts == ["57014"]
    expected = {row["id"] for row in rows[1 if deleted else 0 :]}
    assert (await graph_state(user))[1] == expected


async def test_a_large_enrichment_batch_and_a_project_delete_both_succeed(
    pg_sessionmaker, monkeypatch
):
    # No part of this test depends on the speed of the host.
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    get_memory_settings.cache_clear()
    user = new_user()
    await seed(user)
    turns = [
        {
            "userId": user,
            "sessionId": "s2",
            "project": "/kept",
            "ts": TS,
            "role": "user",
            "content": f"We decided to keep the Name{n} service in the Shared repository.",
        }
        for n in range(150)
    ]
    async with get_memory_sessionmaker()() as session, session.begin():
        await insert_capture_turns(session, turns)

    async def batch_size(_sm: Any) -> int:
        return len(turns)

    monkeypatch.setattr(enrichment, "_current_batch_size", batch_size)
    monkeypatch.setattr(enrichment, "get_embedder", lambda: None)
    warnings: list[str] = []
    monkeypatch.setattr(mention_pass.logger, "warn", lambda message, **_: warnings.append(message))
    deletes: list[asyncio.Task[Any]] = []
    done_before: list[bool] = []
    real_upsert, real_write = mention_pass.upsert_entities, mention_pass._write

    async def upsert(session: AsyncSession, **kwargs: Any) -> Any:
        result = await real_upsert(session, **kwargs)
        if not deletes:
            call = AdminCall(body={"project": _PROJECT})
            deletes.append(asyncio.create_task(admin_projects.delete_project(actor(user), call)))
            assert await waits_for_a_lock(pg_sessionmaker, deletes[0])
        return result

    async def write(*args: Any) -> None:
        # The delete gets in between two transactions of the pass, not after the last one.
        if deletes:
            await asyncio.wait_for(asyncio.shield(deletes[0]), timeout=60)
            done_before.append(True)
        await real_write(*args)

    monkeypatch.setattr(mention_pass, "upsert_entities", upsert)
    monkeypatch.setattr(mention_pass, "_write", write)

    assert await enrichment.enrich_batch(pg_sessionmaker) == len(turns)

    assert (await deletes[0]).body["deletedMemories"] == 1
    assert done_before and warnings == []
    entities, mentions, sources = await graph_state(user)
    assert "one" not in entities and "two" not in entities and sources == []
    assert entities["shared"] == len(mentions) == len(turns)


@pytest.mark.parametrize("first", ["pass", "delete"])
async def test_a_retention_delete_during_the_mention_pass_leaves_no_mention(
    pg_sessionmaker, monkeypatch, first
):
    user = new_user()
    (memory,) = await _store(_memory(userId=user, ts=_OLD, content="We use Orphan here."))
    async with get_memory_sessionmaker()() as session:
        row = await session.get(SessionMemory, memory)
    names = ("id", "userId", "content", "ts", "enrichedAt", "role", "project", "sessionId")
    rows = [{name: getattr(row, name) for name in names}]

    async def expire(session: AsyncSession) -> None:
        clause = SessionMemory.userId == user
        assert await session_memory._delete_doomed_batch(session, clause, 10, archive=False) == 1

    if first == "delete":
        async with get_memory_sessionmaker()() as session, session.begin():
            await expire(session)
            task = asyncio.create_task(
                mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)
            )
            assert await waits_for_a_lock(pg_sessionmaker, task)
        await task
    else:
        deletes: list[asyncio.Task[None]] = []
        real = mention_pass.upsert_entities

        async def upsert(session: AsyncSession, **kwargs: Any) -> Any:
            # The row lock of the pass stops a delete only. An update of the row does not wait.
            async with get_memory_sessionmaker()() as other, other.begin():
                touch = SessionMemory.__table__.update().where(SessionMemory.id == memory)
                await asyncio.wait_for(other.execute(touch.values(accessCount=1)), timeout=5)

            async def run() -> None:
                async with get_memory_sessionmaker()() as other, other.begin():
                    await expire(other)

            deletes.append(asyncio.create_task(run()))
            assert await waits_for_a_lock(pg_sessionmaker, deletes[0])
            return await real(session, **kwargs)

        monkeypatch.setattr(mention_pass, "upsert_entities", upsert)
        await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)
        await deletes[0]

    assert await graph_state(user) == ({}, set(), [])
