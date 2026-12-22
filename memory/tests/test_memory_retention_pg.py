"""Tier-2 live-PostgreSQL proof of the retention batches, the retention hold and the content floor.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The SQLite tests in test_memory_retention_batches.py,
test_memory_retention_hold.py and test_memory_enrichment_cascade_scan.py cannot show that these
statements compile and run on asyncpg:

* the batch delete reads its ids once and removes the concept, chunk and mention children;
* the retention hold predicate joins the expiry clause in both retention modes;
* the parent delete applies the expiry clause again, so a memory that a recall or a hold
  protected after the id read survives;
* the session erase succeeds after retention, with a source list over 8192 characters, and
  refuses a relation that names a deleted turn;
* the pair scan floor counts characters, not bytes, at the multibyte boundaries.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import json
import os

import pytest
import pytest_asyncio
from sqlalchemy import func, select, update

from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import purge, session_erasure
from memtrunk_memory.repositories.session_memory import delete_old, get_unenriched_project_pairs
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    MemoryConcept,
    MemoryEntityMention,
    MemoryInjectionEvent,
    MemoryInjectionSignal,
    MemoryRelation,
    SessionMemory,
    SessionMemoryChunk,
)
from tests.capture_support import insert_capture_turns
from tests.test_memory_retention_batches import (
    MODES,
    _configure,
    _seed,
    _stamp,
    _turn,
    after_the_id_read,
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
async def _empty_tables(pg_sessionmaker):
    yield
    async with pg_sessionmaker() as session:
        for model in (
            MemoryCaptureTurn,
            MemoryEntityMention,
            MemoryConcept,
            MemoryRelation,
            SessionMemoryChunk,
            SessionMemory,
            MemoryInjectionSignal,
            MemoryInjectionEvent,
        ):
            await session.execute(model.__table__.delete())
        await session.commit()


async def _count(sm, model) -> int:
    async with sm() as session:
        return await session.scalar(select(func.count()).select_from(model)) or 0


@pytest.mark.parametrize("mode", MODES)
async def test_the_batched_sweep_deletes_the_expired_rows_and_all_their_children(
    pg_sessionmaker, monkeypatch, mode
) -> None:
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 3)
    await _configure(mode)
    old = await _seed(*(_turn(f"old-{n}", days_ago=10) for n in range(7)))
    (kept,) = await _seed(_turn("new", days_ago=0))
    async with pg_sessionmaker() as session:
        for memory_id in (*old, kept):
            session.add(MemoryConcept(memoryId=memory_id, userId="a", concept="c"))
            session.add(SessionMemoryChunk(memoryId=memory_id, chunkIndex=0, text="t", userId="a"))
            session.add(MemoryEntityMention(entityId=memory_id, memoryId=memory_id, userId="a"))
        await session.commit()
    assert await enrichment.run_memory_sweep(pg_sessionmaker) == 7
    for model in (SessionMemory, MemoryConcept, SessionMemoryChunk, MemoryEntityMention):
        assert await _count(pg_sessionmaker, model) == 1


@pytest.mark.parametrize("mode", MODES)
async def test_a_held_memory_survives_on_postgresql(pg_sessionmaker, monkeypatch, mode) -> None:
    await _configure(mode)
    old = await _seed(
        _turn("held", days_ago=10), _turn("expired", days_ago=10), _turn("new", days_ago=0)
    )
    held = {old[0]}
    extension = MemoryExtension(retention_hold=lambda: SessionMemory.id.in_(held))
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [extension])
    assert await enrichment.run_memory_sweep(pg_sessionmaker) == 1
    async with pg_sessionmaker() as session:
        assert sorted(await session.scalars(select(SessionMemory.content))) == ["held", "new"]


@pytest.mark.parametrize(
    ("content", "kept"),
    [
        ("x" * 19, False),
        ("x" * 20, True),
        ("é" * 19, False),
        ("é" * 20, True),
        ("\U0001f600" * 19, False),
        ("\U0001f600" * 20, True),
    ],
)
async def test_the_pair_scan_floor_counts_characters_on_postgresql(
    pg_sessionmaker, content, kept
) -> None:
    async with pg_sessionmaker() as session:
        await insert_capture_turns(
            session,
            [
                {
                    "ts": "2026-08-18T00:00:00.000Z",
                    "userId": "u1",
                    "sessionId": "s1",
                    "project": "/p",
                    "role": "assistant",
                    "content": content,
                }
            ],
        )
        await session.commit()
    pairs = await get_unenriched_project_pairs(pg_sessionmaker, min_content_chars=20)
    assert pairs == ([("u1", "/p")] if kept else [])


async def test_the_purge_removes_the_signals_of_one_user_on_postgresql(pg_sessionmaker) -> None:
    async with pg_sessionmaker() as session:
        for event_id, user in ((1, "a"), (2, "b")):
            session.add(
                MemoryInjectionEvent(
                    id=event_id, ts="2026-01-01T00:00:00.000Z", userId=user, outcome="injected"
                )
            )
            session.add(
                MemoryInjectionSignal(
                    eventId=event_id, memoryId=event_id, attributed=False, method="none"
                )
            )
        await session.commit()
    deleted = await purge.delete_by_user(pg_sessionmaker, "a", batch=1)
    assert deleted["memory_injection_signal"] == 1
    assert deleted["memory_injection_event"] == 1
    assert await _count(pg_sessionmaker, MemoryInjectionSignal) == 1


@pytest.mark.parametrize("protection", ["recall", "hold"])
async def test_a_memory_protected_after_the_read_survives_on_postgresql(
    pg_sessionmaker, monkeypatch, protection
) -> None:
    if protection == "hold":
        extension = MemoryExtension(
            retention_hold=lambda: SessionMemory.consolidatedAt.is_not(None)
        )
        monkeypatch.delenv(extensions.ENV_VAR, raising=False)
        monkeypatch.setattr(extensions, "_registered", [extension])
    protected_id, doomed_id = await _seed(
        _turn("protected", days_ago=10), _turn("doomed", days_ago=10)
    )
    async with pg_sessionmaker() as session:
        for memory_id in (protected_id, doomed_id):
            session.add(MemoryConcept(memoryId=memory_id, userId="a", concept="c"))
            session.add(SessionMemoryChunk(memoryId=memory_id, chunkIndex=0, text="t", userId="a"))
            session.add(MemoryEntityMention(entityId=memory_id, memoryId=memory_id, userId="a"))
        await session.commit()

    async def protect() -> None:
        column = "lastAccessedAt" if protection == "recall" else "consolidatedAt"
        async with pg_sessionmaker() as other:
            stmt = update(SessionMemory).where(SessionMemory.id == protected_id)
            await other.execute(stmt.values({column: _stamp(0)}))
            await other.commit()

    cutoff = _stamp(5)
    async with pg_sessionmaker() as session:
        after_the_id_read(session, protect)
        deleted = await delete_old(session, cutoff, limit=10, grace_cutoff_iso=cutoff)
        await session.commit()
    assert deleted == 1
    for model in (SessionMemory, MemoryConcept, SessionMemoryChunk, MemoryEntityMention):
        assert await _count(pg_sessionmaker, model) == 1


async def test_a_session_erasure_succeeds_after_retention_on_postgresql(pg_sessionmaker) -> None:
    ids = list(range(100_000, 101_500))
    assert len(json.dumps(ids)) > 8192
    turns = [_turn(f"old-{id}", days_ago=10, id=id, consolidatedAt=_stamp(9)) for id in ids]
    digest = _turn("digest", days_ago=0, sourceIds=ids)
    digest.role, digest.tier = "summary", "episodic"
    for row in (*turns, digest):
        row.sessionId = "s1"
    await _seed(*turns, digest)
    async with pg_sessionmaker() as session, session.begin():
        session.add(
            MemoryRelation(
                userId="a",
                sourceEntityId=1,
                targetEntityId=2,
                relationType="uses",
                createdAt=_stamp(0),
                sourceMemoryIds=[digest.id, *ids],
            )
        )
    async with pg_sessionmaker() as session, session.begin():
        assert await delete_old(session, _stamp(5), limit=2000, require_digest=True) == 1500

    async def erase() -> dict[str, int]:
        async with pg_sessionmaker() as session, session.begin():
            return await session_erasure.remove(
                session, user_id="a", project="/p", session_ids=["s1"]
            )

    with pytest.raises(session_erasure.SessionErasureConflict):
        await erase()
    for model in (SessionMemory, MemoryRelation):
        assert await _count(pg_sessionmaker, model) == 1
    async with pg_sessionmaker() as session, session.begin():
        await session.execute(update(MemoryRelation).values(sourceMemoryIds=[digest.id]))
    counts = await erase()
    assert (counts["session_memory"], counts["memory_relation"]) == (1, 1)
    for model in (SessionMemory, MemoryRelation):
        assert await _count(pg_sessionmaker, model) == 0
