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
  deletes a relation whose other sources are deleted turns;
* the pair scan floor counts characters, not bytes, at the multibyte boundaries;
* the daily access write does not wait for a held row, keeps its day guard in the locked
  subselect, and counts a row once when two calls run at the same time;
* the entity cleanup removes unused entities, and the advisory lock of the graph orders it
  against writers and other cleanups without a deadlock;
* an erase that commits while a worker waits for a model call leaves no erased text, and the
  advisory lock of the erase orders it against the writers. The scenarios are in
  erase_race_support.py;
* a digest keeps the spend of its adjudicator call after a commit and after a rollback, one time.
  The scenario is in test_failed_digest_spend.py.
* an enrichment tick with the backlog cursor reads a few rows only, also in a generic plan.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import json
import os

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import event, func, select, text, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import backlog_cursor, consolidation, enrichment
from memtrunk_memory.repositories import graph, purge, session_erasure
from memtrunk_memory.retrieval import access_write
from memtrunk_memory.repositories.session_memory import (
    delete_by_project,
    delete_old,
    get_unenriched_project_pairs,
)
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    ConsolidationJobProgress,
    DigestSpendDaily,
    MemoryAgentReport,
    MemoryAttemptFence,
    MemoryCaptureTurn,
    MemoryConcept,
    MemoryEntity,
    MemoryEntityMention,
    MemoryInjectionEvent,
    MemoryInjectionSignal,
    MemoryPrincipalProject,
    MemoryRelation,
    SessionMemory,
    SessionMemoryChunk,
)
from memtrunk_memory.shared.settings import get_memory_settings
from tests import erase_race_support as race
from tests import test_failed_digest_spend as spend
from tests.capture_support import insert_capture_turns
from tests.keep_place_pg_cases import (  # noqa: F401
    test_a_sweep_and_an_enrichment_of_one_turn_see_each_other_on_postgresql,
    test_a_sweep_locks_the_captured_turns_of_all_users_in_id_order_on_postgresql,
    test_an_enrichment_locks_the_captured_turns_of_all_chunks_in_id_order_on_postgresql,
    test_revision_0027_adds_the_column_to_filled_tables_on_postgresql,
    test_the_sweep_stores_the_place_under_its_locks_on_postgresql,
)
from tests.scope_expiry_pg_cases import (  # noqa: F401
    test_one_read_of_the_switches_takes_two_statements_after_the_locks_on_postgresql,
    test_the_pairs_take_turns_over_two_sweeps_on_postgresql,
)
from tests.test_memory_retention_batches import (
    MODES,
    _configure,
    _seed,
    _stamp,
    _turn,
    after_the_id_read,
)
from tests.test_migration_revisions_pg import _dsn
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
            MemoryRelation,
            MemoryEntity,
            MemoryConcept,
            SessionMemoryChunk,
            SessionMemory,
            MemoryInjectionSignal,
            MemoryInjectionEvent,
            ConsolidationJob,
            ConsolidationJobProgress,
            DigestSpendDaily,
            MemoryAgentReport,
            MemoryAttemptFence,
            MemoryPrincipalProject,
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


_TS = "2026-01-01T00:00:00.000Z"
_WAITING_FOR_A_LOCK = text(
    "SELECT count(*) FROM pg_stat_activity "
    "WHERE datname = current_database() AND wait_event_type = 'Lock'"
)


async def _upsert(session, name: str = "one") -> int:
    ids = await graph.upsert_entities(session, user_id="a", names=[name], ts_iso=_TS)
    return ids[name]


async def _link(session, entity_id: int, memory_id: int) -> None:
    await graph.link_mentions(session, user_id="a", entity_ids=[entity_id], memory_id=memory_id)


async def _seed_mentioned_entity(sm) -> tuple[int, int, int]:
    """Return ``(entity, doomed memory, new memory)``. Only the doomed memory mentions it."""
    doomed, new = await _seed(_turn("doomed", days_ago=1), _turn("new", days_ago=0))
    async with sm() as session:
        entity = await _upsert(session)
        await _link(session, entity, doomed)
        await session.commit()
    return entity, doomed, new


async def _clean(session, memory_id: int) -> None:
    touched = await graph.delete_memory_mentions(session, [memory_id])
    await graph.reconcile_entities(session, touched)


async def _until_blocked(sm, task: asyncio.Task) -> None:
    """Return when a backend of this database waits for a lock, or when *task* ends."""
    async with asyncio.timeout(10):
        while not task.done():
            async with sm() as session:
                if await session.scalar(_WAITING_FOR_A_LOCK):
                    return
            await asyncio.sleep(0.02)


async def _graph_state(sm) -> tuple[dict[int, int], set[tuple[int, int]]]:
    async with sm() as session:
        entities = await session.scalars(select(MemoryEntity))
        mentions = await session.execute(
            select(MemoryEntityMention.entityId, MemoryEntityMention.memoryId)
        )
        return (
            {row.id: row.mentionCount for row in entities},
            {(entity, memory) for entity, memory in mentions},
        )


async def test_the_cleanup_waits_for_a_writer_of_the_entity_on_postgresql(pg_sessionmaker) -> None:
    entity, doomed, new = await _seed_mentioned_entity(pg_sessionmaker)

    async def clean() -> None:
        async with pg_sessionmaker() as session:
            await _clean(session, doomed)
            await session.commit()

    async with pg_sessionmaker() as writer:
        assert await _upsert(writer) == entity
        cleanup = asyncio.create_task(clean())
        await _until_blocked(pg_sessionmaker, cleanup)
        await _link(writer, entity, new)
        await writer.commit()
    await cleanup

    assert await _graph_state(pg_sessionmaker) == ({entity: 1}, {(entity, new)})


async def test_a_writer_that_waits_for_the_cleanup_creates_the_entity_again_on_postgresql(
    pg_sessionmaker,
) -> None:
    entity, doomed, new = await _seed_mentioned_entity(pg_sessionmaker)

    async def write() -> int:
        async with pg_sessionmaker() as session:
            created = await _upsert(session)
            await _link(session, created, new)
            await session.commit()
            return created

    async with pg_sessionmaker() as cleaner:
        await _clean(cleaner, doomed)
        writer = asyncio.create_task(write())
        await _until_blocked(pg_sessionmaker, writer)
        assert not writer.done()
        await cleaner.commit()
    created = await writer

    assert created != entity
    assert await _graph_state(pg_sessionmaker) == ({created: 1}, {(created, new)})


async def test_two_cleanups_of_one_entity_leave_no_entity_on_postgresql(pg_sessionmaker) -> None:
    first, second = await _seed(_turn("first", days_ago=1), _turn("second", days_ago=1))
    async with pg_sessionmaker() as session:
        entity = await _upsert(session)
        for memory_id in (first, second):
            await _link(session, entity, memory_id)
        await session.commit()

    async def clean_second() -> None:
        async with pg_sessionmaker() as session:
            await _clean(session, second)
            await session.commit()

    async with pg_sessionmaker() as cleaner:
        await _clean(cleaner, first)
        other = asyncio.create_task(clean_second())
        await _until_blocked(pg_sessionmaker, other)
        await cleaner.commit()
    await other

    assert await _graph_state(pg_sessionmaker) == ({}, set())


async def test_the_session_erase_reconciles_the_entities_on_postgresql(pg_sessionmaker) -> None:
    turns = _turn("doomed", days_ago=1), _turn("kept", days_ago=0)
    turns[0].sessionId, turns[1].sessionId = "s1", "s2"
    doomed, kept = await _seed(*turns)
    async with pg_sessionmaker() as session:
        gone, shared, end = [await _upsert(session, name) for name in ("gone", "shared", "end")]
        for entity, memory in ((gone, doomed), (shared, doomed), (shared, kept)):
            await _link(session, entity, memory)
        await graph.upsert_relation(
            session,
            user_id="a",
            source_entity_id=gone,
            target_entity_id=end,
            relation_type="uses",
            weight=1.0,
            source_memory_ids=[doomed],
            ts_iso=_TS,
        )
        await session.commit()

    async with pg_sessionmaker() as session:
        await session_erasure.remove(session, user_id="a", project="/p", session_ids=["s1"])
        await session.commit()

    assert await _graph_state(pg_sessionmaker) == ({shared: 1}, {(shared, kept)})


async def test_a_writer_in_reverse_id_order_and_a_cleanup_do_not_deadlock_on_postgresql(
    pg_sessionmaker,
) -> None:
    doomed, new = await _seed(_turn("doomed", days_ago=1), _turn("new", days_ago=0, project="/q"))
    async with pg_sessionmaker() as session:
        first, second = [await _upsert(session, name) for name in ("first", "second")]
        for entity in (first, second):
            await _link(session, entity, doomed)
        await session.commit()

    async def clean() -> None:
        async with pg_sessionmaker() as session:
            await delete_by_project(session, user_id="a", project="/p")
            await session.commit()

    async with pg_sessionmaker() as writer:
        await _upsert(writer, "second")
        cleanup = asyncio.create_task(clean())
        await _until_blocked(pg_sessionmaker, cleanup)
        await _upsert(writer, "first")
        for entity in (first, second):
            await _link(writer, entity, new)
        await writer.commit()
    await cleanup

    assert first < second
    assert await _graph_state(pg_sessionmaker) == (
        {first: 1, second: 1},
        {(first, new), (second, new)},
    )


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

    counts = await erase()
    assert (counts["session_memory"], counts["memory_relation"]) == (1, 1)
    for model in (SessionMemory, MemoryRelation):
        assert await _count(pg_sessionmaker, model) == 0


@pytest.fixture
def erase_bed(pg_sessionmaker, monkeypatch):
    """The fake models, and a statement timeout that a slow host cannot reach."""
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    race.configure(monkeypatch)
    return pg_sessionmaker


@pytest.mark.parametrize("kind", race.ERASES)
@pytest.mark.parametrize("worker", race.WORKERS)
async def test_no_erased_text_remains_after_an_erase_inside_the_model_call_on_postgresql(
    erase_bed, monkeypatch, worker: str, kind: str
) -> None:
    await race.seed(erase_bed, worker)

    stored = await race.run(erase_bed, monkeypatch, worker, lambda: race.erase(erase_bed, kind))

    assert stored == 0
    assert await race.leaks(erase_bed) == []
    for model in (SessionMemory, MemoryEntity, MemoryRelation):
        assert await _count(erase_bed, model) == 0


@pytest.mark.parametrize("kind", race.ERASES)
async def test_a_digest_discards_after_an_erase_inside_the_adjudicator_call_on_postgresql(
    erase_bed, monkeypatch, kind: str
) -> None:
    assert await race.erase_inside_the_adjudicator_call(erase_bed, monkeypatch, kind) == 0

    assert await race.leaks(erase_bed) == []
    assert await _count(erase_bed, MemoryRelation) == 0


async def test_a_digest_discards_after_an_erase_of_a_shown_fact_on_postgresql(
    erase_bed, monkeypatch
) -> None:
    await race.seed(erase_bed, "digest", session_id=race.KEPT, text=race.KEPT_TEXT)
    # The shown fact is of the session of the writer, and a synthesis would roll up its source.
    await api.set_memory_settings({"memorySynthesisEnabled": False})
    fact_id = await race.seed_fact(erase_bed, session_id=race.KEPT)
    model = race.PromptModel(lambda: race.drop_fact(erase_bed, fact_id))
    race.install(monkeypatch, model, "digest")

    assert await consolidation.consolidate_working_to_episodic(erase_bed) == 0

    assert race.FACT in model.prompts[0]
    assert await race.leaks(erase_bed) == []

    assert await consolidation.consolidate_working_to_episodic(erase_bed) == 1

    assert race.FACT not in model.prompts[1]
    assert await race.leaks(erase_bed) == []


@pytest.mark.parametrize("kind", race.ERASES)
@pytest.mark.parametrize("worker", race.WORKERS)
async def test_an_erase_waits_for_a_writer_that_checked_its_sources_on_postgresql(
    erase_bed, monkeypatch, worker: str, kind: str
) -> None:
    stored, waited = await race.erase_meets_a_checked_writer(erase_bed, monkeypatch, worker, kind)

    assert waited == [True]
    assert stored > 0
    assert await race.leaks(erase_bed) == []
    assert await _count(erase_bed, SessionMemory) == 0


@pytest.mark.parametrize("kind", race.ERASES)
@pytest.mark.parametrize("worker", [*race.WORKERS, "report"])
async def test_a_writer_that_meets_an_open_erase_discards_without_a_wait_on_postgresql(
    erase_bed, monkeypatch, worker: str, kind: str
) -> None:
    stored, waited = await race.writer_meets_an_open_erase(erase_bed, monkeypatch, worker, kind)

    assert (stored, waited) == (0, [False])
    assert await race.leaks(erase_bed) == []
    assert await _count(erase_bed, SessionMemory) == 0


@pytest.mark.parametrize("table", ["memory_capture_turn", "session_memory", "memory_concept"])
@pytest.mark.parametrize("worker", race.WORKERS)
async def test_a_writer_between_two_tables_of_a_purge_leaves_nothing_on_postgresql(
    erase_bed, monkeypatch, worker: str, table: str
) -> None:
    await race.writer_between_two_tables(erase_bed, monkeypatch, worker, table)

    assert await race.leaks(erase_bed) == []
    for model in (SessionMemory, MemoryConcept, MemoryEntity, MemoryRelation):
        assert await _count(erase_bed, model) == 0


async def test_a_writer_that_another_erase_turned_away_stores_on_its_next_run_on_postgresql(
    erase_bed, monkeypatch
) -> None:
    await race.seed_turns(erase_bed)
    await race.seed(erase_bed, "enrichment", session_id=race.KEPT, text=race.KEPT_TEXT)
    writer, release = await race.start_held(
        lambda hold: race.run(erase_bed, monkeypatch, "enrichment", hold)
    )
    waited: list[bool] = []

    async def meet() -> None:
        release.set()
        waited.append(await race.waits_for_a_lock(erase_bed, writer))

    race.during(monkeypatch, session_erasure, "closure", meet)
    await race.erase(erase_bed, "session")

    assert (await writer, waited) == (0, [False])
    assert await enrichment.enrich_batch(erase_bed) == 2
    assert await race.leaks(erase_bed) == []


_STAMP = "2026-03-10T08:00:00.000Z"
_LATER = "2026-03-10T09:00:00.000Z"
_DAY_BEFORE = "2026-03-09T23:59:59.999Z"


@pytest.fixture
def daily_access_write(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_ACCESS_WRITE_DAILY", "true")
    get_memory_settings.cache_clear()


async def _access(sm, ids) -> list[tuple[int, str | None]]:
    async with sm() as session:
        rows = await session.scalars(
            select(SessionMemory).where(SessionMemory.id.in_(ids)).order_by(SessionMemory.id)
        )
        return [(row.accessCount, row.lastAccessedAt) for row in rows]


async def test_a_held_row_gets_its_daily_stamp_from_the_next_call_on_postgresql(
    pg_sessionmaker, daily_access_write
) -> None:
    ids = await _seed(
        *(_turn(name, days_ago=1, lastAccessedAt=_DAY_BEFORE) for name in ("held", "free"))
    )
    async with pg_sessionmaker() as holder:
        await holder.execute(
            select(SessionMemory.id).where(SessionMemory.id == ids[0]).with_for_update()
        )
        await asyncio.wait_for(
            access_write.write_access(pg_sessionmaker, memory_ids=ids, stamp_iso=_STAMP),
            timeout=30,
        )
        assert await _access(pg_sessionmaker, ids) == [(0, _DAY_BEFORE), (1, _STAMP)]
        await holder.rollback()

    await access_write.write_access(pg_sessionmaker, memory_ids=ids, stamp_iso=_LATER)

    assert await _access(pg_sessionmaker, ids) == [(1, _LATER), (1, _STAMP)]


async def test_the_locked_subselect_keeps_the_day_guard_on_postgresql(
    pg_sessionmaker, daily_access_write, monkeypatch
) -> None:
    async def out_of_date(*_args, **_kwargs) -> set[int]:
        return set()

    monkeypatch.setattr(access_write, "ids_stamped_since", out_of_date)
    ids = await _seed(
        _turn("stamped", days_ago=1, lastAccessedAt=_STAMP), _turn("never", days_ago=1)
    )

    await access_write.write_access(pg_sessionmaker, memory_ids=ids, stamp_iso=_LATER)

    assert await _access(pg_sessionmaker, ids) == [(0, _STAMP), (1, _LATER)]


async def test_two_concurrent_daily_writes_count_a_row_once_on_postgresql(
    pg_sessionmaker, daily_access_write
) -> None:
    ids = await _seed(*(_turn(f"row-{n}", days_ago=1) for n in range(60)))

    await asyncio.gather(
        *(
            access_write.write_access(pg_sessionmaker, memory_ids=ids, stamp_iso=_STAMP)
            for _ in range(2)
        )
    )

    assert await _access(pg_sessionmaker, ids) == [(1, _STAMP)] * 60


@pytest.mark.parametrize("outcome", ["commit", "rollback"])
async def test_a_digest_charges_its_adjudicator_call_once_on_postgresql(
    erase_bed, monkeypatch, outcome: str
) -> None:
    await spend.digest_transaction(erase_bed, monkeypatch, outcome)

    assert await spend.stored_spend(erase_bed) == (spend.DIGEST_COST + spend.ADJUDICATOR_COST, 2)


_TURNS = 5000
_SEED_TURNS = """
INSERT INTO memory_capture_turn
    (id, "captureKey", ts, "userId", project, "sessionId", role, content, "retentionExempt")
SELECT n, 'cursor-' || n, '2026-01-01T00:00:00.000Z', 'u1', '/p', 's' || (n % 20), 'user',
       CASE WHEN n % 5 = 0 THEN 'short' ELSE repeat('x', 200) END, false
FROM generate_series({first}, {last}) AS n
"""
_SEED_MEMORIES = """
INSERT INTO session_memory
    ("userId", "sessionId", ts, role, content, importance, "enrichedAt", tier, "isLatest",
     "sessionContentId")
SELECT "userId", "sessionId", ts, role, content, 0.5, ts, 'working', true, id
FROM memory_capture_turn WHERE length(content) >= 20 AND id > {after}
"""


def _rows_read(node: dict) -> int:
    """The inbox and memory rows that the scans of a plan touched, also the filtered ones."""
    read = 0
    if node.get("Relation Name") in ("memory_capture_turn", "session_memory"):
        dropped = node.get("Rows Removed by Filter", 0)
        read = (node["Actual Rows"] + dropped) * node["Actual Loops"]
    return read + sum(_rows_read(child) for child in node.get("Plans", []))


async def _generic_plan_reads(url: str, statement: str, parameters: tuple) -> int:
    """Run *statement* in a generic plan, which a pooler can reuse, and count the rows it read."""
    connection = await asyncpg.connect(**_dsn(url))
    try:
        await connection.execute("SET plan_cache_mode = force_generic_plan")
        await connection.execute(f"PREPARE tick AS {statement}")
        values = [
            await connection.fetchval("SELECT quote_literal($1::text)", str(value))
            for value in parameters
        ]
        call = f"tick({', '.join(values)})" if values else "tick"
        plan = await connection.fetchval(f"EXPLAIN (ANALYZE, FORMAT JSON) EXECUTE {call}")
    finally:
        await connection.close()
    return round(_rows_read(json.loads(plan)[0]["Plan"]))


async def _tick_reads(sm, url: str) -> list[tuple[str, int]]:
    """``(statement, rows read)`` for each statement of one tick that reads the inbox."""
    engine = sm.kw["bind"].sync_engine
    seen: list[tuple[str, tuple]] = []

    def record(_conn, _cursor, statement, parameters, _context, _many) -> None:
        if "FROM memory_capture_turn LEFT OUTER JOIN" in statement:
            seen.append((statement, tuple(parameters)))

    event.listen(engine, "before_cursor_execute", record)
    try:
        assert await enrichment._select_batch_rows(sm, batch=16) == []
    finally:
        event.remove(engine, "before_cursor_execute", record)
    return [(statement, await _generic_plan_reads(url, statement, p)) for statement, p in seen]


async def test_an_idle_tick_with_the_backlog_cursor_reads_a_few_rows_on_postgresql(
    pg_sessionmaker, migrated_url, monkeypatch
) -> None:
    now = [1_000.0]
    monkeypatch.setattr(backlog_cursor, "_clock", lambda: now[0])
    async with pg_sessionmaker() as session:
        # The seed of a slow host can pass the statement timeout of the memory pool.
        await session.execute(text("SET LOCAL statement_timeout = 0"))
        await session.execute(text(_SEED_TURNS.format(first=1, last=_TURNS)))
        await session.execute(text(_SEED_MEMORIES.format(after=0)))
        session.add(MemoryPrincipalProject(userId="u1", project="/off", injectDisabled=True))
        await session.commit()
        await session.execute(text("SET LOCAL statement_timeout = 0"))
        await session.execute(text("ANALYZE memory_capture_turn"))
        await session.execute(text("ANALYZE session_memory"))
        await session.commit()

    # With no cursor the pair scan and the backlog leg read the inbox. This proves the measure.
    without = await _tick_reads(pg_sessionmaker, migrated_url)
    assert len(without) == 2
    assert sum(read for _statement, read in without) > _TURNS

    monkeypatch.setenv("MEMORY_ENRICHMENT_RESCAN_MINUTES", "1440")
    get_memory_settings.cache_clear()
    for _ in range(2):
        assert await enrichment._select_batch_rows(pg_sessionmaker, batch=16) == []
        now[0] += backlog_cursor.SETTLE_SECONDS
    async with pg_sessionmaker() as session:
        # Two new turns: one that has its memory row and one that is too short to get one.
        await session.execute(text(_SEED_TURNS.format(first=_TURNS + 1, last=_TURNS + 1)))
        await session.execute(text(_SEED_MEMORIES.format(after=_TURNS)))
        await session.execute(text(_SEED_TURNS.format(first=_TURNS + 5, last=_TURNS + 5)))
        await session.commit()
    assert await enrichment._select_batch_rows(pg_sessionmaker, batch=16) == []
    now[0] += backlog_cursor.SETTLE_SECONDS

    reads = await _tick_reads(pg_sessionmaker, migrated_url)

    # The pair scan, the search for the first enrichable turn and the backlog leg.
    assert len(reads) == 3
    assert all(read <= 4 for _statement, read in reads), reads
