"""Live-PostgreSQL proof of the hidden-row marker, its safe negation and the run ledger insert.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). SQLite tests cannot show how PostgreSQL evaluates
``NOT (marker)`` over a NULL ``originClass``, nor the ``ON CONFLICT`` rowcount of the ledger.
The hidden-row delete and each other delete path also clear the memory graph here, with id sets
that go to asyncpg as one parameter.
Every test seeds its own rows under a fresh random owner and deletes them afterwards.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.repositories import subagent_turn_fact_run as ledger
from memtrunk_memory.repositories import entity_values, graph
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryEntity,
    MemoryRelation,
    SessionMemory,
    SubagentTurnFactRun,
)
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings
from tests.graph_pg_support import delete_project, graph_state, new_user
from tests.test_entity_orphan_cleanup import (
    _PATHS,
    _PROJECT,
    _entity,
    _memory,
    _mention,
    _relation,
    _run,
    _store,
)
from tests.test_migration_revisions_pg import _execute, _migrate, _url

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

TS = "2026-01-01T00:00:00Z"


@pytest.fixture(scope="module")
def migrated_url() -> Iterator[str]:
    name = f"mthidden_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def pg_sessionmaker(monkeypatch, migrated_url):
    monkeypatch.setenv("MEMORY_DATABASE_URL", migrated_url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", migrated_url)
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    yield db_engine.get_memory_sessionmaker()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    get_memory_settings.cache_clear()


@pytest_asyncio.fixture
async def owner(pg_sessionmaker):
    name = f"test-hidden-{uuid.uuid4().hex}"
    yield name
    async with pg_sessionmaker() as session:
        await session.execute(delete(MemoryConcept).where(MemoryConcept.userId == name))
        await session.execute(delete(SessionMemory).where(SessionMemory.userId == name))
        await session.execute(delete(SubagentTurnFactRun).where(SubagentTurnFactRun.userId == name))
        await session.commit()


def _row(owner: str, content: str, **change: Any) -> SessionMemory:
    return SessionMemory(
        **{
            "userId": owner,
            "ts": TS,
            "role": "fact",
            "tier": "semantic",
            "content": content,
            "enrichedAt": TS,
        }
        | change
    )


async def test_the_safe_negation_keeps_a_closed_row_with_null_markers(pg_sessionmaker, owner):
    marker = {"originClass": "agent", "sessionKind": "subagent", "isLatest": False}
    hidden = _row(owner, "hidden", **marker)
    plain_closed = _row(owner, "plain closed", isLatest=False)
    half_marked = _row(owner, "half marked", isLatest=False, originClass="agent")
    live = _row(owner, "live")
    async with pg_sessionmaker() as session:
        session.add_all([hidden, plain_closed, half_marked, live])
        await session.commit()
        shown = set(
            await session.scalars(
                select(SessionMemory.content).where(
                    SessionMemory.userId == owner, repo.not_subagent_hidden(owner)
                )
            )
        )
        naive = set(
            await session.scalars(
                select(SessionMemory.content).where(
                    SessionMemory.userId == owner, ~repo.subagent_hidden_clause(owner)
                )
            )
        )
        marked = set(
            await session.scalars(
                select(SessionMemory.content).where(repo.subagent_hidden_clause(owner))
            )
        )
    assert marked == {"hidden"}
    assert shown == {"plain closed", "half marked", "live"}
    assert naive < shown, "the plain negation drops closed rows with a NULL marker column"


async def test_the_delete_removes_marked_rows_and_their_concepts_only(pg_sessionmaker, owner):
    async with pg_sessionmaker() as session:
        hidden = _row(owner, "hidden", originClass="agent", sessionKind="subagent", isLatest=False)
        live = _row(owner, "live")
        session.add_all([hidden, live])
        await session.flush()
        session.add_all(
            [
                MemoryConcept(memoryId=hidden.id, userId=owner, concept="c"),
                MemoryConcept(memoryId=live.id, userId=owner, concept="c"),
            ]
        )
        await session.commit()
        ids = [hidden.id, live.id]
        assert await repo.delete_subagent_hidden_rows(session, user_id=owner, ids=ids) == 1
        await session.commit()
        assert set(await session.scalars(select(MemoryConcept.memoryId))) >= {live.id}
        assert hidden.id not in set(await session.scalars(select(MemoryConcept.memoryId)))


async def test_the_ledger_insert_reports_a_duplicate_on_postgresql(pg_sessionmaker, owner):
    run = {"userId": owner, "reportId": 910_001, "mode": "shadow", "arm": "shadow", "status": "ok"}
    async with pg_sessionmaker() as session:
        assert await ledger.insert_run(session, run) is True
        assert await ledger.insert_run(session, run) is False
        await session.commit()
        assert await ledger.run_exists(session, owner, 910_001, "shadow")
        assert await ledger.cost_stats(session, owner, "shadow") == (1, 0.0)
        assert await ledger.delete_hidden_runs(session, owner, [910_001]) == 1
        await session.commit()


@pytest.mark.parametrize("path", _PATHS)
async def test_each_delete_path_clears_the_graph_on_postgresql(pg_sessionmaker, path):
    columns, delete_path = _PATHS[path]
    # The paths of the shared table use the user "a".
    doomed, kept = await _store(
        _memory(**columns), _memory(project="/other", sessionId="s2", content="kept")
    )
    source, target, one, two = await _store(
        *(_entity(f"{path}-{name}") for name in ("s", "t", "one", "two"))
    )
    both = _relation(one, two, doomed)
    both.sourceMemoryIds = [doomed, kept]
    await _store(_relation(source, target, doomed), both, _mention(source, doomed))
    if path == "hidden_rows":

        def delete_path(session: AsyncSession) -> Any:
            return repo.delete_subagent_hidden_rows(session, user_id="a", ids=[doomed])

    await _run(delete_path)

    entities, mentions, sources = await graph_state("a")
    assert set(entities) == {f"{path}-one", f"{path}-two"}
    assert doomed not in mentions
    assert sources == [[kept]]
    async with get_memory_sessionmaker()() as session, session.begin():
        for model in (MemoryRelation, MemoryEntity, SessionMemory):
            await session.execute(model.__table__.delete().where(model.userId == "a"))


async def test_a_project_delete_of_more_rows_than_a_statement_can_bind(pg_sessionmaker):
    user = new_user()
    row = {
        "userId": user,
        "project": _PROJECT,
        "ts": TS,
        "role": "summary",
        "tier": "episodic",
        "content": "text",
        "enrichedAt": TS,
    }
    async with get_memory_sessionmaker()() as session, session.begin():
        ids = list(
            await session.scalars(insert(SessionMemory).returning(SessionMemory.id), [row] * 33_000)
        )
    one, two = await _store(_entity("one", user_id=user), _entity("two", user_id=user))
    relation = _relation(one, two, ids[0], user_id=user)
    relation.sourceMemoryIds = ids
    await _store(relation)

    assert await delete_project(user) == 33_000

    assert await graph_state(user) == ({}, set(), [])


@pytest.mark.parametrize("group_mentions", [50_000, 1], ids=["grouped", "walked"])
async def test_the_values_of_an_entity_above_the_group_limit_on_postgresql(
    pg_sessionmaker, monkeypatch, group_mentions
):
    monkeypatch.setattr(entity_values, "_GROUP_MENTIONS", group_mentions)
    user = new_user()
    days = [f"2026-01-0{day}T00:00:00Z" for day in (1, 2, 3)]
    memories = await _store(*(_memory(userId=user, ts=day) for day in days))
    (entity,) = await _store(_entity("many", user_id=user))
    mentioned = (*memories, max(memories) + 1_000_000)
    await _store(*(_mention(entity, memory_id, user_id=user) for memory_id in mentioned))

    await _run(lambda s: graph.reconcile_entities(s, {(user, entity)}))

    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryEntity, entity)
        assert row is not None
        assert (row.mentionCount, row.firstSeenTs, row.lastSeenTs) == (4, days[0], days[2])
