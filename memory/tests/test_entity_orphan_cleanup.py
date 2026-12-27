"""A delete path removes the entities that it leaves with no mention and no relation.

The lock tests replace the advisory lock with a marker in the SQL record, because SQLite takes no
lock. ``test_memory_retention_pg.py`` runs the real lock.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.repositories import graph, session_erasure
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.models import (
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelation,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.claim_support import claimed_job

_TS = "2026-01-01T10:00:00.000Z"
_PROJECT = "/p"


def _memory(**change: Any) -> SessionMemory:
    row = {
        "userId": "a",
        "project": _PROJECT,
        "sessionId": "s1",
        "ts": _TS,
        "role": "user",
        "tier": "working",
        "content": "text",
        "enrichedAt": _TS,
    }
    return SessionMemory(**row | change)


def _entity(name: str, *, user_id: str = "a", count: int = 5) -> MemoryEntity:
    return MemoryEntity(
        userId=user_id,
        name=name,
        normalizedName=name,
        mentionCount=count,
        firstSeenTs=_TS,
        lastSeenTs=_TS,
    )


def _relation(source: int, target: int, memory_id: int, *, user_id: str = "a") -> MemoryRelation:
    return MemoryRelation(
        userId=user_id,
        sourceEntityId=source,
        targetEntityId=target,
        relationType="uses",
        sourceMemoryIds=[memory_id],
        createdAt=_TS,
    )


def _mention(entity: int, memory: int, *, user_id: str = "a") -> MemoryEntityMention:
    return MemoryEntityMention(entityId=entity, memoryId=memory, userId=user_id)


async def _store(*rows: Any) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()
        return [row.id for row in rows]


async def _entities() -> dict[tuple[str, str], int]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(select(MemoryEntity))
        return {(row.userId, row.normalizedName): row.mentionCount for row in rows}


async def _run(action: Callable[[AsyncSession], Awaitable[Any]]) -> Any:
    async with get_memory_sessionmaker()() as session:
        result = await action(session)
        await session.commit()
        return result


async def _erase(session: AsyncSession) -> dict[str, int]:
    return await session_erasure.remove(session, user_id="a", project=_PROJECT, session_ids=["s1"])


# Each path: the columns of the doomed memory and the delete that removes it.
_PATHS: dict[str, tuple[dict[str, Any], Callable[[AsyncSession], Awaitable[Any]]]] = {
    "session_erase": ({}, _erase),
    "sweep": (
        {"ts": "2020-01-01T00:00:00.000Z"},
        lambda s: repo.delete_old(s, "2021-01-01T00:00:00.000Z", limit=10),
    ),
    "knowledge_path": (
        {"tier": "knowledge", "docPath": "gone.md"},
        lambda s: repo.delete_knowledge_path(s, doc_path="gone.md", user_id="a", project=_PROJECT),
    ),
    "project": ({}, lambda s: repo.delete_by_project(s, user_id="a", project=_PROJECT)),
    "null_project": ({"project": None}, lambda s: repo.delete_null_project(s, user_id="a")),
    "hidden_rows": (
        {
            "role": "fact",
            "tier": "semantic",
            "isLatest": False,
            "originClass": "agent",
            "sessionKind": "subagent",
        },
        None,  # type: ignore[dict-item]  # needs the id of the doomed row
    ),
}


@pytest.fixture(autouse=True)
def _no_extensions(monkeypatch):
    monkeypatch.setattr(extensions, "_registered", [])


@pytest.mark.parametrize("path", _PATHS)
async def test_each_delete_path_removes_unused_entities_and_corrects_the_count(db_engine, path):
    columns, delete_path = _PATHS[path]
    doomed, kept = await _store(
        _memory(**columns), _memory(project="/other", sessionId="s2", content="kept")
    )
    gone, shared, untouched, other = await _store(
        _entity("gone"), _entity("shared"), _entity("untouched"), _entity("gone", user_id="b")
    )
    # Entity 999 has no row: the cleanup accepts a missing id.
    await _store(
        _mention(gone, doomed),
        _mention(shared, doomed),
        _mention(shared, kept),
        _mention(999, doomed),
        _mention(other, kept + 100, user_id="b"),
    )
    if path == "hidden_rows":

        def delete_path(session: AsyncSession) -> Awaitable[Any]:
            return repo.delete_subagent_hidden_rows(session, user_id="a", ids=[doomed])

    await _run(delete_path)

    assert await _entities() == {("a", "shared"): 1, ("a", "untouched"): 5, ("b", "gone"): 5}


@pytest.mark.parametrize("end", ["source", "target"])
async def test_an_entity_that_a_relation_names_stays(db_engine, end):
    (doomed,) = await _store(_memory())
    named, partner = await _store(_entity("named"), _entity("partner"))
    pair = (named, partner) if end == "source" else (partner, named)
    await _store(_mention(named, doomed), _relation(*pair, doomed + 100))

    await _run(lambda s: repo.delete_by_project(s, user_id="a", project=_PROJECT))

    assert await _entities() == {("a", "named"): 0, ("a", "partner"): 5}


async def test_the_session_erase_removes_the_endpoints_of_the_relations_it_deletes(db_engine):
    (doomed,) = await _store(_memory())
    source, target, shared = await _store(_entity("source"), _entity("target"), _entity("shared"))
    (kept,) = await _store(_memory(sessionId="s2"))
    # The endpoints have no mention: only the deleted relation makes them candidates.
    await _store(
        _mention(shared, doomed),
        _mention(shared, kept),
        _relation(source, target, doomed),
        _relation(shared, shared, kept),
    )

    deleted = await _run(_erase)

    assert (deleted["memory_relation"], deleted["memory_entity_mention"]) == (1, 1)
    assert await _entities() == {("a", "shared"): 1}


async def test_the_session_erase_unites_the_entities_of_each_batch(db_engine, monkeypatch):
    monkeypatch.setattr(session_erasure, "BATCH", 1)
    doomed = await _store(_memory(), _memory(content="more"))
    one, two = await _store(_entity("one"), _entity("two"))
    await _store(_mention(one, doomed[0]), _mention(two, doomed[1]))
    await _run(_erase)
    assert await _entities() == {}


async def test_reconcile_never_changes_the_entity_of_another_user(db_engine):
    (other,) = await _store(_entity("theirs", user_id="b", count=7))

    await _run(lambda s: graph.reconcile_entities(s, {("a", other)}))

    assert await _entities() == {("b", "theirs"): 7}


async def test_reconcile_covers_every_chunk_of_ids(db_engine, monkeypatch):
    monkeypatch.setattr(graph, "_ID_CHUNK", 2)
    ids = await _store(*(_entity(f"e{n}") for n in range(5)))

    await _run(lambda s: graph.reconcile_entities(s, {("a", entity_id) for entity_id in ids}))

    assert await _entities() == {}


async def test_a_superseded_relation_keeps_its_endpoints(db_engine):
    (doomed,) = await _store(_memory())
    named, partner = await _store(_entity("named"), _entity("partner"))
    old = _relation(named, partner, doomed + 100)
    old.isLatest = False
    await _store(_mention(named, doomed), _mention(partner, doomed), old)

    await _run(lambda s: repo.delete_by_project(s, user_id="a", project=_PROJECT))

    assert await _entities() == {("a", "named"): 0, ("a", "partner"): 0}


async def test_one_retention_batch_reconciles_the_entities_of_each_user(db_engine):
    old = "2020-01-01T00:00:00.000Z"
    mine, theirs = await _store(_memory(ts=old), _memory(ts=old, userId="b"))
    first, second = await _store(_entity("mine"), _entity("theirs", user_id="b"))
    await _store(_mention(first, mine), _mention(second, theirs, user_id="b"))

    deleted = await _run(lambda s: repo.delete_old(s, "2021-01-01T00:00:00.000Z", limit=10))

    assert deleted == 2
    assert await _entities() == {}


@pytest.mark.parametrize(
    ("previous", "raised"),
    [(5000, True), (60_000, False), (30_000, False), (0, False)],
    ids=["short", "long", "equal", "no-limit"],
)
@pytest.mark.parametrize("exclusive", [False, True], ids=["shared", "exclusive"])
async def test_the_graph_lock_of_a_user_has_a_time_limit_of_its_own_on_postgresql(
    exclusive, previous, raised
):
    executed: list[tuple[str, Any]] = []

    async def execute(statement: Any, params: Any = None) -> Any:
        executed.append((str(statement), params))
        return SimpleNamespace(one=lambda: (f"{previous}ms", previous))

    bind = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    transaction = SimpleNamespace(parent=None)
    sync = SimpleNamespace(get_nested_transaction=lambda: None, get_transaction=lambda: transaction)
    session: Any = SimpleNamespace(bind=bind, execute=execute, info={}, sync_session=sync)

    await graph.lock_entity_graph(session, "a", exclusive=exclusive)

    function = "pg_advisory_xact_lock(" if exclusive else "pg_advisory_xact_lock_shared("
    lock = 2 if raised else 1
    assert executed[lock][0].startswith(f"SELECT {function}hashtextextended(:key, 1)")
    assert executed[lock][1] == {"key": "memory-entity-graph:a"}
    values = [params["value"] for _, params in executed if params and "value" in params]
    assert values == (["30000", f"{previous}ms"] if raised else [])
    assert len(executed) == (4 if raised else 2)


async def test_the_graph_lock_is_nothing_on_sqlite():
    bind = SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))
    await graph.lock_entity_graph(SimpleNamespace(bind=bind), "a", exclusive=True)  # type: ignore[arg-type]


_GRAPH_TABLES = {"memory_entity", "memory_entity_mention", "memory_relation"}
_SHARED, _EXCLUSIVE = "lock shared", "lock exclusive"


@pytest.fixture
def sql_log(db_engine, monkeypatch) -> list[str]:
    """Each SQL statement of the engine, with a marker where the code takes the graph lock."""
    log: list[str] = []

    async def lock(session: AsyncSession, user_id: str, *, exclusive: bool = False) -> None:
        log.append(_EXCLUSIVE if exclusive else _SHARED)

    def record(conn, cursor, statement, parameters, context, executemany) -> None:
        log.append(statement)

    monkeypatch.setattr(graph, "lock_entity_graph", lock)
    event.listen(db_engine.sync_engine, "before_cursor_execute", record)
    return log


def _written(statements: list[str]) -> list[str]:
    """The table of each INSERT, UPDATE and DELETE, in order."""
    words = [statement.replace('"', "").split() for statement in statements]
    position = {"INSERT": 2, "UPDATE": 1, "DELETE": 2}
    return [parts[position[parts[0]]] for parts in words if parts[0] in position]


@pytest.mark.parametrize("path", _PATHS)
async def test_each_delete_path_takes_the_exclusive_lock_after_its_other_writes(
    sql_log, monkeypatch, path
):
    monkeypatch.setattr(repo, "_ID_CHUNK", 1)  # two chunks of hidden rows
    monkeypatch.setattr(session_erasure, "BATCH", 1)  # two batches of the session erase
    columns, delete_path = _PATHS[path]
    doomed = await _store(_memory(**columns), _memory(**columns, content="more"))
    one, two = await _store(_entity("one"), _entity("two"))
    await _store(_mention(one, doomed[0]), _mention(two, doomed[1]), _relation(one, two, doomed[0]))
    if path == "hidden_rows":

        def delete_path(session: AsyncSession) -> Awaitable[Any]:
            return repo.delete_subagent_hidden_rows(session, user_id="a", ids=doomed)

    sql_log.clear()

    await _run(delete_path)

    first = sql_log.index(_EXCLUSIVE)
    assert "session_memory" in _written(sql_log[:first])
    assert set(_written(sql_log[first:])) <= _GRAPH_TABLES
    # The lock comes before the count and before the relation delete.
    assert "memory_relation" not in _written(sql_log[:first])
    assert "memory_entity" not in _written(sql_log[:first])


async def test_the_cleanup_takes_the_exclusive_lock_before_it_writes(sql_log):
    (entity,) = await _store(_entity("one"))
    sql_log.clear()

    await _run(lambda s: graph.reconcile_entities(s, {("a", entity)}))

    assert sql_log[0] == _EXCLUSIVE
    assert _written(sql_log) == ["memory_entity", "memory_entity"]


async def test_the_upsert_takes_the_shared_lock_before_its_first_read(sql_log):
    await _store(_entity("one"))
    sql_log.clear()

    await _run(lambda s: graph.upsert_entities(s, user_id="a", names=["one"], ts_iso=_TS))

    assert sql_log[0] == _SHARED
    assert sql_log[1].startswith("SELECT")


async def test_the_digest_writes_only_graph_rows_after_the_shared_lock(sql_log, monkeypatch):
    async def embed(embedder, texts, *, log_prefix):
        return [None for _ in texts]

    async def insert(sm, row, **_kw):
        return 99

    async def no_facts(sm, **_kw):
        return [], []

    async def nothing_to_check(*_args, **_kwargs):
        return None

    class Summarizer:
        async def digest_session(self, turns, *, known_facts=None, progress=None):
            return {
                "summary": "The user decided that the service stores state in Postgres.",
                "entities": [{"name": "Postgres"}, {"name": "service"}],
                "relations": [{"source": "service", "target": "Postgres", "type": "uses"}],
            }

    monkeypatch.setattr(consolidation, "current_embedder_model", lambda: None)
    monkeypatch.setattr(consolidation, "get_embedder", lambda: object())
    monkeypatch.setattr(consolidation, "embed_documents_off_loop", embed)
    monkeypatch.setattr(consolidation, "_insert_derived_row", insert)
    monkeypatch.setattr(consolidation, "_known_facts_for_digest", no_facts)
    # The turn has no stored row, so the source check is stubbed. No admission runs, so the
    # consent check is stubbed too.
    monkeypatch.setattr(consolidation, "require_sources", nothing_to_check)
    monkeypatch.setattr(consolidation, "require_memory_on", nothing_to_check)
    monkeypatch.setattr(consolidation, "require_memory_still_on", nothing_to_check)

    async def report(phase: str) -> None:
        sql_log.append(f"step {phase}")

    job = await claimed_job("a", "s1")
    sql_log.clear()  # The claim wrote the job row. Only the writes of the store count.
    await consolidation._digest_and_store(
        get_memory_sessionmaker(),
        job=job,
        turns=[{"id": 1, "ts": _TS, "role": "user", "content": "hello"}],
        project=_PROJECT,
        candidates=[Summarizer()],
        progress=SimpleNamespace(report=report),
    )

    first = sql_log.index(_SHARED)
    assert {"session_memory", "consolidation_job"} <= set(_written(sql_log[:first]))
    assert set(_written(sql_log[first:])) == _GRAPH_TABLES
    # The heartbeat writes on another connection, so it comes before the graph lock.
    assert sql_log.index("step graph") < first


async def test_no_removed_mention_takes_no_lock_and_runs_no_extra_statement(sql_log):
    async def clean(session: AsyncSession) -> None:
        touched = await graph.delete_memory_mentions(session, [1])
        await graph.reconcile_entities(session, touched)

    await _run(clean)

    (statement,) = sql_log
    assert statement.startswith("DELETE FROM memory_entity_mention")
