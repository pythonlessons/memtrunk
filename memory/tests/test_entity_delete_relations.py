"""A delete path takes the deleted rows out of the relations and corrects the kept entities.

The mention pass of the enrichment is here too. The real locks run in ``test_advisory_lock_pg.py``
and ``test_memory_archive_pg.py``.
"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.api import memory_admin_call
from memtrunk_memory.ingestion import mention_pass
from memtrunk_memory.repositories import graph, purge
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelation,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.session_erase_support import actor
from tests.test_entity_orphan_cleanup import (
    _PATHS,
    _PROJECT,
    _entities,
    _entity,
    _erase,
    _memory,
    _mention,
    _relation,
    _run,
    _store,
)
from tests.test_extension_registration_and_erasure import _Spy

_OLD = "2020-01-01T00:00:00.000Z"
_CUTOFF = "2021-01-01T00:00:00.000Z"


@pytest.fixture(autouse=True)
def _no_extensions(monkeypatch):
    monkeypatch.setattr(extensions, "_registered", [])


@pytest.fixture
def lock_log(monkeypatch) -> list[str]:
    """The user of each graph lock that the code asks for, in order."""
    users: list[str] = []

    async def lock(session: AsyncSession, user_id: str, *, exclusive: bool = False) -> None:
        users.append(user_id)

    monkeypatch.setattr(graph, "lock_entity_graph", lock)
    return users


async def _sources() -> list[list[int]]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(select(MemoryRelation).order_by(MemoryRelation.id))
        return [row.sourceMemoryIds for row in rows]


async def _times(entity_id: int) -> tuple[str, str, int]:
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryEntity, entity_id)
        assert row is not None
        return row.firstSeenTs, row.lastSeenTs, row.mentionCount


@pytest.mark.parametrize("path", _PATHS)
async def test_each_delete_path_takes_the_deleted_rows_out_of_the_relations(db_engine, path):
    columns, delete_path = _PATHS[path]
    doomed, kept = await _store(
        _memory(**columns), _memory(project="/other", sessionId="s2", content="kept")
    )
    source, target, one, two = await _store(*(_entity(name) for name in ("s", "t", "one", "two")))
    both = _relation(one, two, doomed)
    both.sourceMemoryIds = [doomed, kept]
    await _store(_relation(source, target, doomed), both)
    if path == "hidden_rows":

        def delete_path(session: AsyncSession) -> Awaitable[Any]:
            return repo.delete_subagent_hidden_rows(session, user_id="a", ids=[doomed])

    await _run(delete_path)

    assert await _sources() == [[kept]]
    # The endpoints of the deleted relation have no mention, so they go with it.
    assert set(await _entities()) == {("a", "one"), ("a", "two")}


async def test_the_delete_of_one_user_leaves_the_relations_of_another(db_engine):
    (doomed,) = await _store(_memory())
    one, two = await _store(_entity("one", user_id="b"), _entity("two", user_id="b"))
    await _store(_relation(one, two, doomed, user_id="b"))

    await _run(lambda s: repo.delete_by_project(s, user_id="a", project=_PROJECT))

    assert await _sources() == [[doomed]]


async def test_a_delete_that_touches_no_graph_row_takes_no_lock(db_engine, lock_log):
    (doomed, other) = await _store(_memory(ts=_OLD), _memory(content="kept"))
    one, two = await _store(_entity("one"), _entity("two"))
    await _store(_relation(one, two, other))

    assert await _run(lambda s: repo.delete_old(s, _CUTOFF, limit=10)) == 1

    assert lock_log == []
    assert await _sources() == [[other]]
    assert doomed != other


async def test_one_batch_of_several_users_locks_their_graphs_in_order(db_engine, lock_log):
    users = [f"user-{letter}" for letter in "hcafbged"]
    ids = await _store(*(_memory(userId=user, ts=_OLD) for user in users))
    for user, memory_id in zip(users, ids, strict=True):
        one, two = await _store(_entity("one", user_id=user), _entity("two", user_id=user))
        await _store(_relation(one, two, memory_id, user_id=user))

    await _run(lambda s: repo.delete_old(s, _CUTOFF, limit=10))

    # The later steps lock the same graphs again. Each first lock comes in the order of the ids.
    assert list(dict.fromkeys(lock_log)) == sorted(users)
    assert lock_log[: len(users)] == sorted(users)
    assert await _sources() == []
    assert await _entities() == {}


async def test_a_kept_entity_takes_the_times_of_its_remaining_memories(db_engine):
    days = [f"2026-01-0{day}T00:00:00.000Z" for day in (1, 2, 3, 4)]
    first, second, third, last = await _store(
        *(
            _memory(ts=ts, project=_PROJECT if i in (0, 3) else "/other")
            for i, ts in enumerate(days)
        )
    )
    (entity,) = await _store(_entity("shared"))
    await _store(*(_mention(entity, memory) for memory in (first, second, third, last)))

    await _run(lambda s: repo.delete_by_project(s, user_id="a", project=_PROJECT))

    assert await _times(entity) == (days[1], days[2], 2)


async def test_the_times_never_come_from_the_memory_of_another_user(db_engine):
    doomed, kept, theirs = await _store(
        _memory(),
        _memory(project="/other", ts="2026-03-03T00:00:00.000Z"),
        _memory(userId="b", ts="2020-01-01T00:00:00.000Z"),
    )
    (entity,) = await _store(_entity("shared"))
    await _store(*(_mention(entity, memory) for memory in (doomed, kept, theirs)))

    await _run(lambda s: repo.delete_by_project(s, user_id="a", project=_PROJECT))

    assert (await _times(entity))[:2] == ("2026-03-03T00:00:00.000Z",) * 2


async def test_an_entity_that_only_a_relation_holds_keeps_its_times(db_engine):
    (doomed,) = await _store(_memory(ts="2026-02-02T00:00:00.000Z"))
    named, partner = await _store(_entity("named"), _entity("partner"))
    await _store(_mention(named, doomed), _relation(named, partner, doomed + 100))
    before = await _times(named)

    await _run(lambda s: repo.delete_by_project(s, user_id="a", project=_PROJECT))

    assert await _times(named) == (before[0], before[1], 0)


async def test_retention_and_then_a_session_erase_remove_every_graph_row(db_engine):
    turn, digest = await _store(
        _memory(ts=_OLD), _memory(role="summary", tier="episodic", content="digest")
    )
    only_turn, shared, source, target = await _store(
        *(_entity(name) for name in ("only-turn", "shared", "source", "target"))
    )
    await _store(
        _mention(only_turn, turn),
        _mention(shared, turn),
        _mention(shared, digest),
        _relation(source, target, digest),
    )

    assert await _run(lambda s: repo.delete_old(s, _CUTOFF, limit=10)) == 1

    assert set(await _entities()) == {("a", "shared"), ("a", "source"), ("a", "target")}
    assert await _sources() == [[digest]]

    counts = await _run(_erase)

    assert (counts["memory_relation"], counts["memory_entity_mention"]) == (1, 1)
    assert await _entities() == {}
    assert await _sources() == []


async def test_the_hidden_row_delete_keeps_the_entities_of_each_chunk(db_engine, monkeypatch):
    monkeypatch.setattr(repo, "_ID_CHUNK", 1)
    columns, _ = _PATHS["hidden_rows"]
    doomed = await _store(_memory(**columns), _memory(**columns, content="more"))
    one, two = await _store(_entity("one"), _entity("two"))
    await _store(_mention(one, doomed[0]), _mention(two, doomed[1]))

    deleted = await _run(lambda s: repo.delete_subagent_hidden_rows(s, user_id="a", ids=doomed))

    assert deleted == 2
    assert await _entities() == {}


async def test_the_upsert_inserts_new_names_in_the_order_of_their_keys(db_engine):
    inserted: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany) -> None:
        if statement.startswith("INSERT INTO memory_entity "):
            inserted.append(parameters[2])

    event.listen(db_engine.sync_engine, "before_cursor_execute", record)

    await _run(
        lambda s: graph.upsert_entities(
            s, user_id="a", names=["delta", "Alpha", "charlie"], ts_iso=_OLD
        )
    )

    assert inserted == ["alpha", "charlie", "delta"]


def _database_error(sqlstate: str) -> DBAPIError:
    origin = Exception("lock")
    origin.sqlstate = sqlstate  # type: ignore[attr-defined]
    return DBAPIError("SELECT 1", {}, origin)


async def _rows(*users: str) -> list[dict[str, Any]]:
    """Stored memories of *users*, each with one name of its own."""
    memories = [
        _memory(userId=user, content=f"We use Name{number} here.")
        for number, user in enumerate(users)
    ]
    await _store(*memories)
    names = ("id", "userId", "content", "ts", "enrichedAt", "role", "project", "sessionId")
    return [{name: getattr(row, name) for name in names} for row in memories]


async def _mentioned() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(MemoryEntityMention.memoryId)))


@pytest.fixture
def failing_upsert(monkeypatch) -> dict[str, Any]:
    """Make the upsert of one user fail with a SQLSTATE, as many times as ``failures`` says."""
    state: dict[str, Any] = {"user": "a", "sqlstate": "57014", "failures": 1, "calls": 0}
    real = graph.upsert_entities

    async def upsert(session: AsyncSession, *, user_id: str, **kwargs: Any) -> Any:
        if user_id == state["user"]:
            state["calls"] += 1
            if state["calls"] <= state["failures"]:
                raise _database_error(state["sqlstate"])
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(mention_pass, "upsert_entities", upsert)
    monkeypatch.setattr(mention_pass, "_PAUSE_S", 0)
    return state


@pytest.mark.parametrize("sqlstate", ["57014", "55P03", "40P01"])
async def test_the_mention_pass_runs_a_lock_or_time_failure_again(
    db_engine, failing_upsert, sqlstate
):
    failing_upsert.update(sqlstate=sqlstate)
    rows = await _rows("a")

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    assert failing_upsert["calls"] == 2
    assert await _mentioned() == {rows[0]["id"]}


@pytest.mark.parametrize(("sqlstate", "calls"), [("57014", 3), ("23505", 1)])
async def test_the_mention_pass_stops_and_goes_on_with_the_next_user(
    db_engine, failing_upsert, sqlstate, calls
):
    failing_upsert.update(sqlstate=sqlstate, failures=10)
    rows = await _rows("a", "b")

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    assert failing_upsert["calls"] == calls
    assert await _mentioned() == {rows[1]["id"]}


async def test_the_mention_pass_does_not_run_another_error_again(db_engine, monkeypatch):
    calls: list[str] = []
    real = mention_pass.surviving

    async def surviving(session: AsyncSession, user_id: str, rows: Any) -> set[int]:
        calls.append(user_id)
        if user_id == "a":
            raise _database_error("23505")
        return await real(session, user_id, rows)

    monkeypatch.setattr(mention_pass, "surviving", surviving)
    rows = await _rows("a", "b")

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    assert calls == ["a", "b"]
    assert await _mentioned() == {rows[1]["id"]}


async def test_the_mention_pass_checks_the_sources_again_in_each_attempt(
    db_engine, monkeypatch, failing_upsert
):
    rows = await _rows("a", "a")

    async def reuse_first_id(_seconds: float) -> None:
        # SQLite can give a deleted id to a new row, so the id alone proves nothing.
        async with get_memory_sessionmaker()() as session, session.begin():
            doomed = SessionMemory.id == rows[0]["id"]
            await session.execute(SessionMemory.__table__.delete().where(doomed))
        await _store(_memory(id=rows[0]["id"], content="another text"))

    monkeypatch.setattr(mention_pass.asyncio, "sleep", reuse_first_id)

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    assert await _mentioned() == {rows[1]["id"]}
    assert {name for _, name in await _entities()} == {"name1"}


async def test_the_mention_pass_locks_the_graph_only_when_a_row_is_left(db_engine, monkeypatch):
    locked: list[str] = []

    async def lock(session: AsyncSession, user_id: str) -> None:
        locked.append(user_id)

    monkeypatch.setattr(mention_pass, "lock_entity_graph", lock)
    rows = await _rows("a", "b")
    async with get_memory_sessionmaker()() as session, session.begin():
        gone = SessionMemory.id == rows[0]["id"]
        await session.execute(SessionMemory.__table__.delete().where(gone))

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    assert locked == ["b"]


async def test_one_mention_transaction_covers_one_user_and_a_few_memories(db_engine, monkeypatch):
    monkeypatch.setattr(mention_pass, "_GROUP", 2)
    written: list[tuple[str, int]] = []
    real = mention_pass._write

    async def write(sm, user_id, group) -> None:
        written.append((user_id, len(group)))
        await real(sm, user_id, group)

    monkeypatch.setattr(mention_pass, "_write", write)
    rows = await _rows("a", "b", "a", "a")

    await mention_pass.link_batch_mentions(get_memory_sessionmaker(), rows)

    assert written == [("a", 2), ("a", 1), ("b", 1)]
    assert len(await _mentioned()) == 4


@pytest.mark.parametrize(
    ("operation", "body", "provider_calls"),
    [
        (
            "sessions.erase",
            {"project": _PROJECT, "sessionIds": ["s1"]},
            ["before_erasure", "erase_for_memories", "erase_for_memories", "erase_for_sessions"],
        ),
        ("projects.delete", {"project": _PROJECT}, ["before_erasure", "erase_project"]),
    ],
    ids=["session-erase", "project-delete"],
)
async def test_each_call_to_the_erasure_provider_comes_before_the_graph_lock(
    db_engine, monkeypatch, operation, body, provider_calls
):
    calls: list[tuple[Any, ...]] = []

    async def lock(session: AsyncSession, user_id: str, *, exclusive: bool = False) -> None:
        calls.append(("graph_lock", user_id))

    monkeypatch.setattr(graph, "lock_entity_graph", lock)
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [MemoryExtension(erasure=_Spy(calls))])
    (doomed,) = await _store(_memory())
    one, two = await _store(_entity("one"), _entity("two"))
    await _store(_mention(one, doomed), _relation(one, two, doomed))

    await memory_admin_call(operation, actor("a"), body=body)

    names = [call[0] for call in calls]
    first_lock = names.index("graph_lock")
    assert names[:first_lock] == provider_calls
    assert set(names[first_lock:]) == {"graph_lock"}


async def test_the_user_purge_calls_the_provider_and_takes_no_graph_lock(db_engine, monkeypatch):
    calls: list[tuple[Any, ...]] = []

    async def lock(session: AsyncSession, user_id: str, *, exclusive: bool = False) -> None:
        calls.append(("graph_lock", user_id))

    monkeypatch.setattr(graph, "lock_entity_graph", lock)
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [MemoryExtension(erasure=_Spy(calls))])
    (doomed,) = await _store(_memory())
    one, two = await _store(_entity("one"), _entity("two"))
    await _store(_mention(one, doomed), _relation(one, two, doomed))

    report = await purge.purge_user(get_memory_sessionmaker(), "a")

    assert report.failed_table is None
    # One call for each source table: the turns, the memories and the injection events.
    assert [call[0] for call in calls] == [
        "before_erasure",
        "erase_user",
        "erase_user",
        "erase_user",
    ]
    assert await _entities() == {} and await _sources() == []
