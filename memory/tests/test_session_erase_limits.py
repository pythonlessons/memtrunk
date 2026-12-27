"""A large session erases, a shared relation stays, and a deadlock runs the erase again (SQLite).

The PostgreSQL proof is in test_advisory_lock_pg.py.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall, AdminResult
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import ledger_erase
from memtrunk_memory.injection.ledger_erase import RowSources
from memtrunk_memory.repositories import erase_guard, graph, id_sets, session_lineage
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.models import (
    MemoryInjectionQuery,
    MemoryLabelStat,
    MemoryRelation,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests import session_erase_support as support
from tests.session_erase_support import PROJECT, add, derived, memory, new_user


async def test_a_large_session_erases(db_engine: Any) -> None:
    await support.large_session_erases(5_001)


async def test_a_large_session_with_mixed_lineage_refuses(db_engine: Any) -> None:
    await support.large_session_with_mixed_lineage_refuses(5_001)


@pytest.mark.parametrize("order", [("s1", "s2"), ("s2", "s1")], ids="-".join)
async def test_a_shared_relation_goes_with_its_last_session(
    db_engine: Any, order: tuple[str, str]
) -> None:
    await support.shared_relation_goes_with_its_last_session(order)


async def test_an_erase_of_both_sessions_deletes_their_relation(db_engine: Any) -> None:
    await support.both_sessions_in_one_erase()


async def test_each_relation_keeps_its_remaining_sources(db_engine: Any) -> None:
    await support.each_relation_keeps_its_remaining_sources()


@pytest.mark.parametrize("level", [1, 2])
async def test_a_missing_parent_in_a_chain_of_derived_rows_refuses(
    db_engine: Any, level: int
) -> None:
    await support.chain_with_a_missing_parent(level)


async def test_a_descendant_in_another_project_refuses(db_engine: Any) -> None:
    user = new_user()
    (turn,) = await add(memory(user))
    await add(derived(user, [turn], project=support.OTHER_PROJECT))
    await support.refused(user)


async def test_the_checks_read_every_page(db_engine: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(id_sets, "PAGE_IDS", 2)
    monkeypatch.setattr(id_sets, "PAGE_CHARS", 1)
    user = new_user()
    *outside, turn = await add(*(memory(user, "s2") for _ in range(3)), memory(user))
    await add(*(derived(user, [turn, parent], "s1") for parent in outside))
    await support.refused(user, conflicts=3)
    assert (await support.erase(user, "s1", "s2"))["session_memory"] == 7


async def test_a_malformed_list_on_a_later_page_of_relations_refuses(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(id_sets, "PAGE_IDS", 1)
    user = new_user()
    (turn,) = await add(memory(user))
    await support.add_relations(support.relation(user, [turn]), support.relation(user, [turn, "1"]))
    await support.refused(user)


@pytest.mark.parametrize(
    ("page_chars", "page_ids", "pages"),
    [(18, 10, [2, 1]), (1, 10, [1, 1, 1]), (10_000, 10, [3]), (10_000, 2, [2, 1])],
    ids=["text-budget", "one-row-at-least", "one-page", "id-limit"],
)
async def test_a_page_of_source_lists_holds_its_budget(
    db_engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    page_chars: int,
    page_ids: int,
    pages: list[int],
) -> None:
    monkeypatch.setattr(id_sets, "PAGE_CHARS", page_chars)
    monkeypatch.setattr(id_sets, "PAGE_IDS", page_ids)
    user = new_user()
    ids = await add(*(derived(user, [1234567]) for _ in range(3)))
    assert len("[1234567]") == 9
    async with get_memory_sessionmaker()() as session:
        read = id_sets.list_pages(session, SessionMemory.id, SessionMemory.sourceIds, ids)
        assert [len(page) async for page in read] == pages


async def test_release_takes_a_named_id_out_also_while_its_row_exists(db_engine: Any) -> None:
    user = new_user()
    gone, kept = await add(memory(user), memory(user))
    await support.add_relations(support.relation(user, [gone, kept]))
    async with get_memory_sessionmaker()() as session, session.begin():
        assert await graph.release_relations(session, user, [gone]) == (0, set())
    (row,) = (await support.relations(user)).values()
    assert row.sourceMemoryIds == [kept]


async def test_release_takes_the_exclusive_graph_lock_before_its_first_read(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = new_user()
    await support.add_relations(support.relation(user, [1]))
    order: list[str] = []

    async def lock(_session: Any, _user_id: str, *, exclusive: bool = False) -> None:
        order.append("exclusive lock" if exclusive else "shared lock")

    def statement(_conn: Any, _cursor: Any, text: str, *_args: Any) -> None:
        order.append(text.split()[0])

    monkeypatch.setattr(graph, "lock_entity_graph", lock)
    event.listen(db_engine.sync_engine, "before_cursor_execute", statement)
    async with get_memory_sessionmaker()() as session, session.begin():
        assert (await graph.release_relations(session, user, [1]))[0] == 1
    assert order[:2] == ["exclusive lock", "SELECT"]


async def test_a_page_with_no_relation_to_keep_updates_nothing(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    user, other = new_user(), new_user()
    erased, kept, gone = await add(memory(user), memory(user, "s2"), memory(user))
    (theirs,) = await add(memory(other))
    await support.add_relations(
        support.relation(user, [erased]),
        support.relation(user, [erased, gone]),
        support.relation(user, [kept]),
        support.relation(other, [erased, theirs]),
    )
    before = await support.relations(user), await support.relations(other)
    real = AsyncSession.execute
    empty: list[str] = []

    async def execute(session: Any, statement: Any, params: Any = None, **options: Any) -> Any:
        if params is not None and not params:
            empty.append(str(statement))
        return await real(session, statement, params, **options)

    monkeypatch.setattr(AsyncSession, "execute", execute)

    assert (await support.erase(user))["memory_relation"] == 2

    assert empty == []
    after = await support.relations(user), await support.relations(other)
    columns = [column.name for column in MemoryRelation.__table__.columns]
    for was, now in zip(before, after, strict=True):
        for key, row in now.items():
            assert [getattr(row, c) for c in columns] == [getattr(was[key], c) for c in columns]
    assert [len(now) for now in after] == [1, 1]


async def test_release_of_no_row_takes_no_graph_lock(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def locked(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("locked")

    monkeypatch.setattr(graph, "lock_entity_graph", locked)
    async with get_memory_sessionmaker()() as session:
        assert await graph.release_relations(session, new_user(), []) == (0, set())


def test_an_erase_takes_at_most_100_000_rows() -> None:
    # A fifth of the largest measured size. A larger bound needs a new measurement.
    assert session_lineage.MAX_ERASE_ROWS == 100_000


@pytest.mark.parametrize(
    ("own", "reached", "erases"),
    [(3, 0, True), (4, 0, False), (2, 2, False), (2, 1, True)],
    ids=["own-at-the-bound", "own-above", "reached-above", "reached-at-the-bound"],
)
async def test_one_erase_holds_a_bounded_number_of_rows(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, own: int, reached: int, erases: bool
) -> None:
    monkeypatch.setattr(session_lineage, "MAX_ERASE_ROWS", 3)
    user = new_user()
    turns = await add(*(memory(user) for _ in range(own)))
    if reached:
        await add(*(derived(user, [turns[0]]) for _ in range(reached)))
    if erases:
        assert (await support.erase(user))["session_memory"] == own + reached
    else:
        await support.refused(user)


def _database_error(sqlstate: str) -> DBAPIError:
    """An error of the driver, written here. The PostgreSQL test raises the real one."""
    cause = Exception("database error")
    cause.sqlstate = sqlstate  # type: ignore[attr-defined]
    return DBAPIError("SELECT 1", {}, cause)


def _fail(
    monkeypatch: pytest.MonkeyPatch, module: Any, name: str, sqlstate: str, *, times: int
) -> list[int]:
    """Let *name*, the last statement of the erase, raise after it ran in the first *times* calls.
    The list gets one entry for each call."""
    real: Callable[..., Any] = getattr(module, name)
    calls: list[int] = []

    async def last(*args: Any, **kwargs: Any) -> Any:
        result = await real(*args, **kwargs)
        calls.append(1)
        if len(calls) <= times:
            raise _database_error(sqlstate)
        return result

    monkeypatch.setattr(module, name, last)
    return calls


_LAST_STATEMENT = {
    "session": (admin_sessions, "other_project_sessions"),
    "project": (admin_projects, "project_share_remove"),
}


async def _admin_erase(kind: str, user: str) -> AdminResult:
    actor = support.actor(user)
    if kind == "session":
        body = {"project": PROJECT, "sessionIds": ["s1"]}
        return await admin_sessions.erase_sessions(actor, AdminCall(body=body))
    return await admin_projects.delete_project(actor, AdminCall(body={"project": PROJECT}))


@pytest.fixture
def no_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(erase_guard, "_PAUSE_S", 0)


@pytest.mark.parametrize("kind", ["session", "project"])
async def test_a_deadlock_at_the_last_statement_gives_one_result(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, no_pause: None, kind: str
) -> None:
    user = new_user()
    rows = await add(memory(user), memory(user))
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(support.label(user, rows[0]))
        session.add(support.recall_query(user))
    outcomes: list[str] = []
    monkeypatch.setattr(ledger_erase.metrics, "record_memory_ledger_outcome", outcomes.append)
    assert ledger_module.append_hop_entry(
        user_id=user,
        pin_key="p",
        turn_index=0,
        messages=[{"role": "user", "content": "q"}],
        text="block",
        sources=RowSources({user}, ledger_erase.erase_number()),
    )
    before: list[str] = []

    class Hooks(extensions._NoErasure):
        async def before_erasure(self, owner_id: str) -> None:
            before.append(owner_id)

    monkeypatch.setattr(extensions, "erasure_provider", Hooks)
    calls = _fail(monkeypatch, *_LAST_STATEMENT[kind], "40P01", times=1)

    result = await _admin_erase(kind, user)

    assert len(calls) == 2
    assert before == [user, user]
    assert outcomes == ["reset"]
    assert result.audit == ()
    assert await support.memory_ids(user) == set()
    async with get_memory_sessionmaker()() as session:
        for model in (MemoryLabelStat, MemoryInjectionQuery):
            left = (await session.scalars(select(model).where(model.userId == user))).all()
            assert left == []
    if kind == "session":
        assert result.body["deleted"]["session_memory"] == 2
        assert result.body["deleted"]["memory_label_stat"] == 1
        assert result.body["deleted"]["memory_injection_query"] == 1
        assert result.body["spansOtherProjects"] == []
    else:
        assert result.body == {
            "deletedMemories": 2,
            "deletedLabels": 1,
            "deletedExcerpts": 0,
            "deletedRecallQueries": 1,
        }


@pytest.mark.parametrize("kind", ["session", "project"])
@pytest.mark.parametrize(
    ("sqlstate", "attempts"), [("23505", 1), ("40P01", 3)], ids=["other-error", "third-deadlock"]
)
async def test_an_erase_that_fails_again_reaches_the_caller(
    db_engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    no_pause: None,
    kind: str,
    sqlstate: str,
    attempts: int,
) -> None:
    user = new_user()
    rows = set(await add(memory(user)))
    calls = _fail(monkeypatch, *_LAST_STATEMENT[kind], sqlstate, times=99)

    with pytest.raises(DBAPIError) as error:
        await _admin_erase(kind, user)

    assert error.value.orig.sqlstate == sqlstate  # type: ignore[union-attr]
    assert len(calls) == attempts
    assert await support.memory_ids(user) == rows
