"""A stored place follows or goes with the delete of its project, and it brings no project back."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import or_, select, update

from memtrunk_memory import api
from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.repositories import principals, stats, unread_turns
from memtrunk_memory.shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryArchive
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.capture_support import capture_turn
from tests.erase_race_support import ERASED, USER, Sessionmaker
from tests.test_ledger_erase_forms import _actor, _principal

sm = coverage.sm

A = "/work/project-a"
OLD = "2020-01-01T00:00:00.000Z"
# What stays of the rows of ``_stored_turns``: the turn that a digest read, with no place.
_READ_STAYS = {"read": None, "captured_of_read": None}
# Never old.
FRESH, LATER = "2999-01-01T00:00:00.000Z", "2999-01-02T00:00:00.000Z"
_TABLES = (SessionMemory, SessionMemoryArchive, MemoryCaptureTurn)


def _captured(session_id: str = ERASED) -> MemoryCaptureTurn:
    return capture_turn(
        userId=USER, sessionId=session_id, ts=FRESH, role="user", content="text", project=None
    )


async def _stored_turns(sm: Sessionmaker, session_id: str = ERASED) -> dict[str, tuple[Any, int]]:
    """A sweep deletes a turn of A, and each turn behind it gets A as its stored place: a waiting
    row with its captured turn, a row with its captured turn that a digest then reads, a captured
    turn with no row and an archive row."""
    rows: dict[str, tuple[Any, int]] = {}
    await parked.turn(sm, project=A, ts=OLD, consolidatedAt=parked.OLD, sessionId=session_id)
    async with sm() as session, session.begin():
        of_row, alone = _captured(session_id), _captured(session_id)
        archived = SessionMemoryArchive(
            memoryId=900 + len(session_id),
            userId=USER,
            sessionId=session_id,
            ts=FRESH,
            role="user",
            tier="working",
            archivedAt=FRESH,
        )
        session.add_all([of_row, alone, archived])
        await session.flush()
        rows |= {
            "captured_of_row": (MemoryCaptureTurn, of_row.id),
            "captured": (MemoryCaptureTurn, alone.id),
            "archived": (SessionMemoryArchive, archived.id),
        }
    fields = {"project": None, "sessionId": session_id}
    of_row_id = rows["captured_of_row"][1]
    waiting = await parked.turn(sm, ts=FRESH, sessionContentId=of_row_id, **fields)
    async with sm() as session, session.begin():
        of_read = _captured(session_id)
        session.add(of_read)
    read = await parked.turn(sm, ts=LATER, sessionContentId=of_read.id, **fields)
    rows |= {
        "waiting": (SessionMemory, waiting),
        "read": (SessionMemory, read),
        "captured_of_read": (MemoryCaptureTurn, of_read.id),
    }
    await parked.settings()
    await parked.sweep(sm)
    async with sm() as session, session.begin():
        statement = update(SessionMemory).where(SessionMemory.id == read)
        await session.execute(statement.values(tier="episodic"))
    return rows


async def _left(sm: Sessionmaker, rows: dict[str, tuple[Any, int]]) -> dict[str, str | None]:
    """The stored place of each row of *rows* that stays."""
    left = {}
    async with sm() as session:
        for name, (model, row_id) in rows.items():
            statement = select(model.project, model.placedProject).where(model.id == row_id)
            if (row := (await session.execute(statement)).first()) is not None:
                assert row[0] is None
                left[name] = row[1]
    return left


async def _rows_of_the_project(sm: Sessionmaker) -> int:
    async with sm() as session:
        found = 0
        for model in _TABLES:
            named = or_(model.project == A, model.placedProject == A)
            found += len((await session.scalars(select(model.id).where(named))).all())
        return found


async def test_a_sweep_stores_the_place_in_each_table(sm) -> None:
    rows = await _stored_turns(sm)

    assert await _left(sm, rows) == dict.fromkeys(rows, A)


async def test_a_project_delete_takes_the_turns_of_the_stored_place(sm) -> None:
    rows = await _stored_turns(sm)

    await admin_projects.delete_project(_actor(USER), AdminCall(body={"project": A}))

    # A digest read the turn, so it stays with no project and no place.
    assert await _left(sm, rows) == _READ_STAYS
    assert await _rows_of_the_project(sm) == 0
    await parked.turn(sm, project=None, ts="2999-01-03T00:00:00.000Z")
    async with sm() as session:
        reads = await unread_turns.unread_projects(session, user_id=USER, session_ids=[ERASED])
    assert [group.project for group in reads[ERASED]] == [None]
    assert await stats.project_counts(sm, user_id=USER) == {"(none)": 2}


@pytest.mark.parametrize("captured_first", [False, True], ids=["memory_first", "captured_first"])
async def test_the_public_project_delete_takes_the_turns_of_the_stored_place(
    sm, captured_first: bool
) -> None:
    rows = await _stored_turns(sm)
    deletes = [api.session_memory_delete_by_project, api.capture_inbox_delete_by_project]

    async with sm() as session, session.begin():
        for delete in reversed(deletes) if captured_first else deletes:
            await delete(session, user_id=USER, project=A)

    assert await _left(sm, rows) == _READ_STAYS
    assert await _rows_of_the_project(sm) == 0


async def _remove_by_route(sm: Sessionmaker) -> None:
    body = {"project": A, "sessionIds": [ERASED]}
    await admin_sessions.erase_sessions(_actor(USER), AdminCall(body=body))


async def _remove_by_facade(sm: Sessionmaker) -> None:
    async with sm() as session, session.begin():
        await api.remove_session_memory(session, user_id=USER, project=A, session_ids=[ERASED])


@pytest.mark.parametrize("remove", [_remove_by_route, _remove_by_facade], ids=["route", "facade"])
async def test_a_session_removal_takes_the_turns_of_its_sessions_only(sm, remove: Any) -> None:
    rows = await _stored_turns(sm)
    other = await _stored_turns(sm, "s-other")

    await remove(sm)

    assert await _left(sm, rows) == _READ_STAYS
    assert await _left(sm, other) == dict.fromkeys(other, A)


async def test_the_group_with_no_project_still_takes_a_turn_with_a_stored_place(sm) -> None:
    rows = await _stored_turns(sm)

    await admin_projects.delete_project(_actor(USER), AdminCall(body={"project": "(none)"}))

    assert await _left(sm, rows) == {}


async def test_the_session_list_of_the_project_holds_a_turn_with_a_stored_place(sm) -> None:
    await _stored_turns(sm)

    call = AdminCall(query={"project": A})
    result = await admin_sessions.project_sessions(_actor(USER), call)

    (entry,) = result.body["sessions"]
    assert (entry["sessionId"], entry["rowCount"]) == (ERASED, 1)


@pytest.mark.parametrize("linked_off", [True, False], ids=["linked_key_off", "no_switch"])
async def test_a_stored_place_follows_the_switch_of_a_linked_key(sm, linked_off: bool) -> None:
    """The stored place is the path key, and its parent folder has Deep memory on. So only the
    switch of the linked git key closes it, and only a closed turn expires."""
    git = "git:example.org/project-a"
    async with sm() as session, session.begin():
        await principals.upsert_principal(session, replace(_principal(USER), links={A: git}))
    await parked.switch(sm, on=True, project="/work")
    if linked_off:
        await parked.switch(sm, on=False, project=git)
    loose = await parked.turn(sm, project=None, ts=OLD, placedProject=A)
    await parked.park(sm)
    await parked.settings()

    await parked.sweep(sm)

    assert await parked.kept(sm, [loose]) == ([] if linked_off else [loose])
