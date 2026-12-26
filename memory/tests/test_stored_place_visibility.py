"""A stored place shows a text to nobody. Recall, the pool, the console, counts and exports read
the project only."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import json
from typing import Any

import pytest
from sqlalchemy import select, update

from memtrunk_memory.admin import archive_export
from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.owner_export import build_export
from memtrunk_memory.repositories import stats
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryArchive
from memtrunk_memory.shared.platform.clock import iso_after_seconds, now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests import parked_expiry_support as parked
from tests.capture_support import capture_turn
from tests.project_pool_support import ANN, BOB, setup, tool_recall, tool_text
from tests.test_ledger_erase_forms import _actor
from tests.test_recall_loop_scope import OTHER_PROJECT, PROJECT, _row, providers  # noqa: F401

ERASED = "/work/erased"
OLD = -10 * 86400


def _turn(marker: str, user: str, *, age: int, **fields: Any) -> dict[str, Any]:
    """A working turn of one session of *user*."""
    values = _row(marker, user_id=user, session_id=f"s-{user}", age_seconds=age)
    return values | {"tier": "working"} | fields


async def _add(*rows: dict[str, Any]) -> list[int]:
    async with get_memory_sessionmaker()() as session, session.begin():
        return await insert_memories(session, list(rows))


async def _sweep(action: str = "delete") -> int:
    """A recall protects a turn from retention, so the stamps of the recalls go first."""
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(update(SessionMemory).values(lastAccessedAt=None))
    await parked.settings(action=action)
    return await enrichment.run_memory_sweep(get_memory_sessionmaker())


async def _stored(row_id: int) -> tuple[str | None, str | None]:
    async with get_memory_sessionmaker()() as session:
        statement = select(SessionMemory.project, SessionMemory.placedProject).where(
            SessionMemory.id == row_id
        )
        return tuple((await session.execute(statement)).one())


async def _sees(user_id: str, **request: Any) -> set[str]:
    text = tool_text(await tool_recall(user_id, **request))
    return {marker for marker in ("anchor", "loose", "shared", "own") if f"zq-{marker}" in text}


async def test_no_member_of_the_pool_gets_the_turn_after_the_sweep(db_session) -> None:
    await setup(db_session, rows=False)
    anchor = _turn("anchor", ANN, age=OLD, consolidatedAt=now_iso())
    _, loose = await _add(anchor, _turn("loose", ANN, age=-60, project=None))

    assert await _sees(BOB) == {"anchor"}
    assert await _sweep() == 1

    assert await _sees(BOB) == set()
    assert await _stored(loose) == (None, PROJECT)


async def test_no_member_of_the_pool_gets_a_turn_that_a_project_delete_keeps(db_session) -> None:
    """A captured turn of the pool project follows a turn of the erased project. So the history
    gives the turn with no project to the pool project, and the delete keeps it."""
    await setup(db_session, rows=False)
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(
            capture_turn(
                userId=ANN,
                sessionId=f"s-{ANN}",
                ts=iso_after_seconds(-200),
                role="user",
                content="text",
                project=PROJECT,
            )
        )
    _, loose = await _add(
        _turn("anchor", ANN, age=-300, project=ERASED),
        _turn("loose", ANN, age=-100, project=None),
    )
    await _add(_turn("shared", ANN, age=-50, sessionId="s-other"))
    assert await _sees(BOB) == {"shared"}

    await admin_projects.delete_project(_actor(ANN), AdminCall(body={"project": ERASED}))

    assert await _sees(BOB) == {"shared"}
    assert await _stored(loose) == (None, PROJECT)


@pytest.mark.parametrize(
    ("project", "cross"),
    [(PROJECT, False), (OTHER_PROJECT, False), (None, False), (PROJECT, True)],
    ids=["the_project", "another_project", "no_project", "across_projects"],
)
async def test_the_own_recall_stays_the_same(db_session, project: str | None, cross: bool) -> None:
    await setup(db_session, rows=False)
    await knob_store.set_knobs({"memoryCrossProject": cross})
    await _add(
        _turn("anchor", BOB, age=OLD, consolidatedAt=now_iso()),
        _turn("loose", BOB, age=-60, project=None),
        _turn("own", BOB, age=-50, project=OTHER_PROJECT, sessionId="s-other"),
    )
    before = await _sees(BOB, project=project)

    assert await _sweep() == 1

    assert await _sees(BOB, project=project) == before - {"anchor"}


async def _answers(loose: int) -> dict[str, Any]:
    """What the console, the counts and the export say."""
    sm = get_memory_sessionmaker()
    sessions = {}
    for project in (PROJECT, "(none)"):
        call = AdminCall(query={"project": project})
        result = await admin_sessions.project_sessions(_actor(BOB), call)
        sessions[project] = {
            entry["sessionId"]: entry["rowCount"] for entry in result.body["sessions"]
        }
    body, _, _ = await build_export(BOB)
    assert b"placedProject" not in body
    listed = (await stats.browse_memories(sm, user_id=BOB))["rows"]
    return {
        "counts": await stats.project_counts(sm, user_id=BOB),
        "waiting": await stats.awaiting_consolidation_by_project(sm, user_id=BOB),
        "sessions": sessions,
        "listed": [row for row in listed if row["id"] == loose],
        "exported": [row for row in json.loads(body)["memories"] if row["id"] == loose],
    }


async def test_the_console_the_counts_and_the_export_stay_the_same(db_session) -> None:
    await setup(db_session, rows=False)
    _, loose = await _add(
        _turn("anchor", BOB, age=OLD, consolidatedAt=now_iso()),
        _turn("loose", BOB, age=-60, project=None),
    )
    before = await _answers(loose)
    assert before["counts"] == {PROJECT: 2, "(none)": 1}

    assert await _sweep() == 1

    after = await _answers(loose)
    # The turn that stays answers as before. The deleted turn leaves each count of the project.
    assert after["listed"] == before["listed"]
    assert after["exported"] == before["exported"]
    assert after["counts"] == {PROJECT: 1, "(none)": 1}
    assert after["waiting"] == before["waiting"] == {PROJECT: 1}
    assert after["sessions"] == {PROJECT: {f"s-{BOB}": 1}, "(none)": {f"s-{BOB}": 1}}


async def test_an_archived_turn_and_its_export_line_hold_no_project(db_session) -> None:
    await setup(db_session, rows=False)
    async with get_memory_sessionmaker()() as session, session.begin():
        captured = capture_turn(
            userId=BOB, sessionId=f"s-{BOB}", ts=now_iso(), role="user", content="x", project=None
        )
        session.add(captured)
        await session.flush()
    _, loose = await _add(
        _turn("anchor", BOB, age=OLD, consolidatedAt=now_iso()),
        _turn("loose", BOB, age=OLD + 60, project=None, consolidatedAt=now_iso())
        | {"sessionContentId": captured.id},
    )

    assert await _sweep("retain-inactive") == 2

    async with get_memory_sessionmaker()() as session:
        statement = select(SessionMemoryArchive).where(SessionMemoryArchive.memoryId == loose)
        row = (await session.scalars(statement)).one()
        turn = await session.get(MemoryCaptureTurn, captured.id)
    assert (row.project, row.placedProject, turn.project) == (None, PROJECT, None)
    line = json.loads(archive_export._line(row, False))
    assert line["project"] is None and "placedProject" not in line
