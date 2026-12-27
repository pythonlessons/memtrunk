"""What runs while a place changes: a digest in its model call, a removal that is refused, and the
reads of the session list."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import logging
from typing import Any

import pytest
from sqlalchemy import event, select

from memtrunk_memory import api
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.ingestion import consolidation, early_digest, enrichment, project_run
from memtrunk_memory.repositories.erase_guard import SourceErasedError, surviving_turns
from memtrunk_memory.shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryArchive
from memtrunk_memory.shared.platform.clock import iso_after_seconds
from memtrunk_memory.shared.platform.engine import get_memory_engine
from tests import erase_race_support as race
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.capture_support import capture_turn
from tests.erase_race_support import ERASED, USER, Sessionmaker
from tests.test_ledger_erase_forms import _actor

sm = coverage.sm

A, B = "/work/project-a", "/work/project-b"
OLD = "2020-01-01T00:00:00.000Z"
NEW = "2999-01-01T00:00:00.000Z"
# The shipped defaults of the two settings that the other tests turn off.
_DEFAULTS = {"memorySynthesisEnabled": True, "memoryKnownFactsEnabled": True}


async def _captured(sm: Sessionmaker, project: str | None, ts: str, **fields: Any) -> int:
    values = {"userId": USER, "sessionId": ERASED, "role": "user", "content": "text"} | fields
    async with sm() as session, session.begin():
        turn = capture_turn(project=project, ts=ts, **values)
        session.add(turn)
        await session.flush()
        return turn.id


async def _capture_b(sm: Sessionmaker) -> None:
    """A captured turn of B with no memory row, between the turn of A and the turns with no project
    of ``_turns_of_a``. It puts them in B."""
    # Idle, and newer than the retention windows.
    await _captured(sm, B, iso_after_seconds(-4 * 3600))


async def _turns_of_a(sm: Sessionmaker, *, anchor: str) -> list[int]:
    """A turn of A, then four turns with no project. They belong to A until ``_capture_b``."""
    for project in (A, B):
        await race.allow_deep(sm, project=project)
    read = {"tier": "episodic"} if anchor == "read" else {"tier": "working"}
    await race.add_row(sm, project=A, role="user", ts=OLD, consolidatedAt=OLD, **read)
    return [
        await race.add_row(
            sm,
            project=None,
            role=role,
            tier="working",
            ts=iso_after_seconds(-3 * 3600 + number),
            content=f"{race.ERASED_TEXT} Turn {number}. " * 5,
        )
        for number, role in enumerate(("user", "assistant", "user", "assistant"))
    ]


async def _rows(sm: Sessionmaker) -> list[SessionMemory]:
    async with sm() as session:
        return list(await session.scalars(select(SessionMemory).order_by(SessionMemory.id)))


def _digests(rows: list[SessionMemory]) -> list[str | None]:
    return [row.project for row in rows if row.role == "summary" and row.ts > OLD]


@pytest.mark.parametrize("settings", [{}, _DEFAULTS], ids=["quiet", "default_settings"])
@pytest.mark.parametrize("earlier_digest", [False, True], ids=["first", "with_an_earlier_digest"])
@pytest.mark.parametrize("kind", ["project", "session"])
async def test_a_delete_inside_the_model_call_stores_nothing_of_the_project(
    sm, monkeypatch, caplog, kind: str, earlier_digest: bool, settings: dict[str, Any]
) -> None:
    caplog.set_level(logging.INFO, logger="memtrunk_memory")
    await api.set_memory_settings(settings)
    loose = await _turns_of_a(sm, anchor="read")
    if earlier_digest:
        await race.add_row(sm, project=A, ts="2020-01-01T00:00:01.000Z", consolidatedAt=OLD)
    deleted: list[str] = []

    async def delete() -> None:
        deleted.append(kind)
        await _capture_b(sm)
        await race.erase(sm, kind, project=A)

    model = race.Model(delete)
    race.install(monkeypatch, model, "digest")

    await consolidation.consolidate_working_to_episodic(sm)

    assert deleted == [kind]
    # No row of these turns is gone. Only their place changed, and the log says that it can.
    assert [text for text in caplog.messages if "digest discarded" in text] == [
        "[MemoryConsolidation] digest discarded, a source row is gone, a turn changed its place "
        f"or an erase runs (session_id={ERASED})"
    ]
    rows = await _rows(sm)
    assert [row.id for row in rows] == loose
    assert [(row.project, row.placedProject, row.tier) for row in rows] == [
        (None, B, "working")
    ] * 4

    # The discard does not repeat. The next run reads the turns in their new place.
    await consolidation.consolidate_working_to_episodic(sm)
    assert _digests(await _rows(sm)) == [B]


@pytest.mark.parametrize("captured_b", [False, True], ids=["same_place", "another_place"])
async def test_a_sweep_inside_the_model_call(sm, monkeypatch, captured_b: bool) -> None:
    """The sweep deletes the turn of A and stores the place of each later turn. A place that is
    still A keeps the paid digest."""
    loose = await _turns_of_a(sm, anchor="withheld")
    await parked.settings()
    await api.set_memory_settings({"memoryConsolidationEnabled": True})
    swept: list[int] = []

    async def sweep() -> None:
        if captured_b:
            await _capture_b(sm)
        swept.append(await enrichment.run_memory_sweep(sm))

    model = race.Model(sweep)
    race.install(monkeypatch, model, "digest")

    await consolidation.consolidate_working_to_episodic(sm)

    assert swept == [1]
    rows = await _rows(sm)
    turns = [row for row in rows if row.id in loose]
    place = B if captured_b else A
    assert [(row.project, row.placedProject) for row in turns] == [(None, place)] * 4
    assert _digests(rows) == ([] if captured_b else [A])
    assert model.calls.count("digest") == 1
    await consolidation.consolidate_working_to_episodic(sm)
    assert _digests(await _rows(sm)) == [place]


async def test_a_second_digest_call_is_not_made_after_the_place_changed(sm) -> None:
    loose = await _turns_of_a(sm, anchor="read")
    turns = await project_run._load_turns(
        sm, user_id=USER, session_id=ERASED, project=A, limit=None
    )
    values: dict[str, Any] = {
        "user_id": USER,
        "session_id": ERASED,
        "project": A,
        "turns": turns,
        "bucket_day": "2999-01-01",
        "spend_cap": 100.0,
    }
    assert len(turns) == 4 and await early_digest.may_call_again(sm, **values)

    await _capture_b(sm)
    await race.erase(sm, "project", project=A)

    # The erase keeps the turns of B, and it stores B on them.
    kept = [(row.id, row.project, row.placedProject) for row in await _rows(sm)]
    assert kept == [(row_id, None, B) for row_id in loose]
    with pytest.raises(SourceErasedError):
        await early_digest.may_call_again(sm, **values)


async def _archived_read_turn(sm: Sessionmaker) -> None:
    """A captured turn with the stored place A, whose memory row a digest read and retention then
    moved to the archive. One turn of A stays in the session."""
    content_id = await _captured(sm, None, OLD, placedProject=A)
    async with sm() as session, session.begin():
        session.add(
            SessionMemoryArchive(
                memoryId=777,
                sessionContentId=content_id,
                userId=USER,
                sessionId=ERASED,
                ts=OLD,
                role="user",
                tier="episodic",
                placedProject=A,
                archivedAt=NEW,
            )
        )
    await parked.turn(sm, project=A, ts=NEW)


@pytest.mark.parametrize("kind", ["project", "session", "facade"])
async def test_a_removal_takes_the_captured_turn_of_an_archived_read_turn(sm, kind: str) -> None:
    await _archived_read_turn(sm)

    if kind == "facade":
        async with sm() as session, session.begin():
            await api.remove_session_memory(session, user_id=USER, project=A, session_ids=[ERASED])
    else:
        await race.erase(sm, kind, project=A)

    async with sm() as session:
        assert list(await session.scalars(select(MemoryCaptureTurn.id))) == []
        statement = select(SessionMemoryArchive.placedProject)
        assert list(await session.scalars(statement)) == [None]


async def test_a_refused_removal_writes_no_project(sm) -> None:
    """A row of B derives from a turn of A, so the removal is refused. The caller commits."""
    anchor = await parked.turn(sm, project=A, ts=OLD)
    loose = await parked.turn(sm, project=None, ts=NEW)
    await race.add_row(sm, project=B, sourceIds=[anchor])

    async with sm() as session, session.begin():
        with pytest.raises(api.SessionErasureConflict):
            await api.remove_session_memory(session, user_id=USER, project=A, session_ids=[ERASED])

    rows = {row.id: (row.project, row.placedProject) for row in await _rows(sm)}
    assert rows[loose] == (None, None) and anchor in rows


async def test_the_session_list_keeps_its_limit_and_its_counts(sm) -> None:
    """200 sessions of A are listed. An older one is cut off and holds a turn with the stored place
    A. A session whose only turn of A has it as its stored place is newer than all."""
    async with sm() as session, session.begin():
        fields: dict[str, Any] = {"userId": USER, "role": "user", "tier": "working", "content": "x"}
        session.add_all(
            SessionMemory(sessionId=f"s-{number:03d}", project=A, ts=NEW, enrichedAt=NEW, **fields)
            for number in range(200)
        )
        session.add(SessionMemory(sessionId="cut", project=A, ts=OLD, enrichedAt=OLD, **fields))
        session.add(
            SessionMemory(sessionId="cut", placedProject=A, ts=NEW, enrichedAt=OLD, **fields)
        )
        newest = "2999-01-02T00:00:00.000Z"
        session.add(
            SessionMemory(sessionId="stored", placedProject=A, ts=newest, enrichedAt=OLD, **fields)
        )

    call = AdminCall(query={"project": A})
    body = (await admin_sessions.project_sessions(_actor(USER), call)).body

    listed = {entry["sessionId"]: entry["rowCount"] for entry in body["sessions"]}
    assert len(listed) == 200 and body["truncated"]
    assert "cut" not in listed
    assert listed["stored"] == 1 and "s-199" not in listed


async def test_sqlite_runs_no_statement_to_hold_a_captured_turn(sm) -> None:
    """SQLite has one writer, so the write lock already keeps each delete out."""
    turn_id = await _captured(sm, None, NEW)
    statements: list[str] = []

    def record(_conn, _cursor, statement, *_rest) -> None:
        statements.append(statement)

    async def count(*, hold: bool) -> int:
        statements.clear()
        async with sm() as session:
            assert await surviving_turns(session, [(USER, turn_id)], hold=hold) == {turn_id}
        return len(statements)

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_cursor_execute", record)
    try:
        assert await count(hold=True) == await count(hold=False) > 0
    finally:
        event.remove(engine, "before_cursor_execute", record)
