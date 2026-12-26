"""Which waiting turns an erase of a project takes: the captured turns decide the project, a turn
that no digest read still waits, and an archived turn waits too."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy import event

from memtrunk_memory.repositories import erased_turns, session_memory, stats
from memtrunk_memory.shared.platform.engine import get_memory_engine
from memtrunk_memory.shared.platform.logs import logger
from memtrunk_memory.shared.request_literals import _HARNESS_TURN_LITERALS
from tests import erase_loose_turns_support as loose
from tests import test_digest_chunk_coverage as coverage
from tests.erase_loose_turns_support import A, B, SECOND, SESSION

sm = coverage.sm

ERASES = {"project": loose.erase_project, "session": loose.erase_sessions}


async def _archive_all(sm) -> None:
    """The archive step of the retention sweep, over every turn."""
    async with sm() as session, session.begin():
        await session_memory.delete_old(session, "2021-01-01", limit=100, archive=True)


@pytest.mark.parametrize("kind", ERASES)
async def test_a_turn_that_only_the_stored_rows_put_in_the_project_moves(sm, kind: str) -> None:
    await loose.add(sm, 1, A)
    before = await loose.add(sm, 2, None)
    await loose.add(sm, 3, B)
    erased = await loose.add(sm, 4, None)
    await loose.add(sm, 5, A, stored=False)
    theirs = await loose.add(sm, 6, None)
    await loose.add_chunk(sm, theirs)

    await ERASES[kind]()

    assert await loose.stored_texts(sm) >= {before, theirs}
    assert erased not in await loose.captured_texts(sm)
    assert await loose.projects_of(sm, theirs) == (None, None)
    assert await loose.places_of(sm, theirs) == (A, A)
    assert await loose.chunk_projects(sm) == [None]


async def test_a_turn_behind_a_captured_turn_of_another_project_stays_with_it(sm) -> None:
    await loose.add(sm, 1, A)
    await loose.add(sm, 2, B, stored=False)
    theirs = await loose.add(sm, 3, None)

    await loose.erase_project(A)

    assert theirs in await loose.stored_texts(sm)
    assert await loose.projects_of(sm, theirs) == (None, None)
    assert await loose.places_of(sm, theirs) == (B, B)


@pytest.mark.parametrize(
    "withheld",
    [
        {"kind": "subagent"},
        {"originClass": "untrusted"},
        {"prefix": _HARNESS_TURN_LITERALS[0] + " "},
    ],
    ids=["subagent", "untrusted", "client_text"],
)
async def test_a_turn_that_no_digest_read_is_erased(sm, monkeypatch, withheld: dict) -> None:
    await loose.add(sm, 1, B)
    waits = await loose.add(sm, 2, None, **withheld)
    await loose.add(sm, 3, B)
    assert waits not in await loose.digest_of(sm, monkeypatch, B)

    counts = await stats.project_counts(sm, user_id="erase-user")
    (session,) = (await loose.inventory())["sessions"]
    result = await loose.erase_project()

    assert waits not in await loose.stored_texts(sm)
    assert waits not in await loose.captured_texts(sm)
    assert counts[B] == result["deletedMemories"]
    assert session["tierCounts"].get("working") == 1


@pytest.mark.parametrize("kind", ERASES)
async def test_an_archived_turn_with_no_project_is_erased(sm, kind: str) -> None:
    await loose.add(sm, 1, A)
    await loose.add(sm, 2, B)
    waits = await loose.add(sm, 3, None)
    await loose.archive(sm, waits)

    await ERASES[kind]()

    assert waits not in await loose.captured_texts(sm)
    assert await loose.archived_projects(sm) == []


@pytest.mark.parametrize("kind", ERASES)
async def test_a_session_with_every_turn_in_the_archive_is_placed(sm, kind: str) -> None:
    kept = await loose.add(sm, 1, A)
    await loose.add(sm, 2, B)
    waits = await loose.add(sm, 3, None)
    await _archive_all(sm)

    await ERASES[kind]()

    assert await loose.captured_texts(sm) == {kept}
    assert waits not in await loose.stored_texts(sm)
    assert await loose.archived_projects(sm) == [A]


async def test_an_archived_row_with_no_captured_turn_places_a_later_turn(sm) -> None:
    await loose.add(sm, 1, A)
    gone = await loose.add(sm, 2, B)
    waits = await loose.add(sm, 3, None)
    await loose.archive(sm, gone)
    await loose.drop_captured(sm, gone)

    await loose.erase_project()

    assert waits not in await loose.stored_texts(sm)


async def test_an_archived_turn_of_another_project_moves_no_archive_row(sm) -> None:
    await loose.add(sm, 1, A)
    waits = await loose.add(sm, 2, None)
    await loose.add(sm, 3, B)
    await loose.archive(sm, waits)

    await loose.erase_project()

    assert waits in await loose.captured_texts(sm)
    assert await loose.archived_projects(sm) == [None]


async def test_a_failed_placing_read_keeps_the_stored_session_counts(sm, monkeypatch) -> None:
    await loose.add(sm, 1, B)
    await loose.add(sm, 2, None)
    lines: list[str] = []
    monkeypatch.setattr(logger, "warn", lambda message, *_a, **_k: lines.append(message))

    def broken(*_args, **_kwargs):
        raise RuntimeError("quasarmarker")

    monkeypatch.setattr(erased_turns, "placed_turns", broken)

    (session,) = (await loose.inventory())["sessions"]

    assert session["rowCount"] == 1
    assert [line for line in lines if "RuntimeError" in line]
    assert not any("quasarmarker" in line for line in lines)


@pytest.fixture
def statements(sm) -> Iterator[list[str]]:
    """The text of each statement that runs."""
    engine = get_memory_engine().sync_engine
    seen: list[str] = []

    def record(_conn, _cursor, statement, *_args) -> None:
        seen.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    yield seen
    event.remove(engine, "before_cursor_execute", record)


def _project_reads(statements: list[str]) -> list[str]:
    """The reads that say which sessions of a count hold the project."""
    return [s for s in statements if "memory_capture_turn" in s and "turns_before" not in s]


async def test_a_count_names_each_session_once(sm, monkeypatch, statements) -> None:
    monkeypatch.setattr(erased_turns, "SESSIONS_PER_STATEMENT", 2)
    # A slow machine must not end the count.
    monkeypatch.setattr(erased_turns, "_COUNT_SECONDS", 600.0)
    await loose.add(sm, 1, B)
    for minute in range(2, 7):
        await loose.add(sm, minute, None)
    statements.clear()

    assert await stats.project_counts(sm, user_id="erase-user") == {B: 6, "(none)": 5}

    assert len(_project_reads(statements)) == 1


async def test_a_count_that_is_out_of_time_reads_no_session(sm, monkeypatch, statements) -> None:
    monkeypatch.setattr(erased_turns, "_COUNT_SECONDS", 0.0)
    await loose.add(sm, 1, B)
    await loose.add(sm, 2, None)
    statements.clear()

    assert await stats.project_counts(sm, user_id="erase-user") == {B: 1, "(none)": 1}

    assert _project_reads(statements) == []


@pytest.mark.parametrize("kind", ["project", "session"])
async def test_an_erase_over_several_batches_takes_each_turn(sm, monkeypatch, kind: str) -> None:
    for name in ("SESSIONS_PER_PASS", "SESSIONS_PER_STATEMENT", "IDS_PER_STATEMENT"):
        monkeypatch.setattr(erased_turns, name, 1)
    # A batch of one needs many statements, and a slow machine must not end the count.
    monkeypatch.setattr(erased_turns, "_COUNT_SECONDS", 600.0)
    kept: set[str] = set()
    for session_id in (SESSION, SECOND):
        kept.add(await loose.add(sm, 1, A, session_id=session_id))
        await loose.add(sm, 2, B, session_id=session_id)
        for minute in (3, 4):
            await loose.add(sm, minute, None, session_id=session_id)
        await loose.add(sm, 5, None, session_id=session_id, stored=False)
        for minute in (6, 7):
            await loose.archive(sm, await loose.add(sm, minute, None, session_id=session_id))

    counts = await stats.project_counts(sm, user_id="erase-user")
    listed = (await loose.inventory())["sessions"]
    if kind == "project":
        result = await loose.erase_project()
        assert result["deletedMemories"] == 6
    else:
        result = await loose.erase_sessions(SESSION, SECOND)
        assert result["deleted"]["session_memory"] == 6

    assert (counts[B], [entry["rowCount"] for entry in listed]) == (6, [3, 3])
    assert await loose.stored_texts(sm) == kept
    assert await loose.captured_texts(sm) == kept
    assert await loose.archived_projects(sm) == []
