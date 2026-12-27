"""A captured turn with no memory row places a turn with no project, in a digest run, the parked
expiry, the waiting count and after the capture retention sweep. The PostgreSQL tests share
``places_by_captured_rows``."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.ingestion import consolidation, parked_expiry, scope_expiry
from memtrunk_memory.repositories import capture_inbox, erased_turns, unread_turns
from memtrunk_memory.repositories.digest_backlog import count_awaiting_consolidation
from memtrunk_memory.shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryArchive
from memtrunk_memory.shared.platform.engine import get_memory_engine
from tests import erase_loose_turns_support as loose
from tests import erase_race_support as race
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests import test_unread_turns as growth
from tests.capture_support import capture_turn
from tests.erase_race_support import ERASED, USER, Sessionmaker
from tests.test_parked_expiry_failures import Failure

sm = coverage.sm

A, C = "/w/alpha", "/w/gamma"
# Newer than each turn of ``loose.add``, so only ``_CUTOFF`` separates them.
FRESH = "2999-01-01T00:00:00.000Z"
_CUTOFF = "2021-01-01T00:00:00.000Z"
_SESSION = loose.SESSION


@pytest.fixture
def statements(sm) -> Iterator[list[str]]:
    seen: list[str] = []

    def record(_conn, _cursor, statement, *_rest) -> None:
        seen.append(statement)

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_cursor_execute", record)
    yield seen
    event.remove(engine, "before_cursor_execute", record)


async def _order(sm: Sessionmaker) -> tuple[str, str]:
    """A turn of A, a short captured turn of C with no memory row, then a turn with no project.
    Return the texts of the first and of the last."""
    of_a = await loose.add(sm, 1, A)
    await loose.add(sm, 2, C, stored=False)
    return of_a, await loose.add(sm, 3, None)


async def _read_by_digests(sm: Sessionmaker, monkeypatch, *on: str) -> str:
    """Turn Deep memory on for *on*, run the digest worker and return all that it read."""
    for project in on:
        await race.allow_deep(sm, project=project)
    reader = loose.Reader()
    race.install(monkeypatch, reader, "digest")
    for _ in range(3):
        await consolidation.consolidate_working_to_episodic(sm)
    return "\n".join(reader.read)


async def _digests(sm: Sessionmaker) -> dict[str | None, set[str]]:
    """The texts behind the digests of each project."""
    async with sm() as session:
        rows = list(await session.scalars(select(SessionMemory)))
    text = {row.id: row.content for row in rows}
    found: dict[str | None, set[str]] = {}
    for row in rows:
        if row.role == "summary":
            found.setdefault(row.project, set()).update(text[key] for key in row.sourceIds or ())
    return found


async def _sweep_captured(sm: Sessionmaker, limit: int = 100) -> int:
    async with sm() as session:
        deleted = await capture_inbox.delete_old(session, _CUTOFF, limit=limit)
        await session.commit()
    return deleted


async def _captured(sm: Sessionmaker, **fields: Any) -> int:
    values: dict[str, Any] = {
        "userId": USER,
        "sessionId": _SESSION,
        "role": "user",
        "content": "text",
        "project": None,
        "ts": loose.ts(2),
    }
    async with sm() as session, session.begin():
        turn = capture_turn(**(values | fields))
        session.add(turn)
        await session.flush()
        return turn.id


async def _follower(sm: Sessionmaker, kind: str, **fields: Any) -> tuple[Any, int]:
    """A waiting turn with no project that the capture sweep keeps, and its table."""
    values: dict[str, Any] = {"userId": USER, "sessionId": _SESSION, "ts": FRESH, "role": "user"}
    values |= fields
    if kind == "captured":
        return MemoryCaptureTurn, await _captured(sm, **values)
    async with sm() as session, session.begin():
        if kind == "archived":
            row: Any = SessionMemoryArchive(
                memoryId=900, tier="working", archivedAt=FRESH, **values
            )
        else:
            row = SessionMemory(tier="working", content="text", enrichedAt=FRESH, **values)
        session.add(row)
        await session.flush()
        return type(row), row.id


async def _place_of(sm: Sessionmaker, model: Any, row_id: int) -> str | None:
    async with sm() as session:
        return await session.scalar(select(model.placedProject).where(model.id == row_id))


async def _captured_left(sm: Sessionmaker) -> set[int]:
    async with sm() as session:
        return set(await session.scalars(select(MemoryCaptureTurn.id)))


@pytest.mark.parametrize("c_on", [False, True], ids=["c_off", "c_on"])
async def test_a_digest_reads_a_turn_behind_a_captured_turn_only_in_its_project(
    sm, monkeypatch, c_on: bool
) -> None:
    of_a, follower = await _order(sm)

    read = await _read_by_digests(sm, monkeypatch, *((A, C) if c_on else (A,)))

    assert of_a in read
    assert (follower in read) is c_on
    assert await _digests(sm) == ({A: {of_a}, C: {follower}} if c_on else {A: {of_a}})


async def test_the_order_stays_after_the_capture_sweep(sm, monkeypatch) -> None:
    of_a, follower = await _order(sm)

    assert await _sweep_captured(sm) == 3

    assert await loose.captured_texts(sm) == set()
    assert await loose.places_of(sm, follower) == (C, None)
    read = await _read_by_digests(sm, monkeypatch, A)
    assert of_a in read and follower not in read


@pytest.mark.parametrize("anchor", [{"project": C}, {"placedProject": C}], ids=["own", "stored"])
@pytest.mark.parametrize("kind", ["row", "captured", "archived"])
async def test_the_capture_sweep_stores_the_place_on_each_waiting_turn(
    sm, kind: str, anchor: dict[str, str]
) -> None:
    await loose.add(sm, 1, A)
    await _captured(sm, **anchor)
    model, row_id = await _follower(sm, kind)

    assert await _sweep_captured(sm) == 2

    assert await _place_of(sm, model, row_id) == C


async def test_each_batch_of_the_capture_sweep_keeps_the_place(sm) -> None:
    """Two sessions and batches of one turn."""
    followers = []
    for session_id in (_SESSION, loose.SECOND):
        await _captured(sm, sessionId=session_id, project=C)
        followers.append(await _follower(sm, "row", sessionId=session_id))

    assert [await _sweep_captured(sm, limit=1) for _ in range(3)] == [1, 1, 0]

    assert [await _place_of(sm, *follower) for follower in followers] == [C, C]


@pytest.mark.parametrize("fails", ["delete", "read"])
async def test_a_failed_capture_sweep_stores_and_deletes_nothing(
    sm, monkeypatch, statements, fails: str
) -> None:
    anchor = await _captured(sm, project=C)
    follower = await _follower(sm, "row")
    stored: list[str] = []

    def fail(_conn, _cursor, statement, *_rest) -> None:
        if statement.startswith("DELETE FROM memory_capture_turn "):
            stored.extend(s for s in statements if 'SET "placedProject"' in s)
            raise Failure

    async def broken(*_args: Any) -> Any:
        raise Failure

    engine = get_memory_engine().sync_engine
    if fails == "read":
        monkeypatch.setattr(erased_turns, "_through", broken)
    else:
        event.listen(engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(Failure):
            await _sweep_captured(sm)
    finally:
        if fails == "delete":
            event.remove(engine, "before_cursor_execute", fail)

    assert bool(stored) is (fails == "delete")
    assert await _captured_left(sm) == {anchor}
    assert await _place_of(sm, *follower) is None


async def test_the_capture_sweep_leaves_the_turns_of_a_user_whose_erase_runs(
    sm, monkeypatch
) -> None:
    found = {}
    for user in ("busy-1", "busy-2", "free"):
        anchor = await _captured(sm, userId=user, project=C)
        found[user] = anchor, await _follower(sm, "row", userId=user)

    async def busy(_session: Any, user_id: str) -> bool:
        return not user_id.startswith("busy")

    monkeypatch.setattr(erased_turns, "try_writer_lock", busy)

    assert await _sweep_captured(sm) == 1

    assert await _captured_left(sm) == {found["busy-1"][0], found["busy-2"][0]}
    places = [await _place_of(sm, *follower) for _, follower in found.values()]
    assert places == [None, None, C]


@pytest.mark.parametrize("case", ["a_turn_with_a_row", "no_waiting_turn", "another_session"])
async def test_a_capture_batch_with_no_such_turn_runs_one_more_statement(
    sm, monkeypatch, statements, case: str
) -> None:
    """SQLite takes no lock for the batch, so only the read of the sessions is more."""
    if case != "no_waiting_turn":
        session_id = loose.SECOND if case == "another_session" else _SESSION
        await _follower(sm, "row", sessionId=session_id)

    async def keep_nothing(session: Any, clause: Any, limit: int, *, model: Any) -> Any:
        ids = await session.scalars(select(model.id).where(clause).limit(limit))
        return list(ids), clause

    async def batch() -> int:
        anchor = await _captured(sm, project=C)
        if case == "a_turn_with_a_row":
            fields = {"userId": USER, "sessionId": _SESSION, "project": C, "ts": loose.ts(2)}
            await race.add_row(sm, sessionContentId=anchor, tier="working", **fields)
        statements.clear()
        assert await _sweep_captured(sm) == 1
        return len(statements)

    with_places = await batch()
    monkeypatch.setattr(capture_inbox, "keep_places", keep_nothing)

    assert with_places == await batch() + 1


@pytest.mark.parametrize("off", [A, C], ids=["a_off", "c_off"])
async def test_a_parked_turn_behind_a_captured_turn_expires_with_its_project(sm, off: str) -> None:
    scope_expiry.reset_for_testing()
    parked_expiry.reset_for_testing()
    for project in (A, C):
        await parked.switch(sm, on=project != off, project=project)
        await parked.turn(sm, project=project, sessionId=f"s-{project}", ts=parked.NEWER)
    of_a = await parked.turn(sm, project=A, ts="2020-01-01T00:00:00.000Z")
    # The capture sweep keeps this turn, so only the history places the last one.
    await _captured(sm, sessionId=ERASED, project=C, retentionExempt=True, ts=loose.ts(2))
    follower = await parked.turn(sm, project=None, ts="2020-01-03T00:00:00.000Z")
    await parked.park(sm)
    await parked.settings()

    for _ in range(4):
        await parked.sweep(sm)

    assert await parked.kept(sm, [of_a, follower]) == ([of_a] if off == C else [follower])


async def _reads(sm: Sessionmaker) -> tuple[Any, ...]:
    """The grouped read, the two projects of the run, the turns with no project and the count."""
    async with sm() as session:
        grouped = await unread_turns.unread_projects(session, user_id=USER, session_ids=[_SESSION])
        of_project = [
            await unread_turns.placed_ids(
                session, user_id=USER, session_id=_SESSION, project=project, limit=None
            )
            for project in (A, C)
        ]
        places = await unread_turns.loose_places(session, user_id=USER, session_ids=[_SESSION])
        count = await count_awaiting_consolidation(session, USER)
    return grouped[_SESSION], of_project, sorted(place for _, _, place in places), count


async def places_by_captured_rows(sm: Sessionmaker) -> None:
    """Captured turns and archive rows place, and no read counts them. A turn that a digest read
    places too. The capture sweep then changes no place."""
    first = await loose.add(sm, 1, A)
    await loose.add(sm, 2, C, stored=False)
    second = await loose.add(sm, 3, None)
    await loose.add(sm, 4, A, consolidatedAt=loose.ts(9))
    third = await loose.add(sm, 5, None)
    gone = await loose.add(sm, 6, C)
    await loose.archive(sm, gone)
    await loose.drop_captured(sm, gone)
    fourth = await loose.add(sm, 7, None)
    async with sm() as session:
        statement = select(SessionMemory.content, SessionMemory.id)
        ids = dict((await session.execute(statement)).all())
    of_a, of_c = [first, third], [second, fourth]
    expected = (
        [
            unread_turns.ProjectTurns(
                project,
                loose.ts(oldest),
                loose.ts(newest),
                2,
                sum(len(text) for text in texts),
            )
            for project, oldest, newest, texts in ((A, 1, 5, of_a), (C, 3, 7, of_c))
        ],
        [[ids[text] for text in of_a], [ids[text] for text in of_c]],
        [A, C, C],
        {A: 2, C: 2},
    )

    assert await _reads(sm) == expected

    assert await _sweep_captured(sm) == 6

    assert await _reads(sm) == expected
    assert await loose.places_of(sm, second) == (C, None)


async def test_the_reads_place_turns_by_captured_turns_and_archive_rows(sm) -> None:
    await places_by_captured_rows(sm)


@pytest.mark.parametrize("kind", ["own_project", "stored_place", "read", "none"])
async def test_the_history_is_read_only_for_a_turn_with_no_stored_place(
    sm, statements, kind: str
) -> None:
    await loose.add(sm, 1, A)
    await loose.add(sm, 2, C, stored=False)
    fields: dict[str, Any] = {
        "own_project": {"project": A},
        "stored_place": {"placedProject": A},
        "read": {"consolidatedAt": loose.ts(9)},
        "none": {},
    }[kind]
    await parked.turn(
        sm, userId=USER, sessionId=_SESSION, ts=loose.ts(3), **{"project": None, **fields}
    )
    statements.clear()

    async with sm() as session:
        await unread_turns.placed_ids(
            session, user_id=USER, session_id=_SESSION, project=A, limit=None
        )

    assert any("memory_capture_turn" in statement for statement in statements) is (kind == "none")


async def _turns_by_project(sm: Sessionmaker, read: str) -> dict[str | None, int]:
    """The count of turns that *read* puts in each project."""
    async with sm() as session:
        if read == "unread_projects":
            found = await unread_turns.unread_projects(
                session, user_id=USER, session_ids=[_SESSION]
            )
            return {group.project: group.turns for group in found[_SESSION]}
        if read == "loose_places":
            places = await unread_turns.loose_places(session, user_id=USER, session_ids=[_SESSION])
            return dict(Counter(place for _, _, place in places))
        ids = {
            project: await unread_turns.placed_ids(
                session, user_id=USER, session_id=_SESSION, project=project, limit=None
            )
            for project in (A, C)
        }
    return {project: len(found) for project, found in ids.items() if found}


@pytest.mark.parametrize("read", ["placed_ids", "unread_projects", "loose_places"])
async def test_a_turn_that_arrives_between_the_two_reads_is_not_placed_by_the_stored_rows(
    sm, monkeypatch, read: str
) -> None:
    """A turn of A, a turn with the stored place A and a captured turn of C. A turn with no project
    arrives after the read that finds no turn without a place."""
    await loose.add(sm, 1, A)
    own = {"userId": USER, "sessionId": _SESSION, "project": None}
    await parked.turn(sm, **own, ts=loose.ts(2), placedProject=A)
    await loose.add(sm, 3, C, stored=False)
    real = AsyncSession.scalar
    late: list[int] = []

    async def then_arrive(session: Any, statement: Any, *args: Any, **kwargs: Any) -> Any:
        result = await real(session, statement, *args, **kwargs)
        if not late and "placedProject" in str(statement):
            late.append(await parked.turn(sm, **own, ts=loose.ts(4)))
        return result

    monkeypatch.setattr(AsyncSession, "scalar", then_arrive)
    in_a = 1 if read == "loose_places" else 2

    # A later read can see the turn in C. No read may put it in A.
    assert (await _turns_by_project(sm, read))[A] == in_a

    assert late
    assert await _turns_by_project(sm, read) == {A: in_a, C: 1}


@pytest.mark.parametrize("kind", ["captured", "archived"])
async def test_a_turn_of_a_subagent_places_nothing_from_the_history(sm, kind: str) -> None:
    await loose.add(sm, 1, A)
    await _follower(sm, kind, project=C, sessionKind="subagent", ts=loose.ts(2))
    await loose.add(sm, 3, None)

    assert await _turns_by_project(sm, "placed_ids") == {A: 2}


async def test_a_captured_turn_of_the_same_time_places_nothing(sm) -> None:
    """The captured turn of C gets an id below the memory id of the last turn. So only the order of
    the two tables puts it after that turn."""
    await _captured(sm, project=C, ts=loose.ts(3))
    await loose.add(sm, 1, A)
    await loose.add(sm, 3, None)

    assert await _turns_by_project(sm, "placed_ids") == {A: 2}


async def _captured_session(sm: Sessionmaker, turns: int) -> str:
    """*turns* captured turns, the first of A, each second one with a memory row."""
    session_id = f"s-{turns}"
    async with sm() as session, session.begin():
        fields = [
            {
                "userId": USER,
                "sessionId": session_id,
                "project": A if n == 0 else None,
                "role": "user",
                "ts": f"2020-01-01T{n // 3600:02d}:{n // 60 % 60:02d}:{n % 60:02d}.000Z",
                "content": "The user wrote about the billing service.",
            }
            for n in range(turns)
        ]
        captured = [capture_turn(**values) for values in fields]
        session.add_all(captured)
        await session.flush()
        session.add_all(
            SessionMemory(sessionContentId=turn.id, tier="working", enrichedAt=FRESH, **values)
            for turn, values in list(zip(captured, fields, strict=True))[1::2]
        )
    return session_id


async def test_the_reads_grow_in_proportion_to_a_captured_session(sm, statements) -> None:
    small = await _captured_session(sm, 200)
    statements.clear()
    base = await growth._steps(sm, small)
    base_statements = len(statements)
    large = await _captured_session(sm, 200 * growth._GROWTH)
    statements.clear()
    grown = await growth._steps(sm, large)

    assert base > 0
    assert grown < base * growth._RATIO_LIMIT, (base, grown)
    assert len(statements) == base_statements
