"""A turn with no project keeps its place when retention deletes its earlier turn. Its project
stays empty."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import event, select, update

from memtrunk_memory.ingestion import enrichment, parked_expiry, scope_expiry
from memtrunk_memory.repositories import (
    erased_turns,
    session_memory,
    session_memory_archive,
    unread_turns,
)
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    SessionMemory,
    SessionMemoryArchive,
    SessionMemoryChunk,
)
from memtrunk_memory.shared.platform.engine import get_memory_engine
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.capture_support import capture_turn
from tests.erase_race_support import ERASED, USER, Sessionmaker
from tests.test_parked_expiry_failures import Failure

sm = coverage.sm

A, B = "/work/project-a", "/work/project-b"
DAY_1, DAY_2, DAY_3 = (f"2020-01-0{day}T00:00:00.000Z" for day in (1, 2, 3))
# Never old in either mode.
FRESH = "2999-01-01T00:00:00.000Z"


async def _expiring(sm: Sessionmaker, **fields: Any) -> int:
    """A turn that no digest reads, so the normal expiry deletes it with consolidation on."""
    return await parked.turn(sm, **({"project": A, "consolidatedAt": parked.OLD} | fields))


async def _follower(sm: Sessionmaker, **fields: Any) -> int:
    """A turn with no project that the sweep keeps."""
    return await parked.turn(sm, **({"project": None, "ts": FRESH} | fields))


async def _place_of(sm: Sessionmaker, row_id: int, model: Any = SessionMemory) -> str | None:
    """The stored place of a turn with no project. No sweep writes its project."""
    async with sm() as session:
        statement = select(model.project, model.placedProject).where(model.id == row_id)
        project, place = (await session.execute(statement)).one()
    assert project is None
    return place


async def _digest_reads(sm: Sessionmaker, project: str) -> list[int]:
    async with sm() as session:
        return await unread_turns.placed_ids(
            session, user_id=USER, session_id=ERASED, project=project, limit=None
        )


@pytest.fixture
def statements(sm) -> Iterator[list[str]]:
    seen: list[str] = []

    def record(_conn, _cursor, statement, *_rest) -> None:
        seen.append(statement)

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_cursor_execute", record)
    yield seen
    event.remove(engine, "before_cursor_execute", record)


async def _sweep_until_idle(sm: Sessionmaker) -> None:
    idle = 0
    for _ in range(40):
        idle = 0 if await parked.sweep(sm) else idle + 1
        if idle == 3:
            return
    raise AssertionError("the sweep does not get idle")


@pytest.mark.parametrize("off", [A, B], ids=["a_off", "b_off"])
@pytest.mark.parametrize("small", [True, False], ids=["small_budget", "default_budget"])
@pytest.mark.parametrize("action", parked.ACTIONS)
@pytest.mark.parametrize("mode", parked.MODES)
async def test_the_turn_with_no_project_stays_in_the_place_before_it(
    sm, monkeypatch, mode: str, action: str, small: bool, off: str
) -> None:
    """A turn of A, then a turn of B that goes with no digest, then a turn with no project."""
    scope_expiry.reset_for_testing()
    parked_expiry.reset_for_testing()
    for project in (A, B):
        await parked.switch(sm, on=project != off, project=project)
        await parked.turn(sm, project=project, sessionId=f"s-{project}", ts=parked.NEWER)
    of_a = await parked.turn(sm, project=A, ts=DAY_1)
    of_b = await _expiring(sm, project=B, ts=DAY_2)
    loose = await parked.turn(sm, project=None, ts=DAY_3)
    await parked.park(sm)
    await parked.settings(mode, action)
    if small:
        monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
        monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 2)

    await _sweep_until_idle(sm)

    kept = await parked.kept(sm, [of_a, of_b, loose])
    if off == B:
        assert kept == [of_a]
        assert await _digest_reads(sm, A) == [of_a]
    else:
        assert kept == [loose]
        assert await _digest_reads(sm, B) == [loose]
        assert await _place_of(sm, loose) == B


async def test_a_switch_that_goes_off_after_the_capture_still_holds(sm) -> None:
    """B is on while the turns come. The user then switches B off, and retention deletes the
    turn of B. No job waits yet."""
    for project in (A, B):
        await parked.switch(sm, on=True, project=project)
    # A recall keeps the turn of A.
    of_a = await parked.turn(sm, project=A, ts=DAY_1, lastAccessedAt=FRESH)
    of_b = await _expiring(sm, project=B, ts=DAY_2)
    loose = await _follower(sm)
    await parked.switch(sm, on=False, project=B)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [of_a, of_b, loose]) == [of_a, loose]
    assert await _digest_reads(sm, A) == [of_a]
    assert await _place_of(sm, loose) == B


@pytest.mark.parametrize("kind", ["row", "withheld", "captured", "archived"])
async def test_each_waiting_turn_with_no_project_gets_the_place(sm, kind: str) -> None:
    await _expiring(sm, ts=DAY_1)
    async with sm() as session, session.begin():
        if kind == "captured":
            # A newer time, so that the sweep of the capture inbox keeps it.
            follower: Any = capture_turn(
                userId=USER, sessionId=ERASED, ts=FRESH, role="user", content="text", project=None
            )
        elif kind == "archived":
            follower = SessionMemoryArchive(
                memoryId=900,
                userId=USER,
                sessionId=ERASED,
                ts=DAY_2,
                role="user",
                tier="working",
                archivedAt=FRESH,
            )
        else:
            follower = SessionMemory(
                userId=USER,
                sessionId=ERASED,
                ts=DAY_2,
                role="user",
                tier="working",
                content="text",
                enrichedAt=DAY_2,
                consolidatedAt=parked.OLD if kind == "withheld" else None,
                lastAccessedAt=FRESH,
            )
        session.add(follower)
        await session.flush()
        if kind == "row":
            session.add(
                SessionMemoryChunk(memoryId=follower.id, chunkIndex=0, text="t", userId=USER)
            )
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await _place_of(sm, follower.id, type(follower)) == A
    if kind == "row":
        async with sm() as session:
            assert list(await session.scalars(select(SessionMemoryChunk.project))) == [None]


async def test_a_turn_that_the_same_batch_deletes_keeps_the_place_in_its_copies(sm) -> None:
    """The archive row and the captured turn of the turn with no project stay after the batch.
    The write must come before the delete, so that both hold the place."""
    async with sm() as session, session.begin():
        captured = capture_turn(
            userId=USER, sessionId=ERASED, ts=FRESH, role="user", content="text", project=None
        )
        session.add(captured)
    await _expiring(sm, ts=DAY_1)
    loose = await _expiring(sm, project=None, ts=DAY_2, sessionContentId=captured.id)
    await parked.settings(action="retain-inactive")

    assert await parked.sweep(sm) == 2

    async with sm() as session:
        archived = select(SessionMemoryArchive.placedProject).where(
            SessionMemoryArchive.memoryId == loose
        )
        assert list(await session.scalars(archived)) == [A]
    assert await _place_of(sm, captured.id, MemoryCaptureTurn) == A


async def test_a_captured_turn_that_no_digest_sees_gives_the_place(sm) -> None:
    """A captured turn of B with no memory row follows the turn of A. The turn with no project
    belongs to B, and the sweep that deletes the turn of A stores B on it."""
    async with sm() as session, session.begin():
        session.add(
            capture_turn(
                userId=USER, sessionId=ERASED, ts=FRESH, role="user", content="text", project=B
            )
        )
    await _expiring(sm, ts=DAY_1)
    loose = await _follower(sm, ts="2999-01-02T00:00:00.000Z")
    assert (await _digest_reads(sm, A), await _digest_reads(sm, B)) == ([], [loose])
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await _place_of(sm, loose) == B


async def test_only_the_sessions_of_the_owner_get_the_place(sm) -> None:
    """Two users have a session with one id. The first one also has a second session, of B."""
    await _expiring(sm, ts=DAY_1)
    await _expiring(sm, ts=DAY_1, project=B, sessionId="s-second")
    first = await _follower(sm)
    second = await _follower(sm, sessionId="s-second")
    await parked.turn(sm, userId="other", project=A, ts=FRESH)
    other = await _follower(sm, userId="other")
    await parked.settings()

    assert await parked.sweep(sm) == 2

    assert await _place_of(sm, first) == A
    assert await _place_of(sm, second) == B
    assert await _place_of(sm, other) is None


async def test_a_turn_of_a_subagent_places_nothing(sm) -> None:
    await _expiring(sm, ts=DAY_1)
    await parked.turn(sm, project=B, ts=FRESH, sessionKind="subagent")
    loose = await _follower(sm)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await _place_of(sm, loose) == A


@pytest.mark.parametrize("digest_ts", [DAY_2, parked.OLD], ids=["between", "before"])
async def test_the_nearer_of_a_digest_and_a_turn_places(sm, digest_ts: str) -> None:
    """A digest of B stays. The turn of A expires, after the digest or before it."""
    turn_ts = DAY_2 if digest_ts == parked.OLD else DAY_1
    await _expiring(sm, ts=turn_ts)
    await parked.turn(sm, project=B, role="summary", tier="episodic", ts=digest_ts)
    loose = await _follower(sm)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    nearer = B if digest_ts == DAY_2 else A
    assert await _digest_reads(sm, nearer) == [loose]
    assert await _place_of(sm, loose) == (None if nearer == B else A)


@pytest.mark.parametrize("protection", ["hold", "recall"])
async def test_a_turn_that_retention_keeps_still_places(sm, monkeypatch, protection: str) -> None:
    """A hold keeps the turn from the read of the batch on. A recall comes after the write."""
    anchor = await _expiring(sm, ts=DAY_1)
    loose = await _follower(sm)
    await parked.settings()
    if protection == "hold":
        extension = MemoryExtension(retention_hold=lambda: SessionMemory.id == anchor)
        monkeypatch.delenv(extensions.ENV_VAR, raising=False)
        monkeypatch.setattr(extensions, "_registered", [extension])
    real = erased_turns.keep_places

    async def keep(session: Any, clause: Any, limit: int) -> Any:
        kept = await real(session, clause, limit)
        stmt = update(SessionMemory).where(SessionMemory.id == anchor)
        await session.execute(stmt.values(lastAccessedAt=FRESH))
        return kept

    monkeypatch.setattr(erased_turns, "keep_places", keep)

    assert await parked.sweep(sm) == 0

    assert await parked.kept(sm, [anchor]) == [anchor]
    assert await _digest_reads(sm, A) == [loose]
    assert await _place_of(sm, loose) == (A if protection == "recall" else None)


async def test_a_failed_delete_leaves_no_place_stored(sm, statements) -> None:
    anchor = await _expiring(sm, ts=DAY_1)
    loose = await _follower(sm)
    await parked.settings()

    def fail(_conn, _cursor, statement, *_rest) -> None:
        if statement.startswith("DELETE FROM session_memory "):
            raise Failure

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(Failure):
            await parked.sweep(sm)
    finally:
        event.remove(engine, "before_cursor_execute", fail)

    assert any(
        statement.startswith('UPDATE session_memory SET "placedProject"')
        for statement in statements
    )
    assert await parked.kept(sm, [anchor]) == [anchor]
    assert await _place_of(sm, loose) is None


@pytest.mark.parametrize("step", ["keep_places", "_through"])
async def test_a_failed_read_of_a_place_deletes_nothing(sm, monkeypatch, step: str) -> None:
    """The read fails for one user. The pair of another user still expires."""
    scope_expiry.reset_for_testing()
    anchor = await _expiring(sm, ts=DAY_1)
    loose = await _follower(sm)
    other = await _expiring(sm, userId="other", ts=DAY_1)
    for user in (USER, "other"):
        await parked.turn(sm, userId=user, project=A, sessionId=f"s-{user}", ts=parked.NEWER)
    await parked.settings("active-days")
    real = erased_turns._through

    async def through(session: Any, user_id: str, *args: Any) -> Any:
        if user_id == USER:
            raise Failure
        return await real(session, user_id, *args)

    def fail(_conn, _cursor, statement, parameters, *_rest) -> None:
        if statement.startswith("WITH ") and anchor in parameters:
            raise Failure

    engine = get_memory_engine().sync_engine
    if step == "_through":
        monkeypatch.setattr(erased_turns, "_through", through)
    else:
        event.listen(engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(Failure):
            await parked.sweep(sm)
    finally:
        if step == "keep_places":
            event.remove(engine, "before_cursor_execute", fail)

    assert await parked.kept(sm, [anchor, other]) == [anchor]
    assert await _place_of(sm, loose) is None


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_batch_leaves_out_only_the_rows_of_a_user_whose_erase_runs(
    sm, monkeypatch, mode: str
) -> None:
    """Two users have an erase that runs. The third user expires in the same sweep."""
    scope_expiry.reset_for_testing()
    stays, gone = {}, []
    for user in ("busy-1", "busy-2"):
        stays[user] = [
            await _expiring(sm, userId=user, ts=DAY_1),
            await _follower(sm, userId=user),
        ]
    gone = [await _expiring(sm, userId="free", ts=DAY_1)]
    loose = await _follower(sm, userId="free")
    for user in ("busy-1", "busy-2", "free"):
        await parked.turn(sm, userId=user, project=A, sessionId=f"s-{user}", ts=parked.NEWER)
    await parked.settings(mode)

    async def busy(_session: Any, user_id: str) -> bool:
        return not user_id.startswith("busy")

    monkeypatch.setattr(erased_turns, "try_writer_lock", busy)

    await parked.sweep(sm)

    assert await parked.kept(sm, gone) == []
    assert await _place_of(sm, loose) == A
    for anchor, follower in stays.values():
        assert await parked.kept(sm, [anchor, follower]) == [anchor, follower]
        assert await _place_of(sm, follower) is None


@pytest.mark.parametrize(
    "loose_in",
    [
        "no_session",
        "another_session",
        "a_session_of_another_user",
        "a_read_turn",
        "only_the_batch",
        "a_stored_place",
    ],
)
async def test_a_batch_with_no_such_turn_runs_one_more_statement(
    sm, monkeypatch, statements, loose_in: str
) -> None:
    """SQLite takes no lock for the batch, so only the read of the sessions is more."""
    doomed: dict[str, Any] = {}
    if loose_in == "another_session":
        await _follower(sm, sessionId="s-loose")
    elif loose_in == "a_session_of_another_user":
        await _follower(sm, userId="other")
    elif loose_in == "a_read_turn":
        await _follower(sm, tier="episodic")
    elif loose_in == "only_the_batch":
        doomed["project"] = None
        await _follower(sm)
    elif loose_in == "a_stored_place":
        await _follower(sm, placedProject=A)

    async def keep_nothing(session: Any, clause: Any, limit: int) -> Any:
        ids = await session.scalars(select(SessionMemory.id).where(clause).limit(limit))
        return list(ids), clause

    async def batch() -> int:
        await _expiring(sm, ts=DAY_1, **doomed)
        statements.clear()
        async with sm() as session:
            assert await session_memory.delete_old(session, parked.NEWER, limit=10) == 1
            await session.commit()
        return len(statements)

    with_places = await batch()
    monkeypatch.setattr(erased_turns, "keep_places", keep_nothing)

    assert with_places == await batch() + 1


async def _archived(sm: Sessionmaker, **fields: Any) -> int:
    """An archive row that the archive sweep deletes with a cutoff of ``DAY_3``."""
    values = {"memoryId": 900, "userId": USER, "sessionId": ERASED, "ts": DAY_1, "role": "user"}
    row = SessionMemoryArchive(**(values | {"tier": "working", "archivedAt": DAY_1} | fields))
    async with sm() as session, session.begin():
        session.add(row)
    return row.id


async def _sweep_archive(sm: Sessionmaker, limit: int = 10) -> int:
    async with sm() as session, session.begin():
        delete = session_memory_archive.delete_older_than
        return await delete(session, cutoff_iso=DAY_3, limit=limit)


@pytest.mark.parametrize("follower", ["a_memory_row", "a_turn_that_the_batch_deletes"])
async def test_the_archive_sweep_stores_the_place_before_its_delete(sm, follower: str) -> None:
    """The second case deletes the waiting archive row too. Its captured turn stays."""
    await _archived(sm, project=A)
    if follower == "a_memory_row":
        model, loose = SessionMemory, await _follower(sm)
    else:
        model = MemoryCaptureTurn
        turn = capture_turn(
            userId=USER, sessionId=ERASED, ts=FRESH, role="user", content="text", project=None
        )
        async with sm() as session, session.begin():
            session.add(turn)
        await _archived(sm, ts=DAY_2, sessionContentId=(loose := turn.id))

    assert await _sweep_archive(sm) == (1 if follower == "a_memory_row" else 2)

    assert await _place_of(sm, loose, model) == A


async def test_the_archive_sweep_leaves_out_only_the_rows_of_a_user_whose_erase_runs(
    sm, monkeypatch, statements
) -> None:
    """The batch of one row still takes the row of the user after the two that it leaves out."""
    users = ("busy-1", "busy-2", "free")
    archived = [await _archived(sm, userId=user, project=A) for user in users]
    loose = [await _follower(sm, userId=user) for user in users]

    async def busy(_session: Any, user_id: str) -> bool:
        return not user_id.startswith("busy")

    monkeypatch.setattr(erased_turns, "try_writer_lock", busy)

    assert await _sweep_archive(sm, limit=1) == 1

    # An archive row places no turn by the stored rows alone, so each placing read has the history.
    placing = [statement for statement in statements if " OVER (" in statement]
    assert placing and all("UNION ALL" in statement for statement in placing)

    async with sm() as session:
        assert list(await session.scalars(select(SessionMemoryArchive.id))) == archived[:2]
    assert [await _place_of(sm, row_id) for row_id in loose] == [None, None, A]
