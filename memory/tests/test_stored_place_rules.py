"""The place of a waiting turn: its project, else its stored place, else the nearest earlier turn
or digest. A retention batch changes the place of no waiting turn."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import random
from typing import Any

import pytest
from sqlalchemy import func, select, union, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import erased_turns, session_memory, unread_turns
from memtrunk_memory.shared.models import MemoryCaptureTurn, SessionMemory, SessionMemoryArchive
from tests import erase_race_support as race
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.capture_support import capture_turn
from tests.erase_race_support import ERASED, USER, Sessionmaker

sm = coverage.sm

A, B, C = "/work/project-a", "/work/project-b", "/work/project-c"
OLD_1, OLD_2 = "2020-01-01T00:00:00.000Z", "2020-01-02T00:00:00.000Z"
# Never old.
NEW_1, NEW_2 = "2999-01-01T00:00:00.000Z", "2999-01-02T00:00:00.000Z"
_TABLES = (SessionMemory, SessionMemoryArchive, MemoryCaptureTurn)


async def _turn(sm: Sessionmaker, project: str | None, ts: str, **fields: Any) -> int:
    return await parked.turn(sm, project=project, ts=ts, **fields)


async def _expiring(sm: Sessionmaker, project: str | None, ts: str = OLD_1, **fields: Any) -> int:
    return await _turn(sm, project, ts, consolidatedAt=parked.OLD, **fields)


async def _reads(sm: Sessionmaker, project: str) -> list[int]:
    async with sm() as session:
        return await unread_turns.placed_ids(
            session, user_id=USER, session_id=ERASED, project=project, limit=None
        )


async def _digest(sm: Sessionmaker, project: str, ts: str) -> None:
    await parked.turn(sm, project=project, ts=ts, role="summary", tier="episodic")


async def test_a_stored_place_loses_against_a_digest_of_the_same_time(sm) -> None:
    """A turn of C, a turn with no project, a digest of B at the same time, one more such turn."""
    await _expiring(sm, C)
    first = await _turn(sm, None, NEW_1)
    await _digest(sm, B, NEW_1)
    second = await _turn(sm, None, NEW_2)
    await parked.settings()
    assert (await _reads(sm, B), await _reads(sm, C)) == ([second], [first])

    assert await parked.sweep(sm) == 1

    assert (await _reads(sm, B), await _reads(sm, C)) == ([second], [first])


async def test_a_turn_with_a_project_wins_against_a_digest_of_the_same_time(sm) -> None:
    await _turn(sm, A, NEW_1)
    await _digest(sm, B, NEW_1)
    loose = await _turn(sm, None, NEW_2)

    assert await _reads(sm, A) == [await _first_id(sm), loose]


async def _first_id(sm: Sessionmaker) -> int:
    async with sm() as session:
        return await session.scalar(select(func.min(SessionMemory.id)))


@pytest.mark.parametrize("kind", [None, "subagent"])
async def test_a_later_turn_follows_a_stored_place_unless_a_subagent_holds_it(
    sm, kind: str | None
) -> None:
    """A turn of B, a turn of A that expires, and a turn with no project. The turn with no project
    gets A, also when it is of a subagent. Then it places no later turn."""
    await _turn(sm, B, OLD_1, consolidatedAt=parked.OLD, lastAccessedAt=NEW_1)
    await _expiring(sm, A, OLD_2)
    stored = await _turn(sm, None, NEW_1, sessionKind=kind)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    later = await _turn(sm, None, NEW_2)
    expected = ([stored], [later]) if kind else ([stored, later], [])
    assert (await _reads(sm, A), await _reads(sm, B)) == expected


async def test_a_later_delete_of_a_turn_with_a_stored_place_keeps_the_chain(sm) -> None:
    await _expiring(sm, A)
    middle = await _turn(sm, None, OLD_2, consolidatedAt=parked.OLD, lastAccessedAt=NEW_1)
    await parked.settings()
    assert await parked.sweep(sm) == 1
    last = await _turn(sm, None, NEW_1)
    async with sm() as session, session.begin():
        statement = update(SessionMemory).where(SessionMemory.id == middle)
        await session.execute(statement.values(lastAccessedAt=None))

    assert await parked.sweep(sm) == 1

    assert await _reads(sm, A) == [last]


async def test_the_enrichment_takes_a_place_that_a_sweep_stored_in_between(sm, monkeypatch) -> None:
    """The enrichment has read the captured turn. A sweep then stores its place."""
    async with sm() as session, session.begin():
        captured = capture_turn(
            userId=USER,
            sessionId=ERASED,
            ts=NEW_1,
            role="user",
            content="The user asked about the invoices of the billing service.",
            project=None,
        )
        session.add(captured)
    await _expiring(sm, A)
    await parked.settings()
    swept: list[int] = []

    async def sweep() -> None:
        swept.append(await parked.sweep(sm))

    race.during(monkeypatch, enrichment, "surviving_turns", sweep, before=True)

    assert await enrichment.enrich_batch(sm) == 1

    assert swept == [1]
    async with sm() as session:
        statement = select(SessionMemory.project, SessionMemory.placedProject).where(
            SessionMemory.sessionContentId == captured.id
        )
        assert (await session.execute(statement)).one() == (None, A)


@pytest.mark.parametrize("counted", ["no_project_day", "project_day"])
async def test_the_retention_scope_of_a_turn_is_its_place(sm, counted: str) -> None:
    """In active-days mode a turn with a stored place A expires by the cutoff of A. The turns with
    no project of another session give the scope with no project its cutoff."""
    stored = await _expiring(sm, None, placedProject=A, sessionId="s-stored")
    if counted == "project_day":
        await _turn(sm, A, NEW_1, sessionId="s-a")
    else:
        await _turn(sm, None, NEW_1, sessionId="s-none")
    await parked.settings("active-days")

    await parked.sweep(sm)

    assert await parked.kept(sm, [stored]) == ([] if counted == "project_day" else [stored])


@pytest.mark.parametrize("day_of_a", ["a_project", "a_stored_place"])
async def test_the_enrichment_skips_a_captured_turn_that_is_old_in_its_place(
    sm, day_of_a: str
) -> None:
    """The window is 2 active days, and A has 2. So an older captured turn of A would expire at
    once, also when A is only its stored place."""
    fields = {"project": A} if day_of_a == "a_project" else {"project": None, "placedProject": A}
    await _turn(sm, A, NEW_1, sessionId="s-a")
    await parked.turn(sm, ts=OLD_2, sessionId="s-a", **fields)
    async with sm() as session, session.begin():
        captured = capture_turn(
            userId=USER,
            sessionId=ERASED,
            ts=OLD_1,
            role="user",
            content="The user asked about the invoices of the billing service.",
            project=None,
            placedProject=A,
        )
        session.add(captured)
    await api.set_memory_settings(
        {
            "memoryRetentionDays": 2,
            "memoryRetentionMode": "active-days",
            "memoryConsolidationEnabled": False,
        }
    )

    assert await enrichment.enrich_batch(sm) == 0


async def test_a_turn_with_a_stored_place_hides_no_turn_of_the_same_time(sm) -> None:
    """A turn of C that a recall keeps, a turn with the stored place A and a digest of B have one
    time. The later turn belongs to C, before and after the turn with the stored place goes."""
    await _expiring(sm, C, lastAccessedAt=NEW_1)
    await _expiring(sm, None, placedProject=A)
    await _digest(sm, B, OLD_1)
    later = await _turn(sm, None, NEW_1)
    await parked.settings()
    assert (await _reads(sm, C), await _reads(sm, B)) == ([later], [])

    assert await parked.sweep(sm) == 1

    assert (await _reads(sm, C), await _reads(sm, B)) == ([later], [])


def _turn_of_one_time(rng: random.Random, session_id: str, ts: str) -> Any:
    """A row of one of the four kinds that place or follow."""
    kind = rng.choice(["turn", "held", "loose", "digest"])
    fields: dict[str, Any] = {
        "userId": USER,
        "sessionId": session_id,
        "ts": ts,
        "project": rng.choice([A, B, C]) if kind in ("turn", "digest") else None,
        "placedProject": rng.choice([A, B, C]) if kind == "held" else None,
    }
    if kind == "digest":
        return SessionMemory(
            role="summary", tier="episodic", content="text", enrichedAt=OLD_1, **fields
        )
    # A recall keeps each turn that follows, so that its place can be compared after the sweep.
    return SessionMemory(
        role="user",
        tier="working",
        content="text",
        enrichedAt=OLD_1,
        lastAccessedAt=NEW_1 if kind == "loose" else rng.choice([None, NEW_1]),
        **fields,
    )


async def test_a_sweep_changes_no_place_among_turns_of_one_time(sm) -> None:
    """150 random sessions. Each of their one or two times holds 6 to 9 rows."""
    rng = random.Random(260)
    async with sm() as session, session.begin():
        for number in range(150):
            for ts in [OLD_1, OLD_1 if rng.random() < 0.3 else NEW_1]:
                for _ in range(rng.randint(6, 9)):
                    session.add(_turn_of_one_time(rng, f"s{number}", ts))
                    await session.flush()
    history, _stored, _projects = await _places(sm)

    async with sm() as session:
        # The grace cutoff keeps each turn that a recall read.
        deleted = await session_memory.delete_old(
            session, "2021-01-01", limit=10_000, grace_cutoff_iso="2021-01-01"
        )
        await session.commit()
    assert deleted > 100

    after, _stored, projects = await _places(sm)
    changed = {
        key: (place, after.get(key))
        for key, place in history.items()
        if key in projects and place != after.get(key)
    }
    assert changed == {}


def _random_turn(rng: random.Random, user: str, session_id: str) -> Any:
    kind = rng.choices(["row", "captured", "archived", "digest"], [7, 1, 1, 1])[0]
    fields: dict[str, Any] = {
        "userId": user,
        "sessionId": session_id,
        # Few times, so that many rows share one.
        "ts": rng.choice([OLD_1, OLD_2, NEW_1]),
        "project": rng.choice([A, B, C, None, None, None]),
        "sessionKind": rng.choices([None, "subagent"], [8, 1])[0],
        "role": "user",
    }
    if kind == "captured":
        return capture_turn(content="text", **fields)
    if kind == "archived":
        return SessionMemoryArchive(
            memoryId=rng.randint(10**4, 10**8), tier="working", archivedAt=NEW_1, **fields
        )
    if kind == "digest":
        fields |= {"role": "summary", "tier": "episodic"}
    else:
        fields |= {
            "tier": rng.choices(["working", "episodic"], [8, 1])[0],
            "consolidatedAt": rng.choices([None, parked.OLD], [1, 2])[0],
            "lastAccessedAt": rng.choices([None, NEW_1], [5, 1])[0],
        }
    return SessionMemory(content="text", enrichedAt=OLD_1, **fields)


async def _places(sm: Sessionmaker) -> tuple[dict, dict, dict]:
    """The place of each waiting turn with no project by the history and by the stored rows, and
    the project of each row."""
    history: dict[tuple[str, int], str] = {}
    stored: dict[int, str | None] = {}
    projects: dict[tuple[str, int], str | None] = {}
    async with sm() as session:
        keys = union(*(select(model.userId, model.sessionId) for model in _TABLES))
        for user, session_id in (await session.execute(keys)).all():
            found = await erased_turns._places(session, user, [session_id])
            for model, places in found.items():
                history |= {(model.__name__, row_id): place for row_id, _, place in places}
            for row_id, _, place in await unread_turns.loose_places(
                session, user_id=user, session_ids=[session_id]
            ):
                stored[row_id] = place
        for model in _TABLES:
            for row_id, project in await session.execute(select(model.id, model.project)):
                projects[model.__name__, row_id] = project
    return history, stored, projects


@pytest.mark.parametrize("archive", [False, True], ids=["delete", "retain_inactive"])
async def test_a_sweep_changes_the_place_of_no_waiting_turn(sm, archive: bool) -> None:
    """40 random sessions, each with two users of one session id. The batches are small."""
    rng = random.Random(258)
    async with sm() as session, session.begin():
        for number in range(40):
            for user in (f"u{number}", f"v{number}"):
                for _ in range(rng.randint(1, 6)):
                    session.add(_random_turn(rng, user, f"s{number}"))
                    await session.flush()
    history, stored, projects = await _places(sm)

    for _ in range(200):
        async with sm() as session:
            deleted = await session_memory.delete_old(
                session, "2021-01-01", limit=3, require_digest=archive, archive=archive
            )
            await session.commit()
        if not deleted:
            break
    else:
        raise AssertionError("the sweep does not end")

    history_after, stored_after, projects_after = await _places(sm)
    assert all(projects_after[key] == projects[key] for key in projects_after.keys() & projects)
    kept = history_after.keys() | (history.keys() & projects_after.keys())
    changed = {
        key: (history.get(key), history_after.get(key))
        for key in kept & projects.keys()
        if history.get(key) != history_after.get(key)
    }
    assert changed == {}
    moved = {
        row_id: (stored[row_id], history.get(("SessionMemory", row_id)), place)
        for row_id, place in stored_after.items()
        if row_id in stored
        and place not in (stored[row_id], history.get(("SessionMemory", row_id)))
    }
    assert moved == {}
    async with sm() as session:
        written = select(func.count()).where(SessionMemory.placedProject.is_not(None))
        # Enough stored places, so that the check says something.
        assert await session.scalar(written) > 10
