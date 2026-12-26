"""One retention sweep cannot always serve each user. So the order and the budget decide who waits.

The users are ``u0``, ``big`` and so on. Each turn is in January 2020 and the window is 1 day, so
every turn is old enough to expire. A turn of an earlier day is the older one.
"""

# ruff: noqa: F401, F811 -- the imported fixtures are requested by name

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import and_

from memtrunk_memory.ingestion import enrichment, parked_expiry, scope_expiry, sweep_line
from memtrunk_memory.repositories import parked_turns, session_memory
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.logs import logger
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import Sessionmaker
from tests.test_parked_expiry_failures import Failure

sm = coverage.sm

NEVER_OLD = "2999-01-01T00:00:00.000Z"
SECRET = "quasarmarker"
# The sessions whose delete steps take no row, as when another writer keeps their turns.
_held: set[str] = set()


@pytest.fixture(autouse=True)
def held_sessions(monkeypatch) -> None:
    _held.clear()
    real = parked_turns._expired

    def expired(user_id: str, session_ids: Any, **kwargs: Any) -> Any:
        doomed = real(user_id, session_ids, **kwargs)
        return and_(doomed, SessionMemory.sessionId.not_in(_held))

    monkeypatch.setattr(parked_turns, "_expired", expired)


def _ts(day: int) -> str:
    return f"2020-01-{day:02d}T00:00:00.000Z"


async def _turn(sm: Sessionmaker, user: str, day: int = 1, **fields: Any) -> int:
    values: dict[str, Any] = {"userId": user, "sessionId": f"s-{user}", "ts": _ts(day)}
    return await parked.turn(sm, **(values | fields))


async def _parked_user(sm: Sessionmaker, user: str, day: int = 1) -> int:
    """One turn of a closed project in the session of a parked job of *user*."""
    await parked.switch(sm, on=False, user=user)
    turn_id = await _turn(sm, user, day)
    await parked.park(sm, f"s-{user}", userId=user)
    return turn_id


async def _loose_user(sm: Sessionmaker, user: str, day: int = 1) -> int:
    """One turn with no project and no project before it, in the session of a parked job."""
    await parked.switch(sm, on=False, user=user)
    turn_id = await _turn(sm, user, day, project=None)
    await parked.park(sm, f"s-{user}", userId=user)
    return turn_id


def _clock(monkeypatch) -> list[float]:
    """A time that only the test moves, for the sweep and for the shares."""
    now = [0.0]
    fake = SimpleNamespace(monotonic=lambda: now[0])
    for module in (enrichment, parked_expiry, scope_expiry, sweep_line):
        monkeypatch.setattr(module, "time", fake)
    return now


def _slow_placing(monkeypatch, now: list[float], seconds: dict[str, float]) -> list[str]:
    """The placing read of a user in *seconds* takes that long. Return the user of each read."""
    users: list[str] = []
    real = parked_turns._old_loose

    async def place(sm, jobs, expires, user_id: str) -> Any:
        users.append(user_id)
        now[0] += seconds.get(user_id, 0.0)
        return await real(sm, jobs, expires, user_id)

    monkeypatch.setattr(parked_turns, "_old_loose", place)
    return users


def _placings(monkeypatch, broken: tuple[str, ...] = ()) -> list[str]:
    """The user of each read that places the turns with no project. The read of a user in *broken*
    fails."""
    users: list[str] = []
    real = parked_turns._old_loose

    async def place(sm, jobs, expires, user_id: str) -> Any:
        users.append(user_id)
        if user_id in broken:
            raise Failure(SECRET)
        return await real(sm, jobs, expires, user_id)

    monkeypatch.setattr(parked_turns, "_old_loose", place)
    return users


async def _stuck_user(sm: Sessionmaker, user: str) -> list[int]:
    """The oldest turn of *user* is found old, and each delete step leaves it."""
    _held.add(f"s-{user}")
    return [await _parked_user(sm, user)]


@pytest.fixture
def stops(monkeypatch) -> list[str]:
    """The lines of the sweeps that ended at their budget."""
    lines: list[str] = []
    monkeypatch.setattr(
        logger,
        "info",
        lambda message, *_a, **_k: lines.append(message) if "budget" in message else 0,
    )
    return lines


@pytest.fixture
def deletes(monkeypatch) -> list[tuple[str, bool, int]]:
    """``(user, turns with no project, rows)`` of each delete call of a parked session."""
    calls: list[tuple[str, bool, int]] = []
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, loose: bool, **kwargs: Any) -> int:
        deleted = await real(session, user_id=user_id, loose=loose, **kwargs)
        calls.append((user_id, loose, deleted))
        return deleted

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)
    return calls


def _gate_reads(monkeypatch) -> list[str]:
    """Record the user of each gate read."""
    reads: list[str] = []
    real = parked_expiry.read_expiry_scope

    async def read(session, user_id: str) -> Any:
        reads.append(user_id)
        return await real(session, user_id)

    monkeypatch.setattr(parked_expiry, "read_expiry_scope", read)
    return reads


async def test_users_with_new_turns_before_each_sweep_do_not_hold_back_the_others(
    sm, monkeypatch
) -> None:
    """Eight users and a budget of 3 batches of 2 rows, which holds five users with one turn each.
    Each of the first five users has a new expired turn before each sweep. The first turn of each
    user is gone after at most 2 sweeps."""
    users = [f"u{n}" for n in range(8)]
    first = {user: await _parked_user(sm, user) for user in users}
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 3)
    served: dict[str, int] = {}

    for number in range(1, 5):
        if number > 1:
            for user in users[:5]:
                await _turn(sm, user, number)
        await parked.sweep(sm)
        for user, turn_id in first.items():
            if not await parked.kept(sm, [turn_id]):
                served.setdefault(user, number)

    assert served == {user: 1 if user in users[:5] else 2 for user in users}


async def test_the_user_with_the_oldest_expired_turn_goes_first(sm, monkeypatch) -> None:
    newer, older = await _parked_user(sm, "a", 2), await _parked_user(sm, "z", 1)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [newer, older]) == [newer]


async def test_a_user_whose_oldest_turn_stays_costs_no_budget(sm, monkeypatch) -> None:
    stuck = await _stuck_user(sm, "a")
    waits = await _parked_user(sm, "b", 2)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [*stuck, waits]) == stuck


async def test_a_user_whose_oldest_turn_stays_does_not_hold_back_the_others(
    sm, monkeypatch
) -> None:
    """Before each sweep *a* also has a new expired turn in a second session. Its oldest turn
    stays, but *b* still waits in the second sweep, so *b* goes first."""
    stuck = await _stuck_user(sm, "a")
    await parked.park(sm, "s-new", userId="a")
    waits = await _parked_user(sm, "b", 2)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    left = []

    for day in (3, 4):
        await _turn(sm, "a", day, sessionId="s-new")
        assert await parked.sweep(sm) == 1
        left.append(await parked.kept(sm, [waits]))

    assert left == [[waits], []]
    assert await parked.kept(sm, stuck) == stuck


async def test_one_large_backlog_does_not_take_the_whole_budget(sm, monkeypatch, stops) -> None:
    await _parked_user(sm, "big")
    backlog = [await _turn(sm, "big") for _ in range(9)]
    others = [await _parked_user(sm, "u1", 2), await _parked_user(sm, "u2", 2)]
    await parked.settings()
    monkeypatch.setattr(parked_expiry, "_USER_BATCHES", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 5)
    # The share and the budget count rows: 2 rows of *big*, one of each other user, then *big*.

    assert await parked.sweep(sm) == 5

    assert await parked.kept(sm, others) == []
    assert len(await parked.kept(sm, backlog)) >= 6
    assert len(stops) == 1


async def test_a_user_with_more_than_its_share_ends_in_the_same_sweep(
    sm, monkeypatch, stops, deletes
) -> None:
    """The turns with no project of *big* take its first share exactly. They still go before the
    turns of their project, and the gate of the wake step is read one time for each user."""
    await _parked_user(sm, "big")
    await _turn(sm, "big", 2, project=None)
    await _turn(sm, "big", 3)
    await _turn(sm, "big", 4, project=None)
    await _parked_user(sm, "u1", 2)
    await parked.settings()
    monkeypatch.setattr(parked_expiry, "_USER_BATCHES", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    reads = _gate_reads(monkeypatch)

    assert await parked.sweep(sm) == 5

    assert [call for call in deletes if call[2]] == [
        ("big", True, 1),
        ("big", True, 1),
        ("u1", False, 1),
        ("big", False, 1),
        ("big", False, 1),
    ]
    assert (reads.count("big"), reads.count("u1")) == (
        1 + sum(user == "big" for user, _, _ in deletes),
        1 + sum(user == "u1" for user, _, _ in deletes),
    )
    assert stops == []


async def _waiting_scopes(sm: Sessionmaker, count: int) -> None:
    """Scopes with an expired turn that waits for its digest, so a delete of one takes no row."""
    for number in range(count):
        user = f"w{number}"
        await _turn(sm, user)
        await _turn(sm, user, ts=parked.NEWER)


def _normal_deletes(monkeypatch) -> list[int]:
    rows: list[int] = []

    def record(name: str) -> None:
        real = getattr(session_memory, name)

        async def delete(*args: Any, **kwargs: Any) -> int:
            rows.append(await real(*args, **kwargs))
            return rows[-1]

        monkeypatch.setattr(session_memory, name, delete)

    record("delete_old")
    record("delete_expired_in_scope")
    return rows


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_batch_that_deletes_nothing_takes_nothing_from_the_budget(
    sm, monkeypatch, mode: str
) -> None:
    await _waiting_scopes(sm, 3)
    waits = await _parked_user(sm, "p")
    await _turn(sm, "p", ts=parked.NEWER, sessionId="s-newer")
    await parked.settings(mode)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    rows = _normal_deletes(monkeypatch)

    assert await parked.sweep(sm) == 1

    assert set(rows) == {0}
    assert len(rows) == (1 if mode == "calendar-days" else 4)
    assert await parked.kept(sm, [waits]) == []


async def test_the_deadline_ends_a_sweep_of_batches_that_delete_nothing(
    sm, monkeypatch, stops
) -> None:
    await _waiting_scopes(sm, 6)
    await parked.settings("active-days")
    ticks = iter(range(0, 10_000, 100))
    monkeypatch.setattr(enrichment, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    # One pair runs in the half of the time of the first step, and one in the last step.
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_SECONDS", 350.0)
    rows = _normal_deletes(monkeypatch)

    assert await parked.sweep(sm) == 0

    assert rows == [0, 0]
    assert len(stops) == 1


async def test_the_first_delete_runs_before_the_turns_of_the_last_user_are_placed(
    sm, monkeypatch, deletes
) -> None:
    turns = [await _loose_user(sm, f"u{n}", n + 1) for n in range(4)]
    await parked.settings()
    placed = _placings(monkeypatch)
    real = parked_turns.delete_parked_turns
    placed_at_first_delete: list[list[str]] = []

    async def delete(session, **kwargs: Any) -> int:
        placed_at_first_delete.append(list(placed))
        return await real(session, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)

    assert await parked.sweep(sm) == 4

    assert placed_at_first_delete[0] == ["u0"]
    assert placed == ["u0", "u1", "u2", "u3"]
    assert await parked.kept(sm, turns) == []


async def test_the_deadline_ends_a_sweep_between_two_users(sm, monkeypatch, stops) -> None:
    """A placing read of a user can delete nothing. So the sweep reads the time before each user."""
    for user in ("a", "b", "c"):
        await _loose_user(sm, user)
    await parked.settings()
    now = _clock(monkeypatch)
    placed: list[str] = []

    async def place(_sm, _jobs, _expires, user_id: str) -> list[Any]:
        placed.append(user_id)
        now[0] += 40.0
        return []

    monkeypatch.setattr(parked_turns, "_old_loose", place)

    assert await parked.sweep(sm) == 0

    assert placed == ["a", "b"]
    assert len(stops) == 1


async def test_a_batch_costs_only_the_rows_that_it_deletes(sm, monkeypatch) -> None:
    """A budget of 2 batches of 4 rows holds 5 users with one turn each, and no 6th full batch."""
    ids = [await _parked_user(sm, f"u{n}", n + 1) for n in range(8)]
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 4)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 2)

    assert await parked.sweep(sm) == 5

    assert await parked.kept(sm, ids) == ids[5:]


async def test_a_slow_user_does_not_use_the_whole_time_of_a_sweep(sm, monkeypatch, stops) -> None:
    """Each delete call of *slow* takes 20 of the 60 seconds of a sweep. Its turn has two calls: the
    first one takes no row, and the second one takes a row. Then its share has no time left, and the
    others run in the same sweep and in the next one."""
    first = await _parked_user(sm, "slow", 1)
    backlog = [await _turn(sm, "slow", 1) for _ in range(5)]
    others = [await _parked_user(sm, "u1", 2), await _parked_user(sm, "u2", 3)]
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    now = _clock(monkeypatch)
    calls: list[str] = []
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        calls.append(user_id)
        now[0] += 20.0 if user_id == "slow" else 0.0
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)

    assert await parked.sweep(sm) == 4

    assert list(dict.fromkeys(calls)) == ["slow", "u1", "u2"]
    assert await parked.kept(sm, others) == []
    assert len(await parked.kept(sm, [first, *backlog])) == 4
    assert len(stops) == 1
    others = [await _turn(sm, "u1", 4), await _turn(sm, "u2", 5)]
    calls.clear()

    await parked.sweep(sm)

    assert list(dict.fromkeys(calls)) == ["slow", "u1", "u2"]
    assert await parked.kept(sm, others) == []


async def test_the_share_of_a_user_counts_rows_and_not_batches(sm, monkeypatch, deletes) -> None:
    """*big* has one turn in each of 4 projects, so 4 batches of one row. Its share of 2 batches of
    3 rows holds them all."""
    for number in range(4):
        project = f"/w/p{number}"
        await parked.switch(sm, on=False, user="big", project=project)
        await _turn(sm, "big", 1, project=project)
    await parked.park(sm, "s-big", userId="big")
    await _parked_user(sm, "u1", 2)
    await parked.settings()
    monkeypatch.setattr(parked_expiry, "_USER_BATCHES", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 3)

    assert await parked.sweep(sm) == 5

    assert [user for user, _, rows in deletes if rows] == ["big"] * 4 + ["u1"]


async def test_a_turn_with_no_project_counts_for_the_order_only_when_no_other_is_due(
    sm, monkeypatch
) -> None:
    """*a* has a turn with no project of day 1 and a due turn of day 5. Only the second one is
    known to be due, so *b* with a turn of day 3 goes first."""
    await _parked_user(sm, "a", 5)
    await _turn(sm, "a", 1, sessionId="s-loose", project=None)
    await parked.park(sm, "s-loose", userId="a")
    waits = await _parked_user(sm, "b", 3)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [waits]) == []


async def test_the_time_of_a_share_starts_before_the_placing_read(sm, monkeypatch, deletes) -> None:
    """The placing read of *slow* takes 15 seconds, more than the time of a share. So its turn
    deletes one batch, then *u1* runs, and then *slow* goes on."""
    await _loose_user(sm, "slow", 1)
    for _ in range(2):
        await _turn(sm, "slow", 1, project=None)
    await _parked_user(sm, "u1", 2)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    now = _clock(monkeypatch)
    _slow_placing(monkeypatch, now, {"slow": 15.0})

    assert await parked.sweep(sm) == 4

    assert [user for user, _, rows in deletes if rows] == ["slow", "u1", "slow", "slow"]


async def test_a_turn_past_its_time_still_runs_one_pair(sm, monkeypatch, deletes) -> None:
    """The delete step of the turns with no project of *slow* takes no row. The reads of *slow*
    used the time of its share, and its turn still deletes the turn of its project, before *u1*
    runs."""
    await _parked_user(sm, "slow", 1)
    await _parked_user(sm, "u1", 2)
    await parked.settings()
    now = _clock(monkeypatch)
    real = parked_expiry._wake_open

    async def wake(sessionmaker: Any, user_id: str, jobs: Any) -> Any:
        closed = await real(sessionmaker, user_id, jobs)
        now[0] += 15.0 if user_id == "slow" else 0.0
        return closed

    monkeypatch.setattr(parked_expiry, "_wake_open", wake)

    assert await parked.sweep(sm) == 2

    assert deletes[:2] == [("slow", True, 0), ("slow", False, 1)]
    assert [user for user, _, rows in deletes if rows] == ["slow", "u1"]


async def test_the_row_budget_ends_with_a_share_and_the_next_user_keeps_its_place(
    sm, monkeypatch, deletes
) -> None:
    """The share of *big* takes the whole row budget. *u1* does not leave the line, so it goes
    first in the next sweep, although *big* has the older turns."""
    await _parked_user(sm, "big")
    for _ in range(3):
        await _turn(sm, "big")
    waits = await _parked_user(sm, "u1", 2)
    await parked.settings()
    monkeypatch.setattr(parked_expiry, "_USER_BATCHES", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 2)
    reads = _gate_reads(monkeypatch)

    assert await parked.sweep(sm) == 2

    assert "u1" not in reads
    deletes.clear()
    assert await parked.sweep(sm) == 2
    assert deletes[0][0] == "u1"
    assert await parked.kept(sm, [waits]) == []


async def test_a_taken_user_deletes_one_batch_after_the_time_of_the_sweep_ended(
    sm, monkeypatch, stops
) -> None:
    """The placing read of *slow* takes 70 seconds, more than a sweep. It still deletes one batch,
    and no other user starts."""
    await _loose_user(sm, "slow", 1)
    for _ in range(2):
        await _turn(sm, "slow", 1, project=None)
    waits = await _parked_user(sm, "u1", 2)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    now = _clock(monkeypatch)
    _slow_placing(monkeypatch, now, {"slow": 70.0})

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [waits]) == [waits]
    assert len(stops) == 1


async def _stays(sm: Sessionmaker, user: str, number: int) -> list[int]:
    """One project of *user* with an old turn that each delete step leaves. Its pair deletes no
    row."""
    project, session_id = f"/w/p{number}", f"s-{user}-{number}"
    await parked.switch(sm, on=False, user=user, project=project)
    values: dict[str, Any] = {"project": project, "sessionId": session_id}
    old = await _turn(sm, user, **values)
    _held.add(session_id)
    await parked.park(sm, session_id, userId=user)
    return [old]


def _slow_deletes(
    monkeypatch, slow: str, seconds: float, now: list[float] | None = None
) -> list[tuple[str, str | None, bool]]:
    """Each delete call of a user whose name starts with *slow* takes *seconds* of the clock *now*,
    or of a new one. Return the user, the project and the step of each call."""
    now = now or _clock(monkeypatch)
    calls: list[tuple[str, str | None, bool]] = []
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, project: str | None, loose: bool, **kwargs: Any):
        calls.append((user_id, project, loose))
        now[0] += seconds if user_id.startswith(slow) else 0.0
        return await real(session, user_id=user_id, project=project, loose=loose, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)
    return calls


async def test_a_turn_of_many_empty_pairs_ends_after_one_pair(sm, monkeypatch) -> None:
    """A pair of *slow* takes 16 seconds and deletes no row, and a share has 10. So a turn of *slow*
    is one pair, and *u1* and *u2* run after the first one."""
    stays = [turn_id for n in range(5) for turn_id in await _stays(sm, "slow", n)]
    others = [await _parked_user(sm, "u1", 2), await _parked_user(sm, "u2", 3)]
    await parked.settings()
    calls = _slow_deletes(monkeypatch, "slow", 8.0)

    assert await parked.sweep(sm) == 2

    users = [user for user, _, _ in calls]
    assert users[:3] == ["slow", "slow", "u1"]
    assert users.index("u2") < users.index("slow", 2)
    assert await parked.kept(sm, others) == []
    assert await parked.kept(sm, stays) == stays


async def test_the_pair_that_can_delete_is_reached_after_some_sweeps(sm, monkeypatch) -> None:
    """Each pair takes a whole sweep. Five pairs of *slow* delete nothing, and the last one in
    the order of the projects can delete."""
    stays = [turn_id for n in range(5) for turn_id in await _stays(sm, "slow", n)]
    await parked.switch(sm, on=False, user="slow", project="/w/p9")
    old = await _turn(sm, "slow", sessionId="s-slow-9", project="/w/p9")
    await parked.park(sm, "s-slow-9", userId="slow")
    await parked.settings()
    monkeypatch.setattr(parked_expiry, "_random", random.Random(3))
    calls = _slow_deletes(monkeypatch, "slow", 30.0)
    sweeps = 0

    while await parked.kept(sm, [old]):
        calls.clear()
        await parked.sweep(sm)
        sweeps += 1
        assert len(calls) == 2 and calls[0][1] == calls[1][1]
        assert sweeps < 40

    assert sweeps > 1
    assert await parked.kept(sm, stays) == stays


@pytest.mark.parametrize("backwards", [False, True], ids=["in_order", "backwards"])
async def test_the_pairs_of_a_user_give_the_same_end_in_each_order(
    sm, monkeypatch, backwards: bool
) -> None:
    """Two closed projects in one session, each with a turn that has no project behind it. A recall
    keeps the last one. It keeps /w/p1 as its stored place when the older turns of /w/p1 go."""
    await parked.switch(sm, on=False, user="a", project="/w/p1")
    await parked.switch(sm, on=False, user="a", project="/w/p2")
    recalled = {"lastAccessedAt": NEVER_OLD}
    rows: list[dict[str, Any]] = [
        {"project": "/w/p1"},
        {"project": None},
        {"project": "/w/p2"},
        {"project": None},
        {"project": "/w/p2"},
        {"project": "/w/p1"},
        {"project": None, **recalled},
    ]
    ids = [await _turn(sm, "a", day, **fields) for day, fields in enumerate(rows, 1)]
    await parked.park(sm, "s-a", userId="a")
    await parked.settings()
    shuffle = SimpleNamespace(
        shuffle=lambda pairs: pairs.sort(key=lambda pair: str(pair[0]), reverse=backwards),
        random=lambda: 0.0,
    )
    monkeypatch.setattr(parked_expiry, "_random", shuffle)
    calls = _slow_deletes(monkeypatch, "nobody", 0.0)

    assert await parked.sweep(sm) == 6

    order = list(dict.fromkeys(project for _, project, _ in calls))
    assert order == (["/w/p2", "/w/p1"] if backwards else ["/w/p1", "/w/p2"])
    assert await parked.kept(sm, ids) == [ids[6]]
    async with sm() as session:
        assert (await session.get(SessionMemory, ids[6])).placedProject == "/w/p1"


async def test_many_users_whose_steps_all_delete_nothing_do_not_stop_the_users_behind(
    sm, monkeypatch, stops
) -> None:
    """Eight users have 2 pairs each that delete no row, and a pair takes 24 of the 60 seconds. So
    each turn is one pair, a sweep starts 3 turns and passes its limit by 12 seconds, and the third
    sweep reaches *u1*."""
    for n in range(8):
        await _stays(sm, f"s{n}", 1)
        await _stays(sm, f"s{n}", 2)
    waits = await _parked_user(sm, "u1", 2)
    await parked.settings()
    calls = _slow_deletes(monkeypatch, "s", 12.0)

    for first in (0, 3):
        calls.clear()
        assert await parked.sweep(sm) == 0
        assert [user for user, _, _ in calls] == [
            f"s{n}" for n in range(first, first + 3) for _ in "ab"
        ]

    assert await parked.kept(sm, [waits]) == [waits]
    assert await parked.sweep(sm) == 1
    assert await parked.kept(sm, [waits]) == []
    assert len(stops) == 3


async def test_the_time_of_the_sweep_ends_a_turn_after_its_first_pair(
    sm, monkeypatch, stops
) -> None:
    """The turn of *slow* begins at 55 of the 60 seconds of a sweep, and its share lasts to 65. A
    delete call takes 1.5 seconds. So its first pair ends at 58 and its second one at 61, and no
    call follows."""
    stays = [turn_id for n in range(5) for turn_id in await _stays(sm, "slow", n)]
    await parked.settings()
    now = _clock(monkeypatch)
    calls = _slow_deletes(monkeypatch, "slow", 1.5, now)
    real = parked_turns.old_parked_turns

    async def read_slowly(*args: Any, **kwargs: Any) -> Any:
        found = await real(*args, **kwargs)
        now[0] += 55.0
        return found

    monkeypatch.setattr(parked_turns, "old_parked_turns", read_slowly)

    assert await parked.sweep(sm) == 0

    assert len(calls) == 4
    assert await parked.kept(sm, stays) == stays
    assert len(stops) == 1
