"""One retention sweep cannot always serve each user. So the order and the budget decide who waits.

The users are ``u0``, ``big`` and so on. Each turn is in January 2020 and the window is 1 day, so
every turn is old enough to expire. A turn of an earlier day is the older one.
"""

# ruff: noqa: F401, F811 -- the imported fixtures are requested by name

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.ingestion import enrichment, parked_expiry
from memtrunk_memory.repositories import parked_turns, session_memory
from memtrunk_memory.shared.platform.logs import logger
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import Sessionmaker
from tests.test_parked_expiry_failures import Failure, warnings

sm = coverage.sm

NEVER_OLD = "2999-01-01T00:00:00.000Z"
SECRET = "quasarmarker"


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
    """The oldest turn of *user* stays, because a newer turn with no project needs it."""
    old = await _parked_user(sm, user)
    return [old, await _turn(sm, user, project=None, ts=NEVER_OLD)]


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


def _gate_reads(monkeypatch, fails_at: dict[str, int]) -> list[str]:
    """Record the user of each gate read. The read of a user in *fails_at* fails when it has that
    number, counted from 1 since the last clear of the list."""
    reads: list[str] = []
    real = parked_expiry.read_expiry_scope

    async def read(session, user_id: str) -> Any:
        reads.append(user_id)
        if reads.count(user_id) == fails_at.get(user_id):
            raise Failure(SECRET)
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


async def test_a_user_whose_delete_fails_goes_last_in_the_next_sweep(
    sm, monkeypatch, warnings
) -> None:
    broken = await _parked_user(sm, "broken", 1)
    healthy = [await _parked_user(sm, "u1", 2), await _parked_user(sm, "u2", 3)]
    await parked.settings()
    calls: list[str] = []
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        calls.append(user_id)
        if user_id == "broken":
            raise Failure(SECRET)
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)

    for number, order in enumerate((["broken", "u1", "u2"], ["u1", "u2", "broken"]), 1):
        if number > 1:
            healthy = [await _turn(sm, "u1", 4), await _turn(sm, "u2", 5)]
        calls.clear()
        warnings.clear()

        with pytest.raises(Failure):
            await parked.sweep(sm)

        assert list(dict.fromkeys(calls)) == order
        assert warnings == ["[MemoryEnrichment] parked turns kept, delete failed: Failure"]
        assert await parked.kept(sm, [broken, *healthy]) == [broken]


async def test_a_failed_delete_puts_a_user_behind_also_when_its_oldest_turn_went(
    sm, monkeypatch, warnings, deletes
) -> None:
    await _parked_user(sm, "broken", 1)
    await _turn(sm, "broken", 2)
    await _parked_user(sm, "u1", 3)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        if ("broken", False, 1) in deletes and user_id == "broken":
            raise Failure(SECRET)
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)
    with pytest.raises(Failure):
        await parked.sweep(sm)
    await _turn(sm, "u1", 5)
    deletes.clear()
    # One batch: only the user in front gets it.
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)

    await parked.sweep(sm)

    assert ("u1", False, 1) in deletes


@pytest.mark.parametrize("fails_at", [1, 4], ids=["wake_step", "after_the_oldest_turn_went"])
async def test_a_user_whose_gate_read_fails_goes_last_in_the_next_sweep(
    sm, monkeypatch, warnings, fails_at: int
) -> None:
    await _parked_user(sm, "broken", 1)
    await _turn(sm, "broken", 2)
    await _parked_user(sm, "u1", 3)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    reads = _gate_reads(monkeypatch, {"broken": fails_at})

    for number, order in enumerate((["broken", "u1"], ["u1", "broken"]), 1):
        if number > 1:
            await _turn(sm, "u1", 4)
        reads.clear()
        warnings.clear()

        await parked.sweep(sm)

        assert list(dict.fromkeys(reads)) == order
        assert warnings == ["[MemoryEnrichment] parked turns kept, gate unread: Failure"]


async def test_a_user_that_the_next_sweep_does_not_reach_goes_first_again(
    sm, monkeypatch, warnings, deletes
) -> None:
    """The first sweep cannot read the gate of *broken*. The second one has one batch, and that
    goes to the other user. The third one starts with *broken* again."""
    broken = await _parked_user(sm, "broken", 1)
    await _parked_user(sm, "u1", 2)
    await parked.settings()
    fails_at = {"broken": 1}
    reads = _gate_reads(monkeypatch, fails_at)
    await parked.sweep(sm)
    fails_at.clear()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    await _turn(sm, "u1", 3)
    await parked.sweep(sm)
    assert await parked.kept(sm, [broken]) == [broken]
    await _turn(sm, "u1", 4)
    reads.clear()

    await parked.sweep(sm)

    assert reads[0] == "broken"
    assert await parked.kept(sm, [broken]) == []


async def test_a_user_whose_oldest_turn_stays_costs_no_budget(sm, monkeypatch) -> None:
    stuck = await _stuck_user(sm, "a")
    waits = await _parked_user(sm, "b", 2)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [*stuck, waits]) == stuck


async def test_a_user_whose_oldest_turn_stays_goes_behind_in_the_next_sweep(
    sm, monkeypatch
) -> None:
    """Before each sweep *a* also has a new expired turn in a second session. Its oldest turn
    stays, so it does not go first two times in a row."""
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
    reads = _gate_reads(monkeypatch, {})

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
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_SECONDS", 250.0)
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


async def test_a_user_whose_placing_read_fails_goes_last_in_the_next_sweep(
    sm, monkeypatch, warnings
) -> None:
    broken = await _loose_user(sm, "broken", 1)
    healthy = await _loose_user(sm, "u1", 2)
    await parked.settings()
    placed = _placings(monkeypatch, ("broken",))

    for number, order in enumerate((["broken", "u1"], ["u1", "broken"]), 1):
        if number > 1:
            healthy = await _turn(sm, "u1", 3, project=None)
        placed.clear()

        with pytest.raises(Failure):
            await parked.sweep(sm)

        assert placed == order
        assert await parked.kept(sm, [broken, healthy]) == [broken]


async def test_a_user_that_the_ended_reads_left_out_goes_first_in_the_next_sweep(
    sm, monkeypatch, warnings
) -> None:
    """Two reads fail in a row and end the reads. So the sweep places no turn of *u1*."""
    for day, user in enumerate(("b1", "b2"), 1):
        await _loose_user(sm, user, day)
    waits = await _loose_user(sm, "u1", 3)
    await parked.settings()
    monkeypatch.setattr(parked_turns, "_FAILURES_IN_A_ROW", 2)
    placed = _placings(monkeypatch, ("b1", "b2"))

    with pytest.raises(Failure):
        await parked.sweep(sm)

    assert placed == ["b1", "b2"]
    assert await parked.kept(sm, [waits]) == [waits]
    placed.clear()

    with pytest.raises(Failure):
        await parked.sweep(sm)

    assert placed[0] == "u1"
    assert await parked.kept(sm, [waits]) == []


async def test_a_read_that_works_starts_the_count_of_failed_placing_reads_again(
    sm, monkeypatch, warnings
) -> None:
    users = ("b1", "u1", "b2", "u2")
    ids = [await _loose_user(sm, user, day) for day, user in enumerate(users, 1)]
    await parked.settings()
    monkeypatch.setattr(parked_turns, "_FAILURES_IN_A_ROW", 2)
    _placings(monkeypatch, ("b1", "b2"))

    with pytest.raises(Failure):
        await parked.sweep(sm)

    assert await parked.kept(sm, ids) == [ids[0], ids[2]]


async def test_a_user_whose_placed_turns_are_not_due_deletes_nothing_and_goes_behind(
    sm, monkeypatch, deletes
) -> None:
    """PROJECT of *a* has one active day, so nothing of it is due. Another scope has a later
    cutoff, so the first read finds the turn with no project of *a*."""
    await parked.switch(sm, on=False, user="a")
    stays = [
        await _turn(sm, "a", consolidatedAt=parked.OLD),
        await _turn(sm, "a", project=None),
    ]
    await parked.park(sm, "s-a", userId="a")
    waits = await _loose_user(sm, "b", 2)
    await _turn(sm, "b", sessionId="s-newer", project=None, ts=parked.NEWER)
    await parked.settings("active-days")
    placed = _placings(monkeypatch)
    reads = _gate_reads(monkeypatch, {})

    assert await parked.sweep(sm) == 1

    assert placed == ["a", "b"]
    assert "a" not in reads and {user for user, _, _ in deletes} == {"b"}
    assert await parked.kept(sm, [*stays, waits]) == stays
    await _turn(sm, "b", 3, project=None)
    placed.clear()

    assert await parked.sweep(sm) == 1

    assert placed == ["b", "a"]


async def test_the_deadline_ends_a_sweep_between_two_users(sm, monkeypatch, stops) -> None:
    """A placing read of a user can delete nothing. So the sweep reads the time before each user."""
    for user in ("a", "b", "c"):
        await _loose_user(sm, user)
    await parked.settings()
    now = [0.0]
    fake = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(enrichment, "time", fake)
    monkeypatch.setattr(parked_expiry, "time", fake)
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
    """Each delete call of *slow* takes 30 seconds of the 60 of a sweep. Its share ends after the
    first one, and the others run. The sweep ends before *slow* is done, so *slow* goes last."""
    first = await _parked_user(sm, "slow", 1)
    backlog = [await _turn(sm, "slow", 1) for _ in range(5)]
    others = [await _parked_user(sm, "u1", 2), await _parked_user(sm, "u2", 3)]
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    now = [0.0]
    fake = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(enrichment, "time", fake)
    monkeypatch.setattr(parked_expiry, "time", fake)
    calls: list[str] = []
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        calls.append(user_id)
        now[0] += 30.0 if user_id == "slow" else 0.0
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)

    assert await parked.sweep(sm) == 3

    assert list(dict.fromkeys(calls)) == ["slow", "u1", "u2"]
    assert await parked.kept(sm, others) == []
    assert len(await parked.kept(sm, [first, *backlog])) == 5
    assert len(stops) == 1
    others = [await _turn(sm, "u1", 4), await _turn(sm, "u2", 5)]
    calls.clear()

    await parked.sweep(sm)

    assert list(dict.fromkeys(calls)) == ["u1", "u2", "slow"]
    assert await parked.kept(sm, others) == []


async def test_a_slow_user_that_is_done_does_not_go_behind_for_its_time(sm, monkeypatch) -> None:
    await _parked_user(sm, "slow", 2)
    await _parked_user(sm, "u1", 3)
    await parked.settings()
    now = [0.0]
    fake = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(enrichment, "time", fake)
    monkeypatch.setattr(parked_expiry, "time", fake)
    calls: list[str] = []
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        calls.append(user_id)
        now[0] += 15.0 if user_id == "slow" else 0.0
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)

    assert await parked.sweep(sm) == 2

    assert parked_expiry._behind["slow"] == _ts(2)


async def test_a_slow_user_goes_behind_when_the_sweep_ends_inside_its_next_share(
    sm, monkeypatch
) -> None:
    """The first share of *slow* ends at its time limit. The gate read of *u1* then takes most of
    the sweep, and the sweep ends inside the second share of *slow*."""
    await _parked_user(sm, "slow", 1)
    for _ in range(3):
        await _turn(sm, "slow", 1)
    await _parked_user(sm, "u1", 2)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    now = [0.0]
    fake = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(enrichment, "time", fake)
    monkeypatch.setattr(parked_expiry, "time", fake)
    costs = iter([15.0, 6.0])
    calls: list[str] = []
    real_delete = parked_turns.delete_parked_turns
    real_read = parked_expiry.read_expiry_scope
    reads: list[str] = []

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        calls.append(user_id)
        now[0] += next(costs, 0.0) if user_id == "slow" else 0.0
        return await real_delete(session, user_id=user_id, **kwargs)

    async def read(session, user_id: str) -> Any:
        reads.append(user_id)
        now[0] += 40.0 if user_id == "u1" and reads.count("u1") == 1 else 0.0
        return await real_read(session, user_id)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)
    monkeypatch.setattr(parked_expiry, "read_expiry_scope", read)
    assert await parked.sweep(sm) == 2
    await _turn(sm, "u1", 3)
    calls.clear()

    await parked.sweep(sm)

    assert list(dict.fromkeys(calls)) == ["u1", "slow"]


async def test_a_failed_placing_read_puts_a_user_behind_also_when_its_oldest_turn_went(
    sm, monkeypatch, warnings
) -> None:
    """The oldest turn of *broken* has a project, so it goes. The turn with no project stays, in a
    second session."""
    await _parked_user(sm, "broken", 1)
    stays = await _turn(sm, "broken", 2, sessionId="s-loose", project=None)
    await parked.park(sm, "s-loose", userId="broken")
    await _loose_user(sm, "u1", 3)
    await parked.settings()
    placed = _placings(monkeypatch, ("broken",))
    with pytest.raises(Failure):
        await parked.sweep(sm)
    assert placed == ["broken", "u1"]
    await _turn(sm, "u1", 4, project=None)
    placed.clear()

    with pytest.raises(Failure):
        await parked.sweep(sm)

    assert placed == ["u1", "broken"]
    assert await parked.kept(sm, [stays]) == [stays]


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
