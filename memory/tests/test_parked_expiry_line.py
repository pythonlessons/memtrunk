"""The users with waiting turns wait in a line, so one sweep after another serves each of them.

A user takes its number when it starts to wait, and it leaves the line when a sweep takes it. The
turns are in January 2020 and the window is 1 day, as in ``test_parked_expiry_order.py``.
"""

# ruff: noqa: F401, F811 -- the imported fixtures are requested by name

from __future__ import annotations

import random
from typing import Any

import pytest

from memtrunk_memory.ingestion import enrichment, parked_expiry
from memtrunk_memory.repositories import parked_turns
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.test_parked_expiry_failures import Failure, warnings
from tests.test_parked_expiry_order import (
    NEVER_OLD,
    SECRET,
    _clock,
    _gate_reads,
    _loose_user,
    _parked_user,
    _placings,
    _slow_placing,
    _stuck_user,
    _turn,
    deletes,
)

sm = coverage.sm


async def _sweep(sm) -> None:
    """One sweep that may raise the error of a failing user."""
    try:
        await parked.sweep(sm)
    except Failure:
        pass


async def _served_after(sm, turn_id: int, *, sweeps: int = 6) -> int:
    """The number of the sweep after which the turn is gone."""
    for number in range(1, sweeps + 1):
        await _sweep(sm)
        if not await parked.kept(sm, [turn_id]):
            return number
    raise AssertionError(f"the turn waits after {sweeps} sweeps")


def _failing_deletes(monkeypatch, broken: str, *, takes: float = 0.0, now=None) -> list[str]:
    """Each delete of a user whose name starts with *broken* fails. Return the user of each call."""
    calls: list[str] = []
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        calls.append(user_id)
        if user_id.startswith(broken):
            if now is not None:
                now[0] += takes
            raise Failure(SECRET)
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)
    return calls


async def test_a_failing_delete_leaves_the_others_their_turn_in_the_same_sweep(
    sm, monkeypatch, warnings
) -> None:
    broken = await _parked_user(sm, "broken", 1)
    healthy = [await _parked_user(sm, "u1", 2), await _parked_user(sm, "u2", 3)]
    await parked.settings()
    calls = _failing_deletes(monkeypatch, "broken")

    with pytest.raises(Failure):
        await parked.sweep(sm)

    assert list(dict.fromkeys(calls)) == ["broken", "u1", "u2"]
    assert warnings == ["[MemoryEnrichment] parked turns kept, delete failed: Failure"]
    assert await parked.kept(sm, [broken, *healthy]) == [broken]


async def test_failing_users_that_take_the_whole_sweep_do_not_take_turns_for_ever(
    sm, monkeypatch, warnings
) -> None:
    """Each failing delete takes 30 of the 60 seconds, so 2 of the 4 failing users fill a sweep.
    The healthy user waits longer than the ones that the sweep took, so the third sweep takes it."""
    for n in range(4):
        await _parked_user(sm, f"a{n}", n + 1)
    healthy = await _parked_user(sm, "h", 20)
    await parked.settings()
    _failing_deletes(monkeypatch, "a", takes=30.0, now=_clock(monkeypatch))

    assert await _served_after(sm, healthy) == 3


@pytest.mark.parametrize("where", ["gate_read", "gate_read_fails", "placing_read"])
async def test_a_read_that_takes_the_whole_sweep_does_not_take_the_next_one(
    sm, monkeypatch, warnings, where: str
) -> None:
    """The read of *slow* takes 70 seconds. *slow* left the line before it, so *u1* goes first."""
    slow_user = _loose_user if where == "placing_read" else _parked_user
    await slow_user(sm, "slow", 1)
    healthy = await _parked_user(sm, "u1", 2)
    await parked.settings()
    now = _clock(monkeypatch)
    if where == "placing_read":
        _slow_placing(monkeypatch, now, {"slow": 70.0})
    else:
        real = parked_expiry.read_expiry_scope

        async def read(session, user_id: str) -> Any:
            if user_id == "slow":
                now[0] += 70.0
                if where == "gate_read_fails":
                    raise Failure(SECRET)
            return await real(session, user_id)

        monkeypatch.setattr(parked_expiry, "read_expiry_scope", read)

    assert await _served_after(sm, healthy) == 2


async def test_a_user_that_the_sweep_did_not_reach_keeps_its_place(sm, monkeypatch) -> None:
    """One batch for each sweep. *a* gets an older turn again after each one, and still waits
    behind the users of the first sweep."""
    await _parked_user(sm, "a", 2)
    b, c = await _parked_user(sm, "b", 3), await _parked_user(sm, "c", 4)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    await parked.sweep(sm)
    await _turn(sm, "a", 1)
    await parked.sweep(sm)
    assert await parked.kept(sm, [b, c]) == [c]
    await _turn(sm, "a", 1)

    await parked.sweep(sm)

    assert await parked.kept(sm, [c]) == []


@pytest.mark.parametrize("read", ["left_out_b", "complete"])
async def test_a_user_leaves_the_line_only_when_the_first_read_is_complete(
    sm, monkeypatch, read: str
) -> None:
    """The second sweep does not see *b*. With a failed first read it keeps its number. Else it is
    not due any more, and it starts to wait again."""
    await _parked_user(sm, "a", 1)
    waits = await _parked_user(sm, "b", 3)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    await parked.sweep(sm)
    real = parked_turns.old_parked_turns

    async def without_b(*args: Any, failures: list[Exception], **kwargs: Any) -> Any:
        if read == "left_out_b":
            failures.append(Failure(SECRET))
        found = await real(*args, failures=failures, **kwargs)
        return [turns for turns in found if turns.job.userId != "b"]

    monkeypatch.setattr(parked_turns, "old_parked_turns", without_b)
    await _turn(sm, "a", 2)
    await _sweep(sm)
    monkeypatch.setattr(parked_turns, "old_parked_turns", real)
    await _turn(sm, "a", 2)

    await parked.sweep(sm)

    assert await parked.kept(sm, [waits]) == ([] if read == "left_out_b" else [waits])


async def test_the_line_holds_no_user_when_nothing_can_expire(sm, monkeypatch) -> None:
    await _parked_user(sm, "a", 1)
    await _parked_user(sm, "b", 2)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    await parked.sweep(sm)
    assert set(parked_expiry._line.waiting) == {"b"}
    monkeypatch.undo()
    # No scope has two active days, so no scope has a cutoff.
    await parked.settings("active-days")

    await parked.sweep(sm)

    assert parked_expiry._line.waiting == {}


@pytest.mark.parametrize("broken_count", [5, 9, 10])
async def test_failing_placing_reads_do_not_stop_the_others(
    sm, monkeypatch, warnings, broken_count: int
) -> None:
    """5 failures in a row end the placing reads of a sweep. The users that they left out keep
    their place, so the failing users do not stop them for ever."""
    broken = tuple(f"b{n:02d}" for n in range(broken_count))
    for day, user in enumerate(broken, 1):
        await _loose_user(sm, user, day)
    healthy = [await _loose_user(sm, f"h{n}", 20 + n) for n in range(3)]
    await parked.settings()
    _placings(monkeypatch, broken)

    assert await _served_after(sm, healthy[-1]) <= 3

    assert await parked.kept(sm, healthy) == []


async def test_a_user_with_turns_of_a_project_does_not_start_the_count_again(
    sm, monkeypatch, warnings
) -> None:
    """*u1* has no turn with no project, so no read runs for it. The two failures around it are two
    in a row, and they end the reads."""
    await _loose_user(sm, "b1", 1)
    await _parked_user(sm, "u1", 2)
    await _loose_user(sm, "b2", 3)
    waits = await _loose_user(sm, "u2", 4)
    await parked.settings()
    monkeypatch.setattr(parked_turns, "_FAILURES_IN_A_ROW", 2)
    placed = _placings(monkeypatch, ("b1", "b2"))

    with pytest.raises(Failure):
        await parked.sweep(sm)

    assert placed == ["b1", "b2"]
    assert await parked.kept(sm, [waits]) == [waits]


async def test_one_line_for_each_user_and_sweep_when_two_of_its_reads_fail(
    sm, monkeypatch, warnings
) -> None:
    """The placing read of *broken* fails, and then the delete of its project."""
    await _parked_user(sm, "broken", 1)
    await _turn(sm, "broken", 2, sessionId="s-loose", project=None)
    await parked.park(sm, "s-loose", userId="broken")
    await parked.settings()
    _placings(monkeypatch, ("broken",))
    calls = _failing_deletes(monkeypatch, "broken")

    for _ in range(2):
        warnings.clear()
        with pytest.raises(Failure):
            await parked.sweep(sm)

        assert warnings == ["[MemoryEnrichment] parked turns kept, read failed: Failure"]
    assert calls == ["broken", "broken"]


@pytest.mark.parametrize("count", [3, 6])
async def test_dormant_users_do_not_hold_back_an_active_user(sm, monkeypatch, count: int) -> None:
    """active-days. Each dormant user has an old turn with no project and one active day, so
    nothing of it is due. Its placing read takes 40 of the 60 seconds."""
    stays = []
    for n in range(count):
        user = f"d{n}"
        await parked.switch(sm, on=False, user=user)
        stays.append(await _turn(sm, user, n + 1, project=None))
        await parked.park(sm, f"s-{user}", userId=user)
    active = await _loose_user(sm, "h", 20)
    await _turn(sm, "h", sessionId="s-newer", project=None, ts=parked.NEWER)
    await parked.settings("active-days")
    _slow_placing(monkeypatch, _clock(monkeypatch), {f"d{n}": 40.0 for n in range(count)})

    assert await _served_after(sm, active) == count // 2 + 1

    assert await parked.kept(sm, stays) == stays


async def test_with_a_restart_before_each_sweep_each_user_still_has_a_chance(
    sm, monkeypatch, deletes
) -> None:
    """One user for each sweep, and each user has an old turn again before each sweep. The order of
    the first sweep of a process is random, so no user keeps the only place."""
    users = [f"u{n}" for n in range(5)]
    for day, user in enumerate(users, 1):
        await _parked_user(sm, user, day)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    monkeypatch.setattr(parked_expiry._line, "random", random.Random(7))
    served: list[str] = []

    for number in range(30):
        parked_expiry.reset_for_testing(restarted=True)
        deletes.clear()
        await parked.sweep(sm)
        served += [user for user, _, rows in deletes if rows]
        await _turn(sm, served[-1], users.index(served[-1]) + 1)

    assert len(served) == 30
    assert set(served) == set(users)


async def test_only_the_first_sweep_of_a_process_orders_the_line_at_random(sm, monkeypatch) -> None:
    """The first read of the process finds no due user. The sweep after it is the first one that
    orders a line, and the next one takes the oldest turn first again."""
    await parked.settings()
    parked_expiry.reset_for_testing(restarted=True)
    await parked.sweep(sm)
    assert parked_expiry._line.restarted
    old = [await _parked_user(sm, f"u{n}", n + 1) for n in range(6)]
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    # The smallest of the first 6 numbers of this seed is the fourth one, so *u3* goes first.
    monkeypatch.setattr(parked_expiry._line, "random", random.Random(0))

    await parked.sweep(sm)

    assert await parked.kept(sm, old) == old[:3] + old[4:]
    assert not parked_expiry._line.restarted

    await parked.sweep(sm)

    assert await parked.kept(sm, old) == old[1:3] + old[4:]


async def test_a_first_sweep_with_no_time_leaves_the_random_order_to_the_next_one(
    sm, monkeypatch
) -> None:
    """The time of the first sweep ends in its first read, so it takes no user."""
    old = [await _parked_user(sm, f"u{n}", n + 1) for n in range(6)]
    await parked.settings()
    parked_expiry.reset_for_testing(restarted=True)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 1)
    now = _clock(monkeypatch)
    real = parked_turns.old_parked_turns

    async def read_slowly(*args: Any, **kwargs: Any) -> Any:
        found = await real(*args, **kwargs)
        now[0] += 100.0
        return found

    with monkeypatch.context() as patch:
        patch.setattr(parked_turns, "old_parked_turns", read_slowly)
        assert await parked.sweep(sm) == 0
    assert await parked.kept(sm, old) == old
    # The smallest of the first 6 numbers of this seed is the fourth one, so *u3* goes first.
    monkeypatch.setattr(parked_expiry._line, "random", random.Random(0))

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, old) == old[:3] + old[4:]


async def test_a_user_with_unplaced_turns_and_new_turns_still_gets_them_placed(
    sm, monkeypatch, warnings
) -> None:
    """Ten users with failing placing reads hold older turns. *k* has a turn with no project, and a
    new turn of a project before each sweep. So the sweep deletes for *k* also when the placing
    reads have ended, and *k* still keeps its place. The third sweep places its turn."""
    broken = tuple(f"b{n:02d}" for n in range(10))
    for day, user in enumerate(broken, 1):
        await _loose_user(sm, user, day)
    loose = await _loose_user(sm, "k", 15)
    await parked.park(sm, "s-kp", userId="k")
    await parked.settings()
    _placings(monkeypatch, broken)
    waits = []

    for _ in range(3):
        await _turn(sm, "k", 16, sessionId="s-kp")
        await _sweep(sm)
        waits.append(bool(await parked.kept(sm, [loose])))

    assert waits == [True, True, False]


@pytest.mark.parametrize("seed", range(3))
async def test_each_user_is_taken_within_the_bound_of_the_line(
    sm, monkeypatch, warnings, seed: int
) -> None:
    """15 users in active-days mode: healthy ones, and ones whose delete fails, whose gate read is
    slow, whose oldest turn must stay, or that have nothing due after the placing read. A random
    part gets new old turns before each sweep. The healthy users do not hold the oldest turns.

    A sweep has a budget of 6 rows and 60 seconds. A turn takes at most 2 rows. A slow gate read
    and a failing delete take 25 seconds each. So each sweep takes at least m = 3 users. The line
    has at most N = 15 users. So a user in the line is taken within ceil(15 / 3) = 5 sweeps."""
    rng = random.Random(seed)
    kinds = ["healthy"] * 5 + ["failing"] * 3 + ["slow"] * 3 + ["stuck"] * 2 + ["dormant"] * 2
    rng.shuffle(kinds)
    users = {f"u{n:02d}": kind for n, kind in enumerate(kinds)}
    for user, kind in users.items():
        day = rng.randint(5, 9) if kind == "healthy" else rng.randint(1, 4)
        if kind == "dormant":
            await parked.switch(sm, on=False, user=user)
            await _turn(sm, user, day, consolidatedAt=parked.OLD)
            await _turn(sm, user, day, project=None)
            await parked.park(sm, f"s-{user}", userId=user)
            continue
        if kind == "stuck":
            await _stuck_user(sm, user)
        else:
            await _parked_user(sm, user, day)
        # A newer active day, so that the older days of the project are due.
        await _turn(sm, user, sessionId=f"s-newer-{user}", ts=parked.NEWER)
    await parked.settings("active-days")
    monkeypatch.setattr(parked_expiry, "_USER_BATCHES", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 6)
    now = _clock(monkeypatch)
    real_wake = parked_expiry._wake_open

    async def wake(sessionmaker: Any, user_id: str, jobs: Any) -> Any:
        now[0] += 25.0 if users[user_id] == "slow" else 0.0
        return await real_wake(sessionmaker, user_id, jobs)

    monkeypatch.setattr(parked_expiry, "_wake_open", wake)
    real_delete = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        if users[user_id] == "failing":
            now[0] += 25.0
            raise Failure(SECRET)
        return await real_delete(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)
    # A user that the sweep took and whose delete steps it ran.
    taken: list[str] = []
    real_expire = parked_expiry._expire_of_user

    async def expire(work: Any, *args: Any) -> Any:
        taken.append(work.user_id)
        return await real_expire(work, *args)

    monkeypatch.setattr(parked_expiry, "_expire_of_user", expire)
    waited: dict[str, int] = {}

    for number in range(1, 12):
        for user in rng.sample(sorted(users), 6):
            if users[user] != "dormant":
                await _turn(sm, user, 10 + number)
        in_line = set(parked_expiry._line.waiting)
        taken.clear()
        await _sweep(sm)
        assert len(set(taken)) >= 3
        in_line |= set(parked_expiry._line.waiting) | set(taken)
        for user in in_line:
            waited[user] = 0 if user in taken else waited.get(user, 0) + 1
            assert waited[user] < 5, (user, users[user], number)
        for user in set(waited) - in_line:
            del waited[user]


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


async def test_a_user_whose_placed_turns_are_not_due_deletes_nothing(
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
    reads = _gate_reads(monkeypatch)

    assert await parked.sweep(sm) == 1

    assert placed == ["a", "b"]
    assert "a" not in reads and {user for user, _, _ in deletes} == {"b"}
    assert await parked.kept(sm, [*stays, waits]) == stays
