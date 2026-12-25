"""The pairs of user and project wait in a line in the normal expiry, so each one gets a turn.

The first tests run the real loop over the pairs and its batch loop, with fake deletes and a clock
that the test moves. The others run a whole sweep on a database.
"""

# ruff: noqa: F401, F811 -- the imported fixtures is requested by name

from __future__ import annotations

import importlib.util
import math
import random
import sys
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import delete

from memtrunk_memory.ingestion import enrichment, parked_expiry, scope_expiry, sweep_line
from memtrunk_memory.repositories import parked_turns, principals
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    MemoryPrincipalProject,
    SessionMemory,
)
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import USER, Sessionmaker
from tests.test_parked_expiry_failures import Failure, warnings

sm = coverage.sm


class _Session:
    async def commit(self) -> None:
        pass

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_args: object) -> None:
        pass


class _World:
    """Each user has one pair with *rows* expired rows. A batch holds one row, so a pair with n
    rows takes n batches and one more that finds nothing."""

    def __init__(self, monkeypatch, rows: dict[str, int]) -> None:
        self.rows = rows
        self.now = 0.0
        self.calls: list[str] = []
        self.failing: set[str] = set()
        self.seconds: dict[str, float] = {}
        clock = SimpleNamespace(monotonic=lambda: self.now)
        for module in (enrichment, scope_expiry, sweep_line):
            monkeypatch.setattr(module, "time", clock)
        monkeypatch.setattr(enrichment, "touch_heartbeat", lambda *_args: None)
        monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
        monkeypatch.setattr(scope_expiry.logger, "warn", lambda *_args, **_kwargs: None)

    async def delete(self, _session: Any, *, user_id: str, **_scope: Any) -> int:
        self.calls.append(user_id)
        self.now += self.seconds.get(user_id, 0.0)
        if user_id in self.failing:
            raise Failure
        taken = min(1, self.rows[user_id])
        self.rows[user_id] -= taken
        return taken

    def normal(self, errors: list[Exception]) -> scope_expiry.NormalExpiry:
        cutoffs = [(user_id, "/p", "2021") for user_id in self.rows]
        return scope_expiry.of_pairs(cutoffs, self.delete, errors)

    async def sweep(self, rows: int = 100, seconds: float = 60.0) -> tuple[list[str], list]:
        """The user of each batch and the errors of one sweep with this budget."""
        self.calls = []
        errors: list[Exception] = []
        budget = enrichment._SweepBudget(rows, self.now + seconds)
        drain = partial(enrichment._drain_batches, _Session, budget)
        await self.normal(errors).run(drain, budget.allows_batch, 1)
        return self.calls, errors


def _taken(calls: list[str]) -> list[str]:
    return list(dict.fromkeys(calls))


async def test_more_pairs_than_one_sweep_takes_are_served_in_turn(monkeypatch) -> None:
    """Ten pairs with a new row before each sweep, and a budget of three rows."""
    users = [f"u{n}" for n in range(10)]
    world = _World(monkeypatch, dict.fromkeys(users, 0))
    served = []

    for _ in range(4):
        world.rows.update(dict.fromkeys(users, 1))
        calls, _errors = await world.sweep(rows=3)
        served.append(_taken(calls))

    assert served == [users[:3], users[3:6], users[6:9], [users[9], *users[:2]]]


async def test_a_failing_pair_does_not_stop_the_others(monkeypatch) -> None:
    world = _World(monkeypatch, {"a": 1, "b": 1, "c": 1})
    world.failing = {"a"}

    calls, errors = await world.sweep()

    assert calls == ["a", "b", "b", "c", "c"]
    assert [type(error) for error in errors] == [Failure]
    assert world.rows == {"a": 1, "b": 0, "c": 0}


async def test_five_failed_pairs_in_a_row_end_the_pairs(monkeypatch) -> None:
    """A pair that works starts the count again. The pairs that a sweep did not take go first in
    the next one."""
    failing = [f"f{n}" for n in range(7)]
    world = _World(monkeypatch, dict.fromkeys([*failing, "z"], 1))
    world.failing = set(failing)

    first, errors = await world.sweep()
    second, _errors = await world.sweep()

    assert (first, len(errors)) == (failing[:5], 5)
    assert second == ["f5", "f6", "z", "z", *failing[:5]]


async def test_the_ended_pairs_stay_ended_in_a_later_step_of_the_sweep(monkeypatch) -> None:
    world = _World(monkeypatch, {f"f{n}": 1 for n in range(9)})
    world.failing = set(world.rows)
    errors: list[Exception] = []
    normal = world.normal(errors)
    budget = enrichment._SweepBudget(100, 60.0)
    drain = partial(enrichment._drain_batches, _Session, budget)

    for _ in range(2):
        assert await normal.run(drain, budget.allows_batch, 1)

    assert len(world.calls) == 5
    assert not normal.done


async def test_one_failed_pair_with_no_other_item_is_not_done(monkeypatch) -> None:
    world = _World(monkeypatch, {"a": 1})
    world.failing = {"a"}
    normal = world.normal([])
    budget = enrichment._SweepBudget(100, 60.0)

    assert await normal.run(
        partial(enrichment._drain_batches, _Session, budget), budget.allows_batch, 1
    )

    assert not normal.done


def test_a_new_line_orders_at_random_until_it_gives_a_turn() -> None:
    line = sweep_line.SweepLine[str]()
    line.random = random.Random(0)
    ranks = {f"u{n}": n for n in range(6)}

    first = list(line.order(ranks))
    line.take(first[0])
    second = list(line.order(ranks))

    assert first != sorted(ranks)
    assert second == [*sorted(set(ranks) - {first[0]}), first[0]]


@pytest.mark.parametrize("module", [parked_expiry, scope_expiry], ids=["users", "pairs"])
def test_the_line_of_a_new_process_orders_at_random(module: Any, monkeypatch) -> None:
    """``conftest.py`` resets the lines of the imported modules. So this loads the module again,
    and its line is as a new process has it."""
    name = f"{module.__name__}_as_new"
    spec = importlib.util.spec_from_file_location(name, module.__file__)
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, fresh)

    spec.loader.exec_module(fresh)

    assert fresh._line is not module._line
    assert fresh._line.restarted


async def test_a_slow_pair_ends_its_turn_after_its_time(monkeypatch) -> None:
    """Each batch of *a* takes 15 seconds, more than the time of a turn. So *b* runs after the
    first batch of *a*."""
    world = _World(monkeypatch, {"a": 5, "b": 1})
    world.seconds = {"a": 15.0}

    calls, _errors = await world.sweep(seconds=100.0)

    assert calls == ["a", "b", "b", "a", "a", "a", "a", "a"]


async def test_a_pair_with_a_large_backlog_goes_to_the_end_of_the_list(monkeypatch) -> None:
    world = _World(monkeypatch, {"big": 25, "c": 1})

    calls, _errors = await world.sweep()

    assert calls == ["big"] * 10 + ["c"] * 2 + ["big"] * 16


async def test_a_taken_pair_runs_its_first_batch_when_the_time_ends_between(monkeypatch) -> None:
    world = _World(monkeypatch, {"a": 3, "b": 3})
    budget = enrichment._SweepBudget(100, world.now - 1)
    answers = iter([True])

    await world.normal([]).run(
        partial(enrichment._drain_batches, _Session, budget), lambda: next(answers, False), 1
    )

    assert world.calls == ["a"]
    assert scope_expiry.waiting() == {("b", "/p")}


@pytest.mark.parametrize(("seconds", "deleted"), [(0.0, 100), (1.0, 60)], ids=["rows", "time"])
async def test_with_no_parked_work_one_pair_gets_the_whole_budget(
    monkeypatch, seconds: float, deleted: int
) -> None:
    """The budget is 100 rows and 60 seconds, and the first step gets half of each."""
    world = _World(monkeypatch, {"big": 1000})
    world.seconds = {"big": seconds}
    budget = enrichment._SweepBudget(100, 60.0)

    async def no_parked(**_kwargs: Any) -> tuple[int, bool]:
        return 0, True

    found = await scope_expiry.in_steps(
        world.normal([]),
        partial(enrichment._drain_batches, _Session),
        budget,
        half=enrichment._SweepBudget(50, 30.0),
        parked=no_parked,
        limit=1,
    )

    assert found == (deleted, False)


async def test_a_pair_leaves_the_line_when_no_cutoff_read_returns_it(monkeypatch) -> None:
    world = _World(monkeypatch, {"a": 1, "b": 1, "c": 1})
    await world.sweep(rows=1)
    assert scope_expiry.waiting() == {("b", "/p"), ("c", "/p")}
    del world.rows["c"]

    world.normal([])

    assert scope_expiry.waiting() == {("a", "/p"), ("b", "/p")}

    scope_expiry.of_one_statement(partial(world.delete, user_id="a"), [])

    assert scope_expiry.waiting() == set()


@dataclass
class _Waiter:
    """A pair in the line: the length of the line when it joined, the sweeps that took a pair since
    then, and the least number of pairs that one of them took."""

    line: int
    sweeps: int = 0
    least: float = math.inf


async def test_each_pair_leaves_the_line_within_the_bound(monkeypatch) -> None:
    world = _World(monkeypatch, {})
    line: dict[Any, int] = {}
    real_order = scope_expiry._line.order

    def order(ranks: Any, **kwargs: Any) -> Any:
        queue = real_order(ranks, **kwargs)
        line.clear()
        line.update(scope_expiry._line.waiting)
        return queue

    monkeypatch.setattr(scope_expiry._line, "order", order)
    checked = born = 0
    late = []
    for seed in range(12):
        rng = random.Random(seed)
        scope_expiry.reset_for_testing(restarted=rng.random() < 0.3)
        monkeypatch.setattr(scope_expiry._line, "random", random.Random(seed))
        world.rows.clear()
        world.failing.clear()
        world.seconds.clear()
        waiting: dict[Any, _Waiter] = {}
        for number in range(30):
            for _ in range(rng.randint(0, 2) if number else rng.randint(2, 30)):
                born += 1
                user = f"u{born:05d}"
                world.rows[user] = 0
                kind = rng.choice(("healthy",) * 6 + ("failing", "slow", "heavy"))
                if kind == "failing":
                    world.failing.add(user)
                world.seconds[user] = 25.0 if kind == "slow" else 0.0
            for user in list(world.rows):
                if rng.random() < 0.5:
                    world.rows[user] += rng.randint(0, 3 if rng.random() < 0.9 else 40)
                if rng.random() < 0.02:
                    del world.rows[user]

            await world.sweep(rows=rng.randint(1, 30), seconds=0.0 if rng.random() < 0.1 else 60.0)

            took = set(line) - scope_expiry.waiting()
            waiting = {pair: entry for pair, entry in waiting.items() if pair in line}
            for pair in line:
                entry = waiting.setdefault(pair, _Waiter(len(line)))
                if not took:
                    continue
                entry.sweeps += 1
                entry.least = min(entry.least, len(took))
                if entry.sweeps > math.ceil(entry.line / entry.least):
                    late.append((seed, number, pair, entry))
                if pair in took:
                    checked += 1
                    del waiting[pair]
    assert late == []
    # Enough takes, so that the bound was checked often.
    assert checked > 100


async def _withheld(sm: Sessionmaker, user: str, count: int) -> list[int]:
    """Old turns of one project that no digest reads, so the normal expiry deletes them also with
    consolidation on. A newer day makes them due in active-days mode."""
    fields = {"userId": user, "sessionId": f"s-{user}"}
    ids = [await parked.turn(sm, consolidatedAt=parked.OLD, **fields) for _ in range(count)]
    await parked.turn(sm, userId=user, sessionId=f"s-{user}-newer", ts=parked.NEWER)
    return ids


@pytest.mark.parametrize("mode", parked.MODES)
async def test_the_parked_turns_get_a_part_behind_a_normal_part_that_never_ends(
    sm, monkeypatch, mode: str
) -> None:
    await parked.switch(sm, on=False, user="p")
    waits = await parked.turn(sm, userId="p", sessionId="s-p")
    await parked.park(sm, "s-p", userId="p")
    await parked.turn(sm, userId="p", sessionId="s-p-newer", ts=parked.NEWER)
    backlog = await _withheld(sm, "b", 20)
    await parked.settings(mode)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 4)

    assert await parked.sweep(sm) == 4

    assert await parked.kept(sm, [waits]) == []
    assert len(await parked.kept(sm, backlog)) == 17


@pytest.mark.parametrize("mode", parked.MODES)
async def test_with_no_parked_turn_the_normal_expiry_gets_all_batches(
    sm, monkeypatch, mode: str
) -> None:
    backlog = await _withheld(sm, "b", 30)
    await parked.settings(mode)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 12)

    assert await parked.sweep(sm) == 12

    assert len(await parked.kept(sm, backlog)) == 18


async def test_the_sweep_raises_the_error_of_a_pair_after_the_parked_turns(sm, monkeypatch) -> None:
    await parked.switch(sm, on=False, user="p")
    waits = await parked.turn(sm, userId="p", sessionId="s-p")
    await parked.park(sm, "s-p", userId="p")
    await _withheld(sm, "b", 2)
    await parked.settings()

    async def fail(*_args: Any, **_kwargs: Any) -> int:
        raise Failure

    monkeypatch.setattr("memtrunk_memory.repositories.session_memory.delete_old", fail)

    with pytest.raises(Failure):
        await parked.sweep(sm)

    assert await parked.kept(sm, [waits]) == []


async def _placed_turns_left(sm: Sessionmaker, closed: str) -> list[str]:
    """Sweep a parked session until nothing goes. It holds a turn of project A, then a turn of
    project B that no digest reads, then a turn with no project. Return the names of the turns that
    stay."""
    async with sm() as session, session.begin():
        for model in (ConsolidationJob, SessionMemory, MemoryPrincipalProject):
            await session.execute(delete(model))
    scope_expiry.reset_for_testing()
    parked_expiry.reset_for_testing()
    # This backlog goes first, because its user is first by name.
    await _withheld(sm, "aaa", 5)
    for name in ("A", "B"):
        await parked.switch(sm, on=name != closed, project=f"/w/{name}")
    days = [f"2020-01-0{day}T00:00:00.000Z" for day in (1, 2, 3)]
    turns = {
        "of A": await parked.turn(sm, project="/w/A", ts=days[0]),
        "of B": await parked.turn(sm, project="/w/B", ts=days[1], consolidatedAt=parked.OLD),
        "loose": await parked.turn(sm, project=None, ts=days[2]),
    }
    await parked.park(sm)
    for name in ("A", "B"):
        await parked.turn(sm, project=f"/w/{name}", sessionId=f"s-{name}", ts=parked.NEWER)
    await parked.settings("active-days")
    idle = 0
    for _ in range(40):
        idle = 0 if await parked.sweep(sm) else idle + 1
        if idle == 3:
            break
    assert idle == 3
    kept = await parked.kept(sm, list(turns.values()))
    return [name for name, turn_id in turns.items() if turn_id in kept]


@pytest.mark.parametrize(("closed", "left"), [("B", ["of A", "loose"]), ("A", [])])
async def test_the_same_turns_go_with_a_small_and_the_default_budget(
    sm, monkeypatch, closed: str, left: list[str]
) -> None:
    """The turn of B places the turn with no project until the normal expiry deletes it. With the
    small budget the parked turns run before that, and they must not take the session then."""
    assert await _placed_turns_left(sm, closed) == left
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 2)

    assert await _placed_turns_left(sm, closed) == left


async def test_each_delete_of_parked_turns_locks_the_mirror_rows_first(sm, monkeypatch) -> None:
    await parked.switch(sm, on=False)
    await parked.turn(sm)
    await parked.turn(sm, project=None)
    await parked.park(sm)
    await parked.settings()
    locked: list[Any] = []
    deleting: list[Any] = []
    real_lock, real_delete = principals.lock_gate_rows, parked_turns.delete_parked_turns

    async def lock(session: Any, user_id: str) -> None:
        locked.append(session)
        await real_lock(session, user_id)

    async def delete_step(session: Any, **kwargs: Any) -> int:
        deleting.append(session)
        assert session in locked, "a delete with no lock of the switches"
        return await real_delete(session, **kwargs)

    monkeypatch.setattr(principals, "lock_gate_rows", lock)
    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete_step)

    assert await parked.sweep(sm) == 2

    assert len(deleting) == 2 and len(set(deleting)) == 2


@pytest.mark.parametrize("fails_on", [1, 2], ids=["wake_step", "delete_transaction"])
@pytest.mark.parametrize("name", ["get_gate_inputs", "get_deep_memory_switches"])
async def test_a_failed_read_of_the_switches_deletes_nothing(
    sm, monkeypatch, name: str, fails_on: int
) -> None:
    await parked.switch(sm, on=False)
    ids = [await parked.turn(sm)]
    await parked.park(sm)
    await parked.settings()
    real = getattr(principals, name)
    reads: list[str] = []

    async def read(*args: Any) -> Any:
        reads.append(USER)
        if len(reads) == fails_on:
            raise Failure
        return await real(*args)

    monkeypatch.setattr(principals, name, read)

    assert await parked.sweep(sm) == 0

    assert len(reads) == fails_on
    assert await parked.kept(sm, ids) == ids


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_large_parked_backlog_leaves_the_normal_expiry_its_part(
    sm, monkeypatch, mode: str
) -> None:
    await parked.switch(sm, on=False, user="p")
    waiting = [await parked.turn(sm, userId="p", sessionId="s-p") for _ in range(20)]
    await parked.park(sm, "s-p", userId="p")
    await parked.turn(sm, userId="p", sessionId="s-p-newer", ts=parked.NEWER)
    backlog = await _withheld(sm, "b", 20)
    await parked.settings(mode)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 4)

    assert await parked.sweep(sm) == 4

    assert len(await parked.kept(sm, backlog)) == 18
    assert len(await parked.kept(sm, waiting)) == 18


async def test_a_session_whose_normal_delete_failed_waits_for_a_later_sweep(
    sm, monkeypatch
) -> None:
    """The turn of B places the turn with no project. Its delete fails, and it is the only item of
    the normal expiry. So the parked turns must not take the session in this sweep."""
    await parked.switch(sm, on=False, project="/w/B")
    ids = [
        await parked.turn(sm, project="/w/B", consolidatedAt=parked.OLD),
        await parked.turn(sm, project=None, ts="2020-01-02T00:00:00.000Z"),
    ]
    await parked.park(sm)
    await parked.settings()

    async def fail(*_args: Any, **_kwargs: Any) -> int:
        raise Failure

    with monkeypatch.context() as patch:
        patch.setattr("memtrunk_memory.repositories.session_memory.delete_old", fail)
        with pytest.raises(Failure):
            await parked.sweep(sm)
    assert await parked.kept(sm, ids) == ids

    assert await parked.sweep(sm) == 2


async def test_a_failed_read_of_the_unfinished_sessions_fails_the_sweep(
    sm, monkeypatch, warnings
) -> None:
    """The normal expiry has turns left, so the parked turns ask for them. The read of *a* fails."""
    users = {}
    for user in ("a", "b"):
        await parked.switch(sm, on=False, user=user)
        users[user] = await parked.turn(sm, userId=user, sessionId=f"s-{user}")
        await parked.park(sm, f"s-{user}", userId=user)
    await _withheld(sm, "w", 20)
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 4)
    real = parked_turns.left_to_the_normal_expiry

    async def read(session: Any, *, user_id: str, **kwargs: Any) -> Any:
        if user_id == "a":
            raise Failure
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "left_to_the_normal_expiry", read)

    with pytest.raises(Failure):
        await parked.sweep(sm)

    assert warnings == ["[MemoryEnrichment] parked turns kept, read failed: Failure"]
    assert await parked.kept(sm, list(users.values())) == [users["a"]]
