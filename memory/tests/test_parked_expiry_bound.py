"""The bound of the waiting line over many random runs, with no database.

The test runs the real parked sweep and its batch loop. The reads, the gate and the deletes are
fakes, and a clock that the test moves replaces the time. A user that joins a line of N users is
taken within ceil(N / min(m, 5)) sweeps, where m is the least number of users that left the line in
one of the sweeps that it waited.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

from memtrunk_memory.ingestion import enrichment, parked_expiry, sweep_line
from memtrunk_memory.repositories import parked_turns

# How often each kind of user comes. A read or a delete of some kinds fails or is slow.
KINDS = ["healthy"] * 6 + ["delete_fails", "gate_fails", "slow_wake", "slow_delete"]
KINDS += ["placing_fails"] * 3 + ["dormant", "stuck", "heavy"]


class Failure(Exception):
    pass


class _Session:
    async def commit(self) -> None:
        pass

    async def rollback(self) -> None:
        pass

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_args: object) -> None:
        pass


@dataclass
class _Waiter:
    """A user in the line: the length of the line when it joined, the sweeps that took a user since
    then, and the least number of users that one of them took."""

    line: int
    sweeps: int = 0
    least: float = math.inf

    @property
    def bound(self) -> int:
        return math.ceil(self.line / min(self.least, 5))


class _World:
    """The users with old parked turns, and the fakes that read and delete them."""

    def __init__(self, monkeypatch) -> None:
        self.users: dict[str, dict[str, Any]] = {}
        self.now = 0.0
        self.born = 0
        self.line: dict[str, int] = {}
        real_order = parked_expiry._line.order

        def order(ranks: Any, **kwargs: Any) -> Any:
            queue = real_order(ranks, **kwargs)
            self.line = dict(parked_expiry._line.waiting)
            return queue

        clock = SimpleNamespace(monotonic=lambda: self.now)
        monkeypatch.setattr(enrichment, "time", clock)
        monkeypatch.setattr(parked_expiry, "time", clock)
        monkeypatch.setattr(sweep_line, "time", clock)
        monkeypatch.setattr(enrichment, "touch_heartbeat", lambda *_args: None)
        monkeypatch.setattr(parked_expiry.logger, "warn", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(parked_expiry, "_USER_BATCHES", 2)
        monkeypatch.setattr(parked_expiry._line, "order", order)
        monkeypatch.setattr(parked_expiry, "_wake_open", self.wake)
        monkeypatch.setattr(parked_expiry, "read_expiry_scope", self.scope)
        monkeypatch.setattr(parked_turns, "old_parked_turns", self.old_read)
        monkeypatch.setattr(parked_turns, "_old_loose", self.old_loose)
        monkeypatch.setattr(parked_turns, "delete_parked_turns", self.delete)

    def add(self, rng: random.Random) -> None:
        self.born += 1
        self.users[f"u{self.born:06d}"] = {
            "kind": rng.choice(KINDS),
            "loose": rng.random() < 0.5,
            "ts": f"2020-{rng.randint(10, 60)}",
            "loose_ts": f"2020-{rng.randint(10, 60)}",
            "rows": rng.randint(1, 6),
        }

    async def old_read(self, _sm: Any, **_kwargs: Any) -> list[parked_turns.OldTurns]:
        found = []
        for number, (user_id, user) in enumerate(self.users.items()):
            job = parked_turns.ParkedJob(number, user_id, f"s-{user_id}", None)
            if user["kind"] != "dormant":
                found.append(parked_turns.OldTurns(job, "/p", user["ts"]))
            if user["loose"]:
                found.append(parked_turns.OldTurns(job, None, user["loose_ts"], loose=True))
        return found

    async def old_loose(
        self, _sm: Any, jobs: dict[str, Any], _expires: Any, user_id: str
    ) -> list[parked_turns.OldTurns]:
        user = self.users[user_id]
        if user["kind"] == "placing_fails":
            raise Failure
        # Nothing expires in the scope of a dormant user.
        project = "/dormant" if user["kind"] == "dormant" else "/p"
        return [parked_turns.OldTurns(job, project, user["loose_ts"]) for job in jobs.values()]

    async def wake(self, _sm: Any, user_id: str, jobs: dict[Any, Any]) -> dict[str, list[str]]:
        kind = self.users[user_id]["kind"]
        if kind == "gate_fails":
            raise Failure
        self.now += 25.0 if kind == "slow_wake" else 0.0
        return {"/p": [job.sessionId for job in jobs]}

    async def scope(self, _session: Any, _user_id: str) -> Any:
        return SimpleNamespace(expires=lambda _project: True)

    async def delete(
        self, _session: Any, *, user_id: str, loose: bool, limit: int, **_kwargs: Any
    ) -> int:
        user = self.users[user_id]
        if user["kind"] == "delete_fails":
            self.now += 25.0
            raise Failure
        self.now += 25.0 if user["kind"] == "slow_delete" else 0.01
        if user["kind"] == "stuck" or loose:
            return 0
        taken = min(limit, user["rows"])
        user["rows"] -= taken
        return taken

    async def sweep(self, budget: Any, limit: int) -> None:
        errors: list[Exception] = []
        await parked_expiry.expire_parked_turns(
            _Session,
            drain=partial(enrichment._drain_batches, _Session, budget),
            lasts=budget.allows_batch,
            cutoff_of=lambda scope: None if scope[1] == "/dormant" else "2021",
            latest_cutoff_iso="2021",
            grace_cutoff_iso=None,
            archive=False,
            limit=limit,
            deadline=budget.deadline,
            errors=errors,
            normal_done=True,
        )
        assert all(isinstance(error, Failure) for error in errors)


async def test_each_user_leaves_the_line_within_the_bound(monkeypatch) -> None:
    world = _World(monkeypatch)
    checked = 0
    late: list[tuple[int, int, str, _Waiter]] = []
    for seed in range(12):
        rng = random.Random(seed)
        parked_expiry.reset_for_testing(restarted=rng.random() < 0.3)
        monkeypatch.setattr(parked_expiry._line, "random", random.Random(seed))
        world.users.clear()
        waiting: dict[str, _Waiter] = {}
        for _ in range(rng.randint(2, 30)):
            world.add(rng)
        for number in range(30):
            for user_id, user in list(world.users.items()):
                if rng.random() < 0.5:
                    user["rows"] += rng.randint(0, 40 if user["kind"] == "heavy" else 3)
                    user["ts"] = f"2020-{rng.randint(10, 60)}"
                if rng.random() < 0.02:
                    del world.users[user_id]
            if rng.random() < 0.3:
                world.add(rng)
            limit = rng.choice((1, 2))
            monkeypatch.setattr(enrichment, "_SWEEP_BATCH", limit)
            seconds = 0.0 if rng.random() < 0.1 else 60.0
            budget = enrichment._SweepBudget(rng.randint(1, 30) * limit, world.now + seconds)

            await world.sweep(budget, limit)

            took = set(world.line) - set(parked_expiry._line.waiting)
            waiting = {name: entry for name, entry in waiting.items() if name in world.line}
            for user_id in world.line:
                entry = waiting.setdefault(user_id, _Waiter(len(world.line)))
                if not took:
                    continue
                entry.sweeps += 1
                entry.least = min(entry.least, len(took))
                if entry.sweeps > entry.bound:
                    late.append((seed, number, world.users[user_id]["kind"], entry))
                if user_id in took:
                    checked += 1
                    del waiting[user_id]
    assert late == []
    # Enough takes, so that the bound was checked often.
    assert checked > 100
