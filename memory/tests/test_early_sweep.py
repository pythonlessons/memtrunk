"""A sweep that ends at its budget with work left plans an early next one (``early_sweep.py``).

The first tests give the plan the outcome of each sweep. The others run enrichment ticks on a
database, with a clock that the test moves.
"""

# ruff: noqa: F811 -- the imported fixture is requested by name

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.ingestion import (
    early_sweep,
    enrichment,
    parked_expiry,
    scope_expiry,
    sweep_line,
)
from memtrunk_memory.repositories import parked_turns, retention_skip
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import Sessionmaker
from tests.test_parked_expiry_failures import Failure

sm = coverage.sm


@pytest.fixture
def now(monkeypatch) -> list[float]:
    """A time that only the test moves, for the plan of the early sweep."""
    clock = [0.0]
    monkeypatch.setattr(early_sweep, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    return clock


def _finished(waiting: set[str], *, early: bool = True, work_left: bool = True, deleted: int = 0):
    early_sweep.started()
    early_sweep.finished(early=early, waiting=waiting, work_left=work_left, deleted=deleted)


def _planned(now: list[float]) -> bool:
    """Whether an early sweep is due 300 seconds later and not before."""
    start = now[0]
    now[0] = start + 299.0
    before = early_sweep.due()
    now[0] = start + 300.0
    after = early_sweep.due()
    now[0] = start
    assert not before
    return after


def test_an_early_sweep_is_due_after_five_minutes(now) -> None:
    _finished({"a"}, early=False)

    assert _planned(now)


def test_a_sweep_with_no_work_left_plans_none(now) -> None:
    _finished({"a"}, early=False, work_left=False, deleted=5)

    assert not _planned(now)


def test_the_early_sweeps_end_when_each_waiting_one_had_a_turn(now) -> None:
    _finished({"a", "b", "c"}, early=False)
    _finished({"b", "c"})
    assert _planned(now)

    # *b* and *c* had a turn. *a* waits again after its turn, and it does not count.
    _finished({"a"})

    assert not _planned(now)


def test_the_early_sweeps_go_on_while_rows_go(now) -> None:
    _finished(set(), early=False)

    for _ in range(3):
        _finished(set(), deleted=1)
        assert _planned(now)

    _finished(set())
    assert not _planned(now)


def test_sweeps_that_delete_nothing_and_take_nobody_do_not_repeat(now) -> None:
    _finished({"a", "b"}, early=False)

    _finished({"a", "b"})

    assert not _planned(now)


def test_a_sweep_that_raised_before_its_end_plans_none(now) -> None:
    _finished({"a"}, early=False)

    early_sweep.started()

    assert not _planned(now)


async def _backlog(sm: Sessionmaker, monkeypatch, count: int = 6) -> list[int]:
    """Expired turns for sweeps that delete two rows each."""
    ids = [await parked.turn(sm, consolidatedAt=parked.OLD) for _ in range(count)]
    await parked.settings()
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 2)
    return ids


def _ticks(monkeypatch, every: int, tick: int) -> None:
    """The next tick is number *tick* and a normal sweep runs on each *every*-th one."""
    monkeypatch.setattr(enrichment, "_sweep_every_n_ticks", lambda: every)
    monkeypatch.setattr(enrichment, "_tick_count", tick - 1)


async def test_a_tick_runs_the_early_sweep_after_five_minutes(sm, monkeypatch, now) -> None:
    ids = await _backlog(sm, monkeypatch)
    _ticks(monkeypatch, 1000, 1000)
    await enrichment.run_memory_enrichment_tick(sm)
    assert len(await parked.kept(sm, ids)) == 4
    others: list[str] = []

    async def other_sweep(*_args: Any) -> int:
        others.append("sweep")
        return 0

    monkeypatch.setattr(enrichment, "_sweep_capture_inbox", other_sweep)
    monkeypatch.setattr(enrichment, "_sweep_archive", other_sweep)

    now[0] = 299.0
    await enrichment.run_memory_enrichment_tick(sm)
    assert len(await parked.kept(sm, ids)) == 4

    now[0] = 300.0
    retention_skip._scope_starts["u", 1] = 0.0, {}
    await enrichment.run_memory_enrichment_tick(sm)

    assert len(await parked.kept(sm, ids)) == 2
    assert others == []
    assert retention_skip._scope_starts == {}


async def test_a_normal_interval_that_is_shorter_starts_no_early_sweep(
    sm, monkeypatch, now
) -> None:
    ids = await _backlog(sm, monkeypatch, 8)
    _ticks(monkeypatch, 2, 2)
    runs: list[bool] = []
    real = enrichment.run_memory_sweep

    async def sweep(sessionmaker: Any, *, early: bool = False) -> int:
        runs.append(early)
        return await real(sessionmaker, early=early)

    monkeypatch.setattr(enrichment, "run_memory_sweep", sweep)

    # Two ticks take 200 seconds, so each normal sweep comes before the early one.
    for _ in range(5):
        await enrichment.run_memory_enrichment_tick(sm)
        now[0] += 100.0

    assert runs == [False, False, False]
    assert len(await parked.kept(sm, ids)) == 2


async def test_a_normal_sweep_goes_first_on_a_tick_where_both_are_due(sm, monkeypatch, now) -> None:
    await _backlog(sm, monkeypatch)
    _ticks(monkeypatch, 1000, 1000)
    await enrichment.run_memory_enrichment_tick(sm)
    now[0] = 300.0
    _ticks(monkeypatch, 1000, 2000)
    runs: list[bool] = []

    async def sweep(_sm: Any, *, early: bool = False) -> int:
        runs.append(early)
        return 0

    monkeypatch.setattr(enrichment, "run_memory_sweep", sweep)

    await enrichment.run_memory_enrichment_tick(sm)

    assert runs == [False]


async def test_a_failing_sweep_with_nothing_left_is_not_repeated(sm, monkeypatch, now) -> None:
    await _backlog(sm, monkeypatch)

    async def fail(*_args: Any, **_kwargs: Any) -> int:
        raise Failure

    monkeypatch.setattr("memtrunk_memory.repositories.session_memory.delete_old", fail)

    with pytest.raises(Failure):
        await enrichment.run_memory_sweep(sm)

    now[0] = 301.0
    assert not early_sweep.due()


@pytest.mark.parametrize("kind", ["pairs", "parked_users"])
async def test_the_early_sweeps_go_on_while_a_waiting_one_gets_its_turn(
    sm, monkeypatch, now, kind: str
) -> None:
    """Five pairs or parked users, and no delete takes a row. A delete of a pair takes 40 seconds.
    A parked user has two deletes of 25 seconds. So one sweep takes two of the five, and the second
    early sweep takes the last one that waited."""
    for n in range(5):
        user = f"u{n}"
        if kind == "parked_users":
            await parked.switch(sm, on=False, user=user)
            await parked.turn(sm, userId=user, sessionId=f"s-{user}")
            await parked.park(sm, f"s-{user}", userId=user)
        else:
            await parked.turn(sm, userId=user, sessionId=f"s-{user}")
            await parked.turn(sm, userId=user, sessionId=f"s-{user}", ts=parked.NEWER)
    await parked.settings("active-days" if kind == "pairs" else "calendar-days")
    clock = SimpleNamespace(monotonic=lambda: now[0])
    for module in (enrichment, parked_expiry, scope_expiry, sweep_line):
        monkeypatch.setattr(module, "time", clock)

    async def slow_delete(*_args: Any, **_kwargs: Any) -> int:
        now[0] += 40.0 if kind == "pairs" else 25.0
        return 0

    if kind == "pairs":
        path = "memtrunk_memory.repositories.session_memory.delete_expired_in_scope"
        monkeypatch.setattr(path, slow_delete)
    else:
        monkeypatch.setattr(parked_turns, "delete_parked_turns", slow_delete)
    _ticks(monkeypatch, 1000, 1000)
    runs: list[bool] = []
    real = enrichment.run_memory_sweep

    async def sweep(sessionmaker: Any, *, early: bool = False) -> int:
        runs.append(early)
        return await real(sessionmaker, early=early)

    monkeypatch.setattr(enrichment, "run_memory_sweep", sweep)

    for _ in range(5):
        await enrichment.run_memory_enrichment_tick(sm)
        now[0] += 300.0

    assert runs == [False, True, True]
