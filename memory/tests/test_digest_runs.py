"""One digest run reads a bounded number of chunks, and the next run takes the rest.

Each test runs the real worker on its own SQLite file with a scripted LLM summarizer. A chunk holds
2 turns, so ``consolidationMaxChunksPerRun`` chunks hold twice as many turns.
"""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation, digest_batch, summarizer
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared.models import MemoryPrincipalProject, SessionMemory
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import ERASED, KEPT, PROJECT, USER, add_row, allow_deep, erase
from tests.erase_race_support import Sessionmaker, install

ChunkModel, _digests, _job = coverage.ChunkModel, coverage._digests, coverage._job
_numbers, _seed, _tick, _unread = (
    coverage._numbers,
    coverage._seed,
    coverage._tick,
    coverage._unread,
)
sm = coverage.sm
OTHER = "other-user"
THIRTY_CHUNKS = range(60)


async def _ids(sm: Sessionmaker, numbers: range = THIRTY_CHUNKS) -> dict[int, int]:
    """Idle working turns of one session, one for each number, in their order."""
    await allow_deep(sm)
    return {
        n: await add_row(
            sm,
            role="user",
            tier="working",
            ts=f"2020-01-01T{n // 60:02d}:{n % 60:02d}:00.000Z",
            content=f"The user wrote turn{n} about the billing service.",
        )
        for n in numbers
    }


async def _sources(sm: Sessionmaker) -> list[int]:
    return [source for digest in await _digests(sm) for source in digest.sourceIds or []]


async def test_a_long_session_takes_three_runs_and_each_turn_is_a_source_once(
    sm, monkeypatch
) -> None:
    ids = await _ids(sm)
    model = ChunkModel()
    install(monkeypatch, model, "digest")
    estimated: list[int] = []
    real_estimate = consolidation._estimate_digest_cost_usd

    def estimate(turns: list[dict[str, Any]], *, chunks: int) -> float:
        estimated.append(chunks)
        return real_estimate(turns, chunks=chunks)

    monkeypatch.setattr(consolidation, "_estimate_digest_cost_usd", estimate)

    states = []
    for _ in range(3):
        assert await _tick(sm) == 1
        job = await _job(sm)
        states.append((job.status, job.attempts, job.lastDeferReason, len(model.calls)))
    assert await _tick(sm) == 0

    assert states == [("pending", 0, None, 12), ("pending", 0, None, 24), ("done", 0, None, 30)]
    assert estimated == [12, 12, 6]
    assert [len(digest.sourceIds) for digest in await _digests(sm)] == [24, 24, 12]
    assert await _sources(sm) == list(ids.values())
    assert await _unread(sm, ids) == []


async def test_a_bound_of_zero_digests_the_session_in_one_run(sm, monkeypatch) -> None:
    ids = await _ids(sm)
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 0})
    model = ChunkModel()
    install(monkeypatch, model, "digest")

    assert await _tick(sm) == 1

    assert (await _job(sm)).status == "done"
    (digest,) = await _digests(sm)
    assert digest.sourceIds == list(ids.values())
    assert len(model.calls) == 30


async def test_another_user_gets_a_run_before_the_rest_of_a_long_session(sm, monkeypatch) -> None:
    await _ids(sm)
    await allow_deep(sm, OTHER)
    await add_row(
        sm,
        userId=OTHER,
        sessionId=KEPT,
        role="user",
        tier="working",
        ts="2020-06-01T00:00:00.000Z",
        content="The user wrote turn99 about the billing service.",
    )
    await api.set_memory_settings({"consolidationBatchSize": 1})
    install(monkeypatch, ChunkModel(), "digest")
    served = []

    for _ in range(3):
        await consolidation.consolidate_working_to_episodic(sm)
        async with sm() as session:
            served.append(
                sorted(
                    await session.scalars(
                        select(SessionMemory.userId).where(SessionMemory.role == "summary")
                    )
                )
            )
        await asyncio.sleep(0.01)

    assert served == [[USER], [USER, OTHER], [USER, USER, OTHER]]


async def test_a_run_that_stops_in_the_middle_loses_no_turn(sm, monkeypatch) -> None:
    ids = await _ids(sm)
    model = ChunkModel()
    install(monkeypatch, model, "digest")
    assert await _tick(sm) == 1
    stop = asyncio.Event()
    real = model._digest_one

    async def cancelled(turns: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        stop.set()
        await asyncio.Event().wait()
        return await real(turns, **kwargs)

    monkeypatch.setattr(model, "_digest_one", cancelled)
    run = asyncio.create_task(consolidation.consolidate_working_to_episodic(sm))
    await asyncio.wait_for(stop.wait(), timeout=4)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    monkeypatch.setattr(model, "_digest_one", real)

    assert (await _job(sm)).status == "pending"
    assert len(await _digests(sm)) == 1
    assert await _tick(sm) == 1
    assert await _tick(sm) == 1

    assert await _sources(sm) == list(ids.values())


@pytest.mark.parametrize("stop", ["erase", "switch"])
async def test_an_erase_or_a_closed_switch_between_two_runs_stops_the_rest(
    sm, monkeypatch, stop: str
) -> None:
    await _ids(sm)
    model = ChunkModel()
    install(monkeypatch, model, "digest")
    assert await _tick(sm) == 1
    if stop == "erase":
        await erase(sm, "session")
    else:
        async with sm() as session, session.begin():
            row = await session.get(MemoryPrincipalProject, (USER, PROJECT))
            row.deepMemoryEnabled, row.deepMemoryDisabled = False, True

    assert await _tick(sm) == 0

    assert len(model.calls) == 12
    assert len(await _digests(sm)) == (0 if stop == "erase" else 1)


async def test_the_roll_up_waits_for_the_run_that_ends_the_session(sm, monkeypatch) -> None:
    await _ids(sm)
    await api.set_memory_settings({"memorySynthesisEnabled": True})
    model = ChunkModel()
    install(monkeypatch, model, "digest", "synthesis")
    rollups = []

    for _ in range(3):
        await _tick(sm)
        rollups.append(len(model.synthesized))

    assert rollups == [0, 0, 1]
    assert len(model.synthesized[0]) == 3
    assert [digest.isLatest for digest in await _digests(sm)] == [False, False, False, True]


async def test_the_lookahead_keeps_the_bound_of_each_run(sm, monkeypatch) -> None:
    await _ids(sm)
    for n in range(8):
        await add_row(
            sm,
            sessionId=KEPT,
            role="user",
            tier="working",
            ts=f"2020-06-01T00:{n:02d}:00.000Z",
            content=f"The user wrote turn{n + 100} about the billing service.",
        )
    await api.set_memory_settings({"consolidationLookahead": 2, "consolidationMaxChunksPerRun": 3})
    model = ChunkModel()
    install(monkeypatch, model, "digest")

    assert await _tick(sm) == 2
    assert len(model.calls) == 3 + 3
    while await _tick(sm):
        pass

    assert len(model.calls) == 30 + 4
    assert sorted(number for call in model.calls for number in call) == [
        *range(60),
        *range(100, 108),
    ]


async def test_a_chunk_that_always_fails_in_front_does_not_hide_the_rest(sm, monkeypatch) -> None:
    """Both chunks of the first window fail. The third run takes the next window."""
    ids = await _ids(sm, range(12))
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 2})
    model = ChunkModel(0, 2)
    install(monkeypatch, model, "digest")
    states = []

    for _ in range(40):
        await _tick(sm)
        job = await _job(sm)
        states.append((job.status, job.attempts))
        if job.status == "dead":
            break

    assert states[:3] == [("failed", 1), ("failed", 2), ("pending", 0)]
    assert await _unread(sm, ids) == [0, 1, 2, 3]
    assert states[-1] == ("dead", coverage.DEAD_THRESHOLD)
    calls = len(model.calls)
    await _tick(sm)
    assert len(model.calls) == calls <= 40


async def test_a_failed_chunk_inside_a_run_stays_and_the_rest_goes_on(sm, monkeypatch) -> None:
    ids = await _ids(sm, range(12))
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 3})
    model = ChunkModel(0)
    install(monkeypatch, model, "digest")

    for _ in range(30):
        await _tick(sm)
        if (await _job(sm)).status == "dead":
            break

    assert await _unread(sm, ids) == [0, 1]
    assert (await _job(sm)).status == "dead"
    assert len(model.calls) <= 30


@pytest.mark.parametrize(("max_chunks", "failures", "first", "size"), [
    (2, 0, 0, 4),
    (2, 1, 0, 4),
    (2, 2, 4, 4),
    (2, 3, 8, 2),
    (2, 4, 0, 4),
    (0, 3, 0, 10),
])  # fmt: skip
def test_the_window_of_a_run(monkeypatch, max_chunks: int, failures: int, first: int, size: int):
    """10 turns that pack into 5 chunks of 2."""
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (2, 60))
    monkeypatch.setattr(digest_batch, "digest_chunk_settings", lambda: (2, 60))
    turns = [{"id": n, "content": f"turn{n}"} for n in range(10)]
    limit = digest_batch.run_row_limit(max_chunks, failures)

    run = digest_batch.plan_run(
        turns[:limit], max_chunks=max_chunks, failures=failures, digestible=lambda _turn: True
    )

    assert [turn["id"] for turn in run.turns] == list(range(first, first + size))
    assert run.remainder == (size < 10)


def test_a_small_character_budget_cannot_hide_a_remainder(monkeypatch) -> None:
    """Each turn fills a chunk, so the rows are far under the row limit."""
    monkeypatch.setattr(summarizer, "effective_digest_chunk_chars", lambda: 10)
    turns = [{"id": n, "content": f"turn{n} " * 4} for n in range(5)]

    run = digest_batch.plan_run(turns, max_chunks=3, failures=0, digestible=lambda _turn: True)

    assert [turn["id"] for turn in run.turns] == [0, 1, 2]
    assert run.remainder


def test_a_turn_that_the_digest_does_not_read_takes_no_room(monkeypatch) -> None:
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (2, 60))
    monkeypatch.setattr(digest_batch, "digest_chunk_settings", lambda: (2, 60))
    turns = [{"id": n, "content": f"turn{n}"} for n in range(10)]

    run = digest_batch.plan_run(
        turns, max_chunks=2, failures=0, digestible=lambda turn: turn["id"] not in (0, 2, 5, 6)
    )

    assert [turn["id"] for turn in run.turns] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert run.remainder


@pytest.mark.parametrize(("stored", "used"), [(-1, 0), (0, 0), (7, 7), (1000, 100)])
def test_the_bound_stays_inside_0_and_100(stored: int, used: int) -> None:
    assert digest_batch.max_chunks_per_run({"consolidationMaxChunksPerRun": stored}) == used


def test_the_default_bound_is_12() -> None:
    assert consolidation._QUEUE_DEFAULTS["consolidationMaxChunksPerRun"] == 12


async def test_get_working_turns_reads_at_most_the_limit(sm) -> None:
    ids = await _ids(sm, range(5))

    turns = await session_memory.get_working_turns(sm, user_id=USER, session_id=ERASED, limit=3)

    assert [turn["id"] for turn in turns] == list(ids.values())[:3]


def _two_turn_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (2, 60))
    monkeypatch.setattr(digest_batch, "digest_chunk_settings", lambda: (2, 60))


def test_a_load_that_ends_before_the_window_of_the_run_asks_for_more(monkeypatch) -> None:
    """2 turns that the digest does not read take 2 of the rows of the limit."""
    _two_turn_chunks(monkeypatch)
    turns = [{"id": n, "content": f"turn{n}"} for n in range(8)]
    plan = partial(
        digest_batch.plan_run, max_chunks=1, failures=2, digestible=lambda t: t["id"] not in (2, 3)
    )
    limit = digest_batch.run_row_limit(1, 2)

    assert plan(turns[:limit]) is None

    run = plan(turns[: 2 * limit], limit=2 * limit)
    assert [turn["id"] for turn in run.turns] == [4, 5]


async def test_turns_that_the_digest_does_not_read_cannot_pin_the_window(sm, monkeypatch) -> None:
    """A chunk limit of 1 with turns 2 and 3 withheld. The chunk of turns 0 and 1 always fails."""
    _two_turn_chunks(monkeypatch)
    await allow_deep(sm)
    ids = {
        n: await add_row(
            sm,
            role="user",
            tier="working",
            ts=f"2020-01-01T00:{n:02d}:00.000Z",
            content=f"The user wrote turn{n} about the billing service.",
            sessionKind="subagent" if n in (2, 3) else None,
        )
        for n in range(8)
    }
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 1})
    model = ChunkModel(0)
    install(monkeypatch, model, "digest")

    for _ in range(6):
        await _tick(sm)
        if await _digests(sm):
            break

    assert [digest.sourceIds for digest in await _digests(sm)] == [[ids[4], ids[5]]]
