"""A project whose digest fails does not hold back the other projects of its session.

Each test runs the real worker on its own SQLite file with a scripted LLM summarizer. A chunk holds
2 turns. The turns of project ``A`` and project ``B`` belong to one session.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import delete, select

from memtrunk_memory import api
from memtrunk_memory.ingestion import parked_expiry
from memtrunk_memory.ingestion.summarizer import SummarizerUnavailableError
from memtrunk_memory.repositories import parked_turns
from memtrunk_memory.shared.models import ConsolidationJob, SessionMemory
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import ERASED, USER, Sessionmaker, install
from tests.test_dead_revive import _due
from tests.test_project_runs import A, B, _sources, _switches, _turns, _window_of

ChunkModel, _job, _tick = coverage.ChunkModel, coverage._job, coverage._tick
sm = coverage.sm
C = "/p/gamma"


def _model(monkeypatch: pytest.MonkeyPatch, *failing: int) -> Any:
    model = ChunkModel(*failing)
    install(monkeypatch, model, "digest")
    return model


async def _ticks(sm: Sessionmaker, count: int = 12) -> None:
    for _ in range(count):
        await _tick(sm)


async def _failures(sm: Sessionmaker) -> tuple[str, int, str | None, int]:
    job = await _job(sm)
    return job.status, job.attempts, job.project, job.reviveCount


async def _failed_job(sm: Sessionmaker, *, project: str = A, **fields: Any) -> None:
    """A waiting job with 2 counted failures of *project*."""
    async with sm() as session, session.begin():
        session.add(
            ConsolidationJob(
                userId=USER,
                sessionId=ERASED,
                project=project,
                status="pending",
                attempts=2,
                nextAttemptAt=coverage._ts(0),
                createdAt=coverage._ts(0),
                updatedAt=coverage._ts(0),
                **fields,
            )
        )


async def test_the_other_project_gets_its_digest_and_the_failing_one_still_dies(
    sm, monkeypatch
) -> None:
    ids = await _turns(sm, A, A, B, B)
    await _switches(sm)
    model = _model(monkeypatch, 1)

    await _ticks(sm)

    assert model.calls == [[1, 2], [3, 4], [1, 2], [1, 2], [1, 2], [1, 2]]
    assert await _sources(sm) == [(B, [ids[3], ids[4]])]
    assert await _failures(sm) == ("dead", 5, A, 0)


async def test_a_live_project_with_new_turns_does_not_starve_the_failing_one(
    sm, monkeypatch
) -> None:
    await _turns(sm, A, A)
    await _switches(sm)
    _window_of(monkeypatch, 2)
    model = _model(monkeypatch, 1)

    for round_ in range(12):
        await _turns(sm, B, B, live=True, start=10 + 2 * round_)
        await _tick(sm)

    assert await _failures(sm) == ("dead", 5, A, 0)
    assert model.calls.count([1, 2]) == 5
    assert [project for project, _ids in await _sources(sm)] == [B] * 4


async def test_the_other_project_drains_its_backlog_before_the_next_retry(sm, monkeypatch) -> None:
    await _turns(sm, A, A, B, B, B, B, B, B)
    await _switches(sm)
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 1})
    model = _model(monkeypatch, 1)

    await _ticks(sm, 5)

    assert model.calls == [[1, 2], [3, 4], [5, 6], [7, 8], [1, 2]]


@pytest.mark.parametrize(
    "streak",
    [{}, {"lastDeferReason": "budget_cap", "deferrals": 3}],
    ids=["no_streak", "after_a_defer"],
)
async def test_another_project_starts_at_its_oldest_turn(sm, monkeypatch, streak) -> None:
    await _turns(sm, A, A, B, B, B, B)
    await _switches(sm)
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 1})
    await _failed_job(sm, **streak)
    model = _model(monkeypatch)

    await _tick(sm)

    assert model.calls == [[3, 4]]
    assert await _failures(sm) == ("pending", 2, A, 0)


async def test_a_job_with_no_failure_keeps_the_order_of_the_projects(sm, monkeypatch) -> None:
    await _turns(sm, A, A, A, A, B, B)
    await _switches(sm)
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 1})
    model = _model(monkeypatch)

    await _ticks(sm, 3)

    assert model.calls == [[1, 2], [3, 4], [5, 6]]


async def test_two_failing_projects_end_in_a_dead_job(sm, monkeypatch) -> None:
    await _turns(sm, A, A, B, B)
    await _switches(sm)
    model = _model(monkeypatch, 1, 3)

    await _ticks(sm, 20)

    assert model.calls == [[1, 2], [3, 4], [1, 2], [3, 4], [1, 2]]
    assert await _failures(sm) == ("dead", 5, A, 0)


async def test_a_closed_project_never_enters_through_the_rotation(sm, monkeypatch) -> None:
    await _turns(sm, A, A, C, C, B, B)
    await _switches(sm)
    await parked.switch(sm, on=False, project=C)
    model = _model(monkeypatch, 1)

    await _ticks(sm)

    assert model.calls == [[1, 2], [5, 6], [1, 2], [1, 2], [1, 2], [1, 2]]


async def test_a_success_of_another_project_keeps_the_limit_of_the_revives(
    sm, monkeypatch
) -> None:
    await _turns(sm, A, A, B, B)
    await _switches(sm)
    await api.set_memory_settings({"consolidationDeadReviveMax": 1})
    model = _model(monkeypatch, 1)
    await _ticks(sm)
    assert await _failures(sm) == ("dead", 5, A, 0)
    model.calls.clear()

    await _turns(sm, B, B, start=5)
    await _due(sm)
    await _tick(sm)
    assert await _failures(sm) == ("pending", 5, A, 1)
    await _ticks(sm, 3)
    assert await _failures(sm) == ("dead", 6, A, 1)

    await _turns(sm, B, B, start=7)
    await _due(sm)
    await _ticks(sm, 3)
    assert model.calls == [[5, 6], [1, 2]]


async def test_a_success_of_the_failing_project_resets_the_failures(sm, monkeypatch) -> None:
    await _turns(sm, A, A, A, A, B, B)
    await _switches(sm)
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 1})
    model = _model(monkeypatch, 1)
    await _ticks(sm, 2)
    assert await _failures(sm) == ("pending", 1, A, 0)
    model.failing.clear()

    await _tick(sm)

    assert model.calls == [[1, 2], [5, 6], [1, 2]]
    assert await _failures(sm) == ("pending", 0, A, 0)


async def test_an_erased_failing_project_leaves_no_failures_behind(sm, monkeypatch) -> None:
    ids = await _turns(sm, A, A, B, B, B, B)
    await _switches(sm)
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 1})
    _model(monkeypatch, 1)
    await _tick(sm)
    async with sm() as session, session.begin():
        await session.execute(delete(SessionMemory).where(SessionMemory.id.in_([ids[1], ids[2]])))

    await _tick(sm)

    assert await _failures(sm) == ("pending", 0, B, 0)
    async with sm() as session:
        assert len(list(await session.scalars(select(SessionMemory.id)))) == 5


async def test_the_free_retries_of_the_failing_project_stay_in_a_row(sm, monkeypatch) -> None:
    """A success of the live project between two free retries would reset their streak, and the
    paid call of the failing project would repeat without an end."""
    await _turns(sm, A, A)
    await _switches(sm)
    _window_of(monkeypatch, 2)
    model = ChunkModel(1, error=SummarizerUnavailableError)
    install(monkeypatch, model, "digest")

    for round_ in range(45):
        await _turns(sm, B, B, live=True, start=10 + 2 * round_)
        await _tick(sm)

    assert await _failures(sm) == ("dead", 5, A, 0)
    # Each counted failure follows as many free retries as the threshold of 5.
    assert model.calls.count([1, 2]) == 30


async def test_the_parked_sweep_keeps_the_name_of_the_failing_project(sm, monkeypatch) -> None:
    await _turns(sm, A, A, B, B)
    await _switches(sm, a=False, b=False)
    await _failed_job(sm, project=B, reviveCount=1)
    model = _model(monkeypatch)
    await _tick(sm)
    job = await _job(sm)
    assert (job.lastDeferReason, job.project) == ("gate_off", B)

    old = {parked_turns.ParkedJob(job.id, USER, ERASED, job.project): {A}}
    await parked_expiry._wake_open(sm, USER, old)
    await parked.switch(sm, on=True, project=A)
    await _tick(sm)

    assert model.calls == [[1, 2]]
    assert await _failures(sm) == ("pending", 2, B, 1)
