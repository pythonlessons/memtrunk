"""One digest run reads the turns of one project, so one consent check covers all of them.

Each test runs the real worker on its own SQLite file with a scripted LLM summarizer. A chunk holds
2 turns. The turns of project ``A`` and project ``B`` belong to one session.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import delete, select, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation, project_run
from memtrunk_memory.repositories import unread_turns
from memtrunk_memory.shared.models import ConsolidationJob, MemoryEntity, SessionMemory
from memtrunk_memory.shared.platform.clock import now_iso
from tests import parked_expiry_support as parked
from tests import parked_queue_scenarios as queue_scenarios
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import ERASED, USER, Sessionmaker, add_row, install

ChunkModel, _digests, _job, _tick = (
    coverage.ChunkModel,
    coverage._digests,
    coverage._job,
    coverage._tick,
)
sm = coverage.sm
A, B = "/p/alpha", "/p/beta"


class Recorder(ChunkModel):
    """Also names one graph entity for each turn it reads, and records the roll-up input."""

    def __init__(self, *failing: int) -> None:
        super().__init__(*failing)
        self.rolled: list[str] = []

    async def _digest_one(self, turns: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        digest = await super()._digest_one(turns, **kwargs)
        return digest | {
            "entities": [{"name": f"Cabinet{n}", "type": "place"} for n in coverage._numbers(turns)]
        }

    async def summarize_session(self, turns: list[dict[str, Any]]) -> str:
        self.rolled += [str(turn["content"]) for turn in turns]
        return "The session covered the billing service over two parts of the work."


async def _turns(
    sm: Sessionmaker, *projects: str | None, live: bool = False, start: int = 1
) -> dict[int, int]:
    """One working turn for each project, numbered from *start*. Returns the row id of each."""
    return {
        n: await add_row(
            sm,
            project=project,
            role="user",
            tier="working",
            ts=now_iso() if live else coverage._ts(n),
            content=f"The user wrote turn{n} about the billing service.",
        )
        for n, project in enumerate(projects, start)
    }


async def _switches(sm: Sessionmaker, *, a: bool = True, b: bool = True) -> None:
    await parked.switch(sm, on=a, project=A)
    await parked.switch(sm, on=b, project=B)


async def _state(sm: Sessionmaker) -> tuple[str, str | None, str | None]:
    job = await _job(sm)
    return job.status, job.lastDeferReason, job.project


async def _sources(sm: Sessionmaker) -> list[tuple[str | None, list[int]]]:
    return [(digest.project, digest.sourceIds or []) for digest in await _digests(sm)]


async def _entities(sm: Sessionmaker) -> list[str]:
    async with sm() as session:
        return sorted(await session.scalars(select(MemoryEntity.name)))


def _record(monkeypatch: pytest.MonkeyPatch, *tasks: str) -> Recorder:
    model = Recorder()
    install(monkeypatch, model, "digest", *tasks)
    return model


def _window_of(monkeypatch: pytest.MonkeyPatch, turns: int) -> None:
    monkeypatch.setattr(consolidation, "digest_chunk_settings", lambda: (2, turns))


async def test_the_window_of_a_failing_job_never_holds_a_closed_project(sm, monkeypatch) -> None:
    ids = await _turns(sm, A, A, B, A)
    await _switches(sm, a=False)
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 1})
    async with sm() as session, session.begin():
        session.add(
            ConsolidationJob(
                userId=USER,
                sessionId=ERASED,
                status="pending",
                attempts=2,
                nextAttemptAt=coverage._ts(0),
                createdAt=coverage._ts(0),
                updatedAt=coverage._ts(0),
            )
        )
    model = _record(monkeypatch)

    assert await _tick(sm) == 1
    assert await _tick(sm) == 0

    assert model.calls == [[3]]
    assert await _sources(sm) == [(B, [ids[3]])]
    assert await _state(sm) == ("pending", "gate_off", A)


async def test_a_closed_later_project_reaches_no_digest_of_an_open_one(sm, monkeypatch) -> None:
    ids = await _turns(sm, A, B, A, B)
    await _switches(sm, b=False)
    model = _record(monkeypatch)

    assert await _tick(sm) == 1
    assert await _tick(sm) == 0
    assert await _tick(sm) == 0

    assert model.calls == [[1, 3]]
    assert await _sources(sm) == [(A, [ids[1], ids[3]])]
    assert await _entities(sm) == ["Cabinet1", "Cabinet3"]
    assert await coverage._unread(sm, ids) == [2, 4]
    assert await _state(sm) == ("pending", "gate_off", B)
    # A tick with no reset of the wait: the parked job is not due, and no scan finds the session.
    assert await consolidation.consolidate_working_to_episodic(sm) == 0
    assert not await consolidation.consolidation_work_due(sm)


async def test_a_closed_earlier_project_does_not_stop_an_open_one(sm, monkeypatch) -> None:
    ids = await _turns(sm, A, B)
    await _switches(sm, a=False)
    model = _record(monkeypatch)

    assert await _tick(sm) == 1
    assert await _tick(sm) == 0

    assert model.calls == [[2]]
    assert await _sources(sm) == [(B, [ids[2]])]
    assert await _state(sm) == ("pending", "gate_off", A)


async def test_two_open_projects_give_two_digests(sm, monkeypatch) -> None:
    ids = await _turns(sm, A, B, A, B)
    await _switches(sm)
    model = _record(monkeypatch)

    assert await _tick(sm) == 1
    assert await _state(sm) == ("pending", None, A)
    assert await _tick(sm) == 1
    assert await _tick(sm) == 0

    assert model.calls == [[1, 3], [2, 4]]
    assert await _sources(sm) == [(A, [ids[1], ids[3]]), (B, [ids[2], ids[4]])]
    assert await _state(sm) == ("done", None, B)


async def test_a_switch_that_closes_between_two_runs_stops_the_second(sm, monkeypatch) -> None:
    await _turns(sm, A, B)
    await _switches(sm)
    model = _record(monkeypatch)

    assert await _tick(sm) == 1
    await parked.switch(sm, on=False, project=B)
    assert await _tick(sm) == 0

    assert model.calls == [[1]]
    assert await _state(sm) == ("pending", "gate_off", B)


async def test_a_turn_with_no_project_before_the_first_project_stays_unread(
    sm, monkeypatch
) -> None:
    """A turn with no project before, between and after the turns of the open project A."""
    ids = await _turns(sm, None, A, None, A, None)
    await _switches(sm)
    model = _record(monkeypatch)

    assert await _tick(sm) == 1
    assert await _tick(sm) == 0

    assert model.calls == [[2, 3], [4, 5]]
    assert await _sources(sm) == [(A, [ids[n] for n in (2, 3, 4, 5)])]
    assert await coverage._unread(sm, ids) == [1]
    assert await _state(sm) == ("pending", "gate_off", None)


async def test_a_session_with_no_project_at_all_is_never_digested(sm, monkeypatch) -> None:
    ids = await _turns(sm, None, None)
    model = _record(monkeypatch)

    assert await _tick(sm) == 0
    assert await _tick(sm) == 0

    assert model.calls == []
    assert await coverage._unread(sm, ids) == [1, 2]
    assert await _state(sm) == ("pending", "gate_off", None)


@pytest.mark.parametrize(
    ("projects", "digested"),
    [
        ((B, None), []),
        ((None, B), []),
        ((A, None, B, None), [1, 2]),
        ((B, None, A, None), [3, 4]),
        ((A, B, None), [1]),
    ],
    ids=["after_closed", "before_closed", "open_then_closed", "closed_then_open", "behind_closed"],
)
async def test_a_turn_with_no_project_follows_the_project_before_it(
    sm, monkeypatch, projects: tuple[str | None, ...], digested: list[int]
) -> None:
    ids = await _turns(sm, *projects)
    await _switches(sm, b=False)
    model = _record(monkeypatch)

    for _ in range(3):
        await _tick(sm)

    assert sorted(n for call in model.calls for n in call) == digested
    assert await coverage._unread(sm, ids) == [n for n in ids if n not in digested]


async def test_a_subagent_turn_places_no_turn_with_no_project(sm, monkeypatch) -> None:
    """The session is in the closed project, and a subagent ran in the open one."""
    ids = await _turns(sm, B, A, None)
    await _switches(sm, b=False)
    async with sm() as session, session.begin():
        subagent = update(SessionMemory).where(SessionMemory.id == ids[2])
        await session.execute(subagent.values(sessionKind="subagent"))
    model = _record(monkeypatch)

    for _ in range(3):
        await _tick(sm)

    assert model.calls == []
    unread = select(SessionMemory.id).where(SessionMemory.consolidatedAt.is_(None))
    async with sm() as session:
        assert set(await session.scalars(unread)) == {ids[1], ids[3]}


async def test_a_turn_with_no_project_behind_two_open_projects_is_read_one_time(
    sm, monkeypatch
) -> None:
    ids = await _turns(sm, A, B, None, A)
    await _switches(sm)
    model = _record(monkeypatch)

    for _ in range(3):
        await _tick(sm)

    assert await _sources(sm) == [(A, [ids[1], ids[4]]), (B, [ids[2], ids[3]])]
    assert model.calls == [[1, 4], [2, 3]]


@pytest.mark.parametrize("earlier", ["digested", "expired"])
async def test_a_turn_with_no_project_keeps_its_project_after_a_digest(
    sm, monkeypatch, earlier: str
) -> None:
    """The turns of B before it are gone from the queue, or retention removed them."""
    ids = await _turns(sm, A, B)
    await _switches(sm)
    model = _record(monkeypatch)
    assert await _tick(sm) == 1
    assert await _tick(sm) == 1
    if earlier == "expired":
        async with sm() as session, session.begin():
            await session.execute(delete(SessionMemory).where(SessionMemory.id == ids[2]))
    await parked.switch(sm, on=False, project=B)
    await _turns(sm, None, start=3)

    assert await _tick(sm) == 0

    assert model.calls == [[1], [2]]
    assert await _state(sm) == ("pending", "gate_off", B)


async def test_a_turn_with_no_project_behind_the_bound_of_a_run_is_not_lost(
    sm, monkeypatch
) -> None:
    ids = await _turns(sm, A, A, None, A)
    await _switches(sm)
    await api.set_memory_settings({"consolidationMaxChunksPerRun": 1})
    model = _record(monkeypatch)

    assert await _tick(sm) == 1
    assert await _tick(sm) == 1

    assert model.calls == [[1, 2], [3, 4]]
    assert await coverage._unread(sm, ids) == []


async def test_many_waiting_jobs_run_one_project_each_when_a_switch_opens(sm, monkeypatch) -> None:
    await queue_scenarios.many_waiting_jobs(sm, monkeypatch)


async def test_a_live_session_with_a_closed_project_gets_no_small_digests(sm, monkeypatch) -> None:
    await _turns(sm, B, B)
    await _turns(sm, A, live=True, start=3)
    await _switches(sm, b=False)
    _window_of(monkeypatch, 3)
    model = _record(monkeypatch)

    assert await _tick(sm) == 0
    assert await _state(sm) == ("pending", "gate_off", B)
    await _turns(sm, A, A, live=True, start=4)
    assert await _tick(sm) == 1
    await _turns(sm, A, live=True, start=6)
    assert await _tick(sm) == 0
    assert await _tick(sm) == 0

    assert model.calls == [[3, 4], [5]]
    assert await _state(sm) == ("pending", "gate_off", B)


async def test_an_idle_open_project_does_not_wait_for_an_older_live_one(sm, monkeypatch) -> None:
    ids = await _turns(sm, A, B)
    ids |= await _turns(sm, A, live=True, start=3)
    await _switches(sm)
    _window_of(monkeypatch, 100)
    model = _record(monkeypatch)
    async with sm() as session, session.begin():
        session.add(
            ConsolidationJob(
                userId=USER,
                sessionId=ERASED,
                status="pending",
                nextAttemptAt=coverage._ts(0),
                createdAt=coverage._ts(0),
                updatedAt=coverage._ts(0),
            )
        )

    assert await _tick(sm) == 1

    assert model.calls == [[2]]
    assert await _sources(sm) == [(B, [ids[2]])]
    assert await _state(sm) == ("pending", None, B)


async def test_a_run_reads_its_turns_in_several_statements(sm, monkeypatch) -> None:
    monkeypatch.setattr(project_run, "IDS_PER_STATEMENT", 2)
    await _turns(sm, A, A, B, A, A, A)
    await _switches(sm, b=False)
    model = _record(monkeypatch)

    assert await _tick(sm) == 1

    assert model.calls == [[1, 2], [4, 5], [6]]


async def test_two_live_open_projects_wait_for_their_windows(sm, monkeypatch) -> None:
    await _turns(sm, A, B, A, live=True)
    await _switches(sm)
    _window_of(monkeypatch, 3)
    model = _record(monkeypatch)

    assert await _tick(sm) == 0

    assert model.calls == []
    assert await _state(sm) == ("pending", None, None)
    await _turns(sm, A, live=True, start=4)
    assert await _tick(sm) == 1
    assert model.calls == [[1, 3], [4]]


@pytest.mark.parametrize("window", [False, True], ids=["window_off", "full_of_characters"])
async def test_a_window_of_characters_makes_a_live_run_due(sm, monkeypatch, window: bool) -> None:
    await _turns(sm, B)
    await _turns(sm, A, live=True, start=2)
    await _switches(sm, b=False)
    _window_of(monkeypatch, 100)
    await api.set_memory_settings({"memoryConsolidationWindowChars": 10 if window else 0})
    model = _record(monkeypatch)
    # With the window off, only the idle scan makes a job.
    async with sm() as session, session.begin():
        session.add(
            ConsolidationJob(
                userId=USER,
                sessionId=ERASED,
                status="pending",
                nextAttemptAt=coverage._ts(0),
                createdAt=coverage._ts(0),
                updatedAt=coverage._ts(0),
            )
        )

    await _tick(sm)

    assert model.calls == ([[2]] if window else [])


@pytest.mark.parametrize(
    ("live", "loose", "calls"),
    [(False, 1, [[2, 3]]), (True, 1, []), (True, 2, [[2, 3], [4]])],
    ids=["old", "one_live_turn", "a_full_window"],
)
async def test_the_turns_with_no_project_count_for_the_triggers(
    sm, monkeypatch, live: bool, loose: int, calls: list[list[int]]
) -> None:
    """An old turn of A, then *loose* turns with no project. The window holds 3 turns."""
    await _turns(sm, B)
    await _turns(sm, A, start=2)
    await _turns(sm, *[None] * loose, live=live, start=3)
    await _switches(sm, b=False)
    _window_of(monkeypatch, 3)
    model = _record(monkeypatch)
    async with sm() as session, session.begin():
        session.add(
            ConsolidationJob(
                userId=USER,
                sessionId=ERASED,
                status="pending",
                nextAttemptAt=coverage._ts(0),
                createdAt=coverage._ts(0),
                updatedAt=coverage._ts(0),
            )
        )

    await _tick(sm)

    assert model.calls == calls


async def _digest_row(sm: Sessionmaker, project: str, text: str) -> int:
    return await add_row(
        sm, project=project, role="summary", tier="episodic", ts=coverage._ts(0), content=text
    )


async def test_a_roll_up_reads_and_retires_only_the_digests_of_its_project(sm, monkeypatch) -> None:
    closed = await _digest_row(sm, B, "An earlier digest of the beta project.")
    earlier = await _digest_row(sm, A, "An earlier digest of the alpha project.")
    ids = await _turns(sm, A, B)
    await _switches(sm, b=False)
    await api.set_memory_settings({"memorySynthesisEnabled": True})
    model = _record(monkeypatch, "synthesis")

    assert await _tick(sm) == 1

    assert [text for text in model.rolled if "alpha" in text] == [
        "An earlier digest of the alpha project."
    ]
    assert not [text for text in model.rolled if "beta" in text]
    async with sm() as session:
        rows = {row.id: row for row in await session.scalars(select(SessionMemory))}
    assert (rows[closed].isLatest, rows[earlier].isLatest) == (True, False)
    assert rows[ids[2]].consolidatedAt is None


async def test_the_grouped_read_of_unread_turns(sm) -> None:
    await _turns(sm, B, A, None, B)
    await add_row(sm, project=A, role="user", tier="episodic", ts=coverage._ts(0), content="x")

    async with sm() as session:
        found = await unread_turns.unread_projects(
            session, user_id=USER, session_ids=[ERASED, "s-none"]
        )

    size = len("The user wrote turn1 about the billing service.")
    assert found == {
        ERASED: [
            unread_turns.ProjectTurns(B, coverage._ts(1), coverage._ts(4), 2, 2 * size),
            unread_turns.ProjectTurns(A, coverage._ts(2), coverage._ts(3), 2, 2 * size),
        ]
    }


@pytest.mark.parametrize(
    ("role", "placed"),
    [("summary", A), ("fact", B), ("agent_reported", B)],
)
async def test_only_a_turn_or_a_digest_places_a_later_turn(sm, role: str, placed: str) -> None:
    await _turns(sm, B)
    await add_row(sm, project=A, role=role, tier="episodic", ts=coverage._ts(2), content="x")
    await _turns(sm, None, start=3)

    async with sm() as session:
        found = await unread_turns.unread_projects(session, user_id=USER, session_ids=[ERASED])

    assert [group.project for group in found[ERASED]] == ([B] if placed == B else [B, A])


async def test_at_one_time_a_turn_places_before_a_digest(sm) -> None:
    await _turns(sm, B)
    await add_row(sm, project=A, role="summary", tier="episodic", ts=coverage._ts(1), content="x")
    await _turns(sm, None, start=3)

    async with sm() as session:
        found = await unread_turns.unread_projects(session, user_id=USER, session_ids=[ERASED])

    assert [(group.project, group.turns) for group in found[ERASED]] == [(B, 2)]
