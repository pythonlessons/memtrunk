"""A session whose job is not done takes no place in the enqueue scans.

The enqueue step gives such a session nothing, and the scans are bounded. So a backlog of failed,
dead or deferred sessions must not keep a newer session of any user out of the queue.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import hooks_cli
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.repositories import consolidation_jobs, session_memory
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    MemoryPrincipalProject,
    SessionMemory,
)
from memtrunk_memory.shared.platform import clock
from tests.erase_race_support import USER, Sessionmaker, add_row, allow_deep, install
from tests import test_digest_chunk_coverage as coverage

DEAD_THRESHOLD, ChunkModel, _tick = coverage.DEAD_THRESHOLD, coverage.ChunkModel, coverage._tick
sm = coverage.sm
OTHER = "other-user"
LATER = "2999-01-01T00:00:00.000Z"
UNSETTLED = {
    "failed": {"status": "failed", "nextAttemptAt": LATER},
    "dead": {"status": "dead", "nextAttemptAt": None},
    "deferred": {"status": "pending", "nextAttemptAt": LATER},
    "claimed": {"status": "claimed", "nextAttemptAt": None},
}


async def _turn(
    sm: Sessionmaker, n: int, session_id: str, *, user: str = USER, ts: str = ""
) -> int:
    await allow_deep(sm, user)
    return await add_row(
        sm,
        userId=user,
        sessionId=session_id,
        role="user",
        tier="working",
        ts=ts or f"2020-01-01T00:{n:02d}:00.000Z",
        content=f"The user wrote turn{n} about the billing service.",
    )


async def _job_row(sm: Sessionmaker, session_id: str, *, user: str = USER, **fields: Any) -> None:
    stamp = clock.now_iso()
    values = {"attempts": 0, "claimedAt": stamp if fields["status"] == "claimed" else None}
    async with sm() as session, session.begin():
        session.add(
            ConsolidationJob(
                userId=user,
                sessionId=session_id,
                createdAt=stamp,
                updatedAt=stamp,
                **(values | fields),
            )
        )


async def _scan(sm: Sessionmaker, kind: str, limit: int = 10) -> set[tuple[str, str]]:
    if kind == "idle":
        cutoff = "2021-01-01T00:00:00.000Z"
        return set(
            await session_memory.get_idle_working_sessions(sm, idle_cutoff_iso=cutoff, limit=limit)
        )
    return set(
        await session_memory.get_material_working_sessions(
            sm, min_turns=1, min_chars=1, limit=limit
        )
    )


@pytest.mark.parametrize("status", UNSETTLED)
@pytest.mark.parametrize("kind", ["idle", "material"])
async def test_the_scan_skips_a_session_whose_job_is_not_done(sm, kind: str, status: str) -> None:
    for n, session_id in enumerate(("stuck", "finished", "fresh"), start=1):
        await _turn(sm, n, session_id)
    await _job_row(sm, "stuck", **UNSETTLED[status])
    await _job_row(sm, "finished", status="done")

    assert await _scan(sm, kind) == {(USER, "finished"), (USER, "fresh")}


@pytest.mark.parametrize("kind", ["idle", "material"])
async def test_a_job_hides_only_its_own_user_and_session(sm, kind: str) -> None:
    for n, (user, session_id) in enumerate(((USER, "a"), (USER, "b"), (OTHER, "a")), start=1):
        await _turn(sm, n, session_id, user=user)
    await _job_row(sm, "a", **UNSETTLED["dead"])

    assert await _scan(sm, kind) == {(USER, "b"), (OTHER, "a")}


async def _digested_sessions(sm: Sessionmaker) -> list[str]:
    async with sm() as session:
        statement = select(SessionMemory.sessionId).where(SessionMemory.role == "summary")
        return list(await session.scalars(statement))


async def test_stuck_sessions_do_not_fill_the_idle_scan(sm, monkeypatch) -> None:
    monkeypatch.setattr(consolidation, "_ENQUEUE_SCAN_LIMIT", 2)
    await _turn(sm, 1, "stuck-1")
    await _turn(sm, 2, "stuck-2")
    await _turn(sm, 3, "healthy", user=OTHER)
    install(monkeypatch, ChunkModel(1, 2), "digest")

    for _ in range(3):
        await consolidation.consolidate_working_to_episodic(sm)

    assert await _digested_sessions(sm) == ["healthy"]


async def test_stuck_sessions_do_not_fill_the_material_scan(sm, monkeypatch) -> None:
    monkeypatch.setattr(consolidation, "_ENQUEUE_SCAN_LIMIT", 2)
    monkeypatch.setattr(consolidation, "digest_chunk_settings", lambda: (120, 2))
    # Live sessions, so only the material scan takes them. It reads the newest sessions first.
    sessions = (("healthy", OTHER, -30), ("stuck-1", USER, -20), ("stuck-2", USER, -10))
    for index, (session_id, user, age) in enumerate(sessions):
        for turn in (2 * index + 1, 2 * index + 2):
            await _turn(sm, turn, session_id, user=user, ts=clock.iso_after_seconds(age))
    install(monkeypatch, ChunkModel(3, 5), "digest")

    for _ in range(3):
        await consolidation.consolidate_working_to_episodic(sm)

    assert await _digested_sessions(sm) == ["healthy"]


async def test_a_requeued_dead_job_digests_the_turns_that_arrived_meanwhile(
    sm, monkeypatch
) -> None:
    first = await _turn(sm, 1, "s")
    model = ChunkModel(1)
    install(monkeypatch, model, "digest")
    for _ in range(DEAD_THRESHOLD + 1):
        await _tick(sm)
    second = await _turn(sm, 2, "s")
    model.failing.clear()
    model.calls.clear()
    assert await _tick(sm) == 0
    assert model.calls == []
    async with sm() as session:
        job = (await session.scalars(select(ConsolidationJob))).one()

    assert await consolidation_jobs.requeue(sm, job.id)
    assert await _tick(sm) == 1

    async with sm() as session:
        statement = select(SessionMemory).where(SessionMemory.role == "summary")
        (digest,) = list(await session.scalars(statement))
    assert digest.sourceIds == [first, second]


@pytest.mark.parametrize(
    ("job", "due"),
    [
        ({"status": "dead", "nextAttemptAt": None, "reviveCount": 5}, False),
        ({"status": "failed", "nextAttemptAt": LATER}, False),
        ({"status": "pending", "nextAttemptAt": LATER}, False),
        ({"status": "claimed"}, False),
        ({"status": "failed", "nextAttemptAt": "2020-01-01T00:00:00.000Z"}, True),
        ({"status": "pending", "nextAttemptAt": None}, True),
        ({"status": "done"}, True),
    ],
    ids=["dead", "backoff", "deferred", "claimed", "retry_due", "pending", "done"],
)
async def test_the_work_is_due_only_for_a_job_that_a_tick_can_take(
    sm, job: dict[str, Any], due: bool
) -> None:
    await _turn(sm, 1, "s")
    await _job_row(sm, "s", **job)

    assert await consolidation.consolidation_work_due(sm) is due


async def test_a_claim_that_a_stopped_process_left_is_due_and_drains(sm, monkeypatch) -> None:
    await _turn(sm, 1, "s")
    await _job_row(sm, "s", status="claimed", claimedAt="2020-01-01T00:00:00.000Z")
    install(monkeypatch, ChunkModel(), "digest")

    assert await consolidation.consolidation_work_due(sm)
    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    assert await _digested_sessions(sm) == ["s"]


@pytest.mark.parametrize(("reason", "opened"), [("gate_off", True), ("budget_cap", False)])
async def test_a_run_with_nothing_due_opens_a_gate_only_for_a_job_that_waits_for_one(
    sm, tmp_path: Path, reason: str, opened: bool
) -> None:
    project = str(tmp_path / "work" / "project")
    await _turn(sm, 1, "s")
    await _job_row(sm, "s", status="pending", nextAttemptAt=LATER, lastDeferReason=reason)
    ran: list[int] = []

    async def work() -> None:
        ran.append(1)

    await hooks_cli._consolidate_with(USER, [project], work, only_if_due=True)

    async with sm() as session:
        gate = await session.get(MemoryPrincipalProject, (USER, project))
    assert ran == []
    assert (gate is not None and gate.deepMemoryEnabled) is opened
