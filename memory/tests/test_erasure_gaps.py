"""Session erase and project delete remove the owner's injection events, signals and consolidation
jobs of their scope, and nothing of another owner or another project. A provider that sees the scope
runs before core deletes it."""

from __future__ import annotations

from typing import Any, NamedTuple

import pytest
from sqlalchemy import func, select

from memtrunk_memory.admin.envelope import MemoryActor
from memtrunk_memory.api import memory_admin_call
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    ConsolidationJobProgress,
    MemoryInjectionEvent,
    MemoryInjectionSignal,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_TS = "2026-10-15T10:00:00.000Z"
_NO_PROJECT = "(none)"

# id: (owner, project, session). The memory, event, signal and job of one id share it. Owner "b"
# repeats the project "/p", the session "s1" and the no-project bucket.
_WORLD: dict[int, tuple[str, str | None, str]] = {
    1: ("a", "/p", "s1"),
    2: ("a", "/p", "s2"),
    3: ("a", "/q", "s3"),
    4: ("a", None, "s4"),
    5: ("b", "/p", "s1"),
    6: ("b", None, "s4"),
}
_SPANNING_JOB = 7
_ALL_JOBS = {*_WORLD, _SPANNING_JOB}


class Case(NamedTuple):
    calls: list[tuple[str, str, dict[str, Any]]]
    events: set[int]
    jobs: set[int]


_CASES = {
    "session erase": Case(
        [("a", "sessions.erase", {"project": "/p", "sessionIds": ["s1"]})], {1}, {1}
    ),
    "named project": Case([("a", "projects.delete", {"project": "/p"})], {1, 2}, {1, 2}),
    "no-project bucket": Case([("a", "projects.delete", {"project": _NO_PROJECT})], {4}, {4}),
    "second owner": Case(
        [
            ("b", "sessions.erase", {"project": "/p", "sessionIds": ["s1"]}),
            ("b", "projects.delete", {"project": _NO_PROJECT}),
            ("b", "projects.delete", {"project": "/p"}),
        ],
        {5, 6},
        {5, 6},
    ),
}
_SCENARIOS = pytest.mark.parametrize("case", _CASES.values(), ids=_CASES.keys())


def _actor(user_id: str) -> MemoryActor:
    return MemoryActor(
        user_id=user_id,
        role="member",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


def _memory(id: int, user: str, project: str | None, session_id: str):
    return SessionMemory(
        id=id,
        userId=user,
        project=project,
        sessionId=session_id,
        ts=_TS,
        role="user",
        content="m",
        enrichedAt=_TS,
    )


def _job(id: int, user: str, project: str | None, session_id: str):
    return ConsolidationJob(
        id=id, userId=user, sessionId=session_id, project=project, createdAt=_TS, updatedAt=_TS
    )


async def _seed() -> None:
    """The job 7 of owner ``a`` is filed under ``/p`` for a session that also has memory in ``/q``."""
    async with get_memory_sessionmaker()() as session, session.begin():
        for id, (user, project, session_id) in _WORLD.items():
            session.add_all(
                [
                    _memory(id, user, project, session_id),
                    MemoryInjectionEvent(
                        id=id,
                        ts=_TS,
                        userId=user,
                        sessionId=session_id,
                        project=project,
                        outcome="injected",
                    ),
                    MemoryInjectionSignal(eventId=id, memoryId=id, attributed=False, method="none"),
                    _job(id, user, project, session_id),
                ]
            )
        session.add_all([_memory(8, "a", "/q", "sx"), _job(_SPANNING_JOB, "a", "/p", "sx")])
        await session.flush()
        session.add_all(ConsolidationJobProgress(jobId=id, units=1) for id in _ALL_JOBS)


async def _column(*columns: Any) -> set[Any]:
    async with get_memory_sessionmaker()() as session:
        rows = (await session.execute(select(*columns))).all()
    return {row[0] if len(columns) == 1 else tuple(row) for row in rows}


async def _run(case: Case) -> None:
    await _seed()
    for user, route, body in case.calls:
        await memory_admin_call(route, _actor(user), body=body)


@_SCENARIOS
async def test_event_and_signal_rows_of_the_scope_are_removed_and_no_others(
    db_engine: Any, case: Case
) -> None:
    await _run(case)

    assert await _column(MemoryInjectionEvent.id) == set(_WORLD) - case.events
    assert await _column(MemoryInjectionSignal.eventId) == set(_WORLD) - case.events


@_SCENARIOS
async def test_consolidation_rows_of_the_scope_are_removed_and_no_others(
    db_engine: Any, case: Case
) -> None:
    await _run(case)

    assert await _column(ConsolidationJob.id) == _ALL_JOBS - case.jobs
    assert await _column(ConsolidationJobProgress.jobId) == _ALL_JOBS - case.jobs


async def test_a_provider_sees_the_project_rows_before_core_deletes_them(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, int] = {}

    class Provider:
        async def before_erasure(self, owner_id: str) -> None: ...

        async def erase_for_memories(self, session: Any, **scope: Any) -> dict[str, int]:
            return {}

        async def erase_for_sessions(self, session: Any, **scope: Any) -> int:
            return 0

        async def erase_user(self, session: Any, **scope: Any) -> None: ...

        async def erase_project(self, session: Any, *, user_id: str, project: str | None) -> int:
            for table in (MemoryInjectionEvent, MemoryInjectionSignal, ConsolidationJob):
                seen[table.__tablename__] = await session.scalar(
                    select(func.count()).select_from(table)
                )
            return 0

    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [MemoryExtension(erasure=Provider())])
    await _seed()

    await memory_admin_call("projects.delete", _actor("a"), body={"project": "/p"})

    assert seen == {
        "memory_injection_event": 6,
        "memory_injection_signal": 6,
        "consolidation_job": 7,
    }
    assert await _column(MemoryInjectionEvent.id) == {3, 4, 5, 6}
