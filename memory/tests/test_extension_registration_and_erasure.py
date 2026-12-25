"""Extension hooks for knobs, erasure, excerpt capture, the claim gate and config validation.

``test_session_erase_without_extension_runs_the_generic_deletes`` pins what core erases with no
extension. The other tests drive the real entry points against the SQLite memory schema with a spy
provider and check that every hook runs at call time, in the right order, in the caller's
transaction.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import delete, func, or_, select

from memtrunk_memory import __main__ as cli
from memtrunk_memory.admin import projects as projects_admin
from memtrunk_memory.admin import sessions as sessions_admin
from memtrunk_memory.admin.envelope import MemoryAdminError
from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.repositories import attempt_fence, principals, purge
from memtrunk_memory.repositories.session_erasure import SessionErasureConflict
from memtrunk_memory.shared import extensions, knob_store, settings_store
from memtrunk_memory.shared.capture import CaptureExcerptsResult
from memtrunk_memory.shared.extensions import KnobRegistration, MemoryExtension
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    ConsolidationJobProgress,
    MemoryCaptureTurn,
    MemoryInjectionEvent,
    MemoryInjectionQuery,
    MemoryInjectionSignal,
    MemoryUsefulnessBackfillItem,
    MemoryUsefulnessBackfillRun,
    MemoryUsefulnessCrosscheck,
    MemoryUsefulnessJudgement,
    MemoryUsefulnessLabel,
    SessionMemory,
    UsefulnessSettlement,
    UsefulnessToolExcerpt,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import PrincipalSnapshot
from tests.attempt_fence_support import claim_kwargs
from tests.service_support import AUTH, ServiceFactory
from tests.settings_support import reset_settings_caches

_TS = "2026-10-15T10:00:00.000Z"
_COUNTED_MODELS = (
    SessionMemory,
    MemoryInjectionEvent,
    MemoryUsefulnessJudgement,
    MemoryUsefulnessCrosscheck,
    MemoryUsefulnessBackfillRun,
    MemoryUsefulnessBackfillItem,
    MemoryUsefulnessLabel,
    UsefulnessToolExcerpt,
)


def _actor(user_id: str = "a") -> MemoryActor:
    return MemoryActor(
        user_id=user_id,
        role="member",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


def _master_admin() -> MemoryActor:
    return MemoryActor(
        user_id="admin",
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )


def _memory(id: int, user: str, project: str | None, session_id: str) -> SessionMemory:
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


def _event(id: int, user: str, project: str | None, session_id: str) -> MemoryInjectionEvent:
    return MemoryInjectionEvent(
        id=id, ts=_TS, userId=user, sessionId=session_id, project=project, outcome="injected"
    )


def _judgement(id: int, user: str, event_id: int, memory_id: int) -> MemoryUsefulnessJudgement:
    return MemoryUsefulnessJudgement(
        id=id,
        userId=user,
        eventId=event_id,
        judgedAt=_TS,
        status="ok",
        taxonomyVersion=1,
        judgeVersion="v1",
        memoryId=memory_id,
        digestId=memory_id,
    )


def _crosscheck(id: int, user: str, primary: int, event_id: int, memory_id: int):
    return MemoryUsefulnessCrosscheck(
        id=id,
        userId=user,
        primaryJudgementId=primary,
        eventId=event_id,
        memoryId=memory_id,
        digestId=memory_id,
        primaryVersion="v1",
        crosscheckVersion="x1",
        taxonomyVersion=1,
        primaryModel="m",
        secondaryModel="n",
        judgedAt=_TS,
        status="ok",
    )


def _item(id: str, run: str, user: str, primary: int, event_id: int, memory_id: int):
    return MemoryUsefulnessBackfillItem(
        id=id,
        runId=run,
        userId=user,
        primaryJudgementId=primary,
        eventId=event_id,
        memoryId=memory_id,
        digestId=memory_id,
        sessionId="s",
        judgeModel="m",
        evidenceFingerprint="f",
        evidenceCutoffAt=_TS,
        evidenceOptInAt=_TS,
        evidenceAsOfAt=_TS,
        secondaryVersion="x1",
        secondaryOptInAt=_TS,
        status="planned",
        createdAt=_TS,
    )


def _run(id: str, user: str) -> MemoryUsefulnessBackfillRun:
    return MemoryUsefulnessBackfillRun(
        id=id,
        userId=user,
        idempotencyHash=f"i-{id}",
        requestHash=f"r-{id}",
        spendCapMicroUsd=1,
        itemCap=1,
        status="open",
        secondaryModel="n",
        secondaryVersion="x1",
        deadlineAt=_TS,
        createdAt=_TS,
        updatedAt=_TS,
    )


def _label(id: int, user: str, judgement: int, event_id: int, memory_id: int):
    return MemoryUsefulnessLabel(
        id=id,
        judgementId=judgement,
        eventId=event_id,
        memoryId=memory_id,
        presentedPosition=0,
        userId=user,
        judgedAt=_TS,
        itemKind="rendered",
        rendered=True,
    )


def _excerpt(id: int, user: str, project: str | None, session_id: str) -> UsefulnessToolExcerpt:
    return UsefulnessToolExcerpt(
        id=id,
        userId=user,
        project=project,
        sessionId=session_id,
        ts=_TS,
        tool="Read",
        excerpt="scrubbed output",
        createdAt=_TS,
    )


def _settlement(id: int, user: str, event_id: int) -> UsefulnessSettlement:
    return UsefulnessSettlement(
        id=id,
        userId=user,
        eventId=event_id,
        evidenceVersion=1,
        snapshotSource="consolidation",
        state="pending",
        dueAt=_TS,
        createdAt=_TS,
        updatedAt=_TS,
    )


async def _seed_world() -> None:
    """Owner ``a`` has two sessions in ``/p`` and one in ``/q``. Owner ``b`` shares the id ``s1``."""
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all(
            [
                _memory(1, "a", "/p", "s1"),
                _memory(2, "a", "/p", "s2"),
                _memory(3, "b", "/p", "s1"),
                _memory(4, "a", "/q", "s3"),
                _event(1, "a", "/p", "s1"),
                _event(2, "a", "/p", "s2"),
                _event(3, "a", "/q", "s3"),
                _event(4, "b", "/p", "s1"),
                _judgement(1, "a", 1, 1),
                _judgement(2, "a", 2, 2),
                _judgement(3, "a", 3, 4),
                _judgement(4, "b", 4, 3),
                _crosscheck(1, "a", 1, 1, 1),
                _crosscheck(2, "a", 2, 2, 2),
                _crosscheck(3, "a", 3, 3, 4),
                _crosscheck(4, "b", 4, 4, 3),
                _run("run-a", "a"),
                _run("run-b", "b"),
            ]
        )
        await session.flush()
        session.add_all(
            [
                _item("i1", "run-a", "a", 1, 1, 1),
                _item("i2", "run-a", "a", 2, 2, 2),
                _item("i3", "run-a", "a", 3, 3, 4),
                _item("i4", "run-b", "b", 4, 4, 3),
                _label(1, "a", 1, 1, 1),
                _label(2, "a", 2, 2, 2),
                _label(3, "b", 4, 4, 3),
                _excerpt(1, "a", "/p", "s1"),
                _excerpt(2, "a", "/p", "s2"),
                _excerpt(3, "a", "/q", "s3"),
                _excerpt(4, "a", None, "s1"),
                _excerpt(5, "b", "/p", "s1"),
            ]
        )


async def _remaining() -> dict[str, int]:
    async with get_memory_sessionmaker()() as session:
        return {
            model.__tablename__: await session.scalar(select(func.count()).select_from(model)) or 0
            for model in _COUNTED_MODELS
        }


async def _seed_generic_rows() -> None:
    """Rows that core erases itself, for owner ``a`` and for owner ``b`` with the same ids."""
    async with get_memory_sessionmaker()() as session, session.begin():
        for owner, event_id, memory_id in (("a", 1, 1), ("b", 4, 3)):
            session.add_all(
                [
                    MemoryInjectionSignal(
                        eventId=event_id, memoryId=memory_id, attributed=False, method="none"
                    ),
                    MemoryInjectionQuery(
                        eventId=event_id,
                        userId=owner,
                        sessionId="s1",
                        project="/p",
                        createdAt=_TS,
                        text="q",
                        chars=1,
                        rawChars=1,
                        capChars=1,
                        truncated=False,
                        sha256="x",
                        version=1,
                        path="eager",
                        multiHop=False,
                        timeWindow=False,
                    ),
                    MemoryCaptureTurn(
                        captureKey=f"k-{owner}",
                        ts=_TS,
                        userId=owner,
                        project="/p",
                        sessionId="s1",
                        role="user",
                        content="t",
                    ),
                    ConsolidationJob(
                        id=memory_id,
                        userId=owner,
                        sessionId="s1",
                        project="/p",
                        createdAt=_TS,
                        updatedAt=_TS,
                    ),
                ]
            )
        await session.flush()
        session.add_all(ConsolidationJobProgress(jobId=id, units=1) for id in (1, 3))


async def _generic_remaining() -> dict[str, int]:
    async with get_memory_sessionmaker()() as session:
        return {
            model.__tablename__: await session.scalar(select(func.count()).select_from(model)) or 0
            for model in (
                MemoryInjectionSignal,
                MemoryInjectionQuery,
                MemoryCaptureTurn,
                ConsolidationJob,
                ConsolidationJobProgress,
            )
        }


async def test_session_erase_without_extension_runs_the_generic_deletes(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no extension the provider steps do nothing and the core deletes still run, each one
    scoped to the owner: owner ``b`` shares the session id, the project and the event ids."""
    monkeypatch.setattr(extensions, "_registered", [])
    await _seed_world()
    await _seed_generic_rows()

    erased = await memory_admin_call(
        "sessions.erase", _actor(), body={"project": "/p", "sessionIds": ["s1"]}
    )

    assert erased.body == {
        "deleted": {
            "memory_agent_report": 0,
            "memory_label_stat": 0,
            "memory_injection_signal": 1,
            "memory_injection_query": 1,
            "memory_relation": 0,
            "memory_concept": 0,
            "memory_entity_mention": 0,
            "session_memory_chunk": 0,
            "memory_injection_event": 1,
            "consolidation_job_progress": 1,
            "consolidation_job": 1,
            "subagent_turn_fact_run": 0,
            "session_memory": 1,
            "session_memory_archive": 0,
            "memory_capture_turn": 1,
        },
        "spansOtherProjects": [],
    }
    assert await _generic_remaining() == {
        "memory_injection_signal": 1,
        "memory_injection_query": 1,
        "memory_capture_turn": 1,
        "consolidation_job": 1,
        "consolidation_job_progress": 1,
    }
    assert await _remaining() == {
        "session_memory": 3,
        "memory_injection_event": 3,
        "memory_usefulness_judgement": 4,
        "memory_usefulness_crosscheck": 4,
        "memory_usefulness_backfill_run": 2,
        "memory_usefulness_backfill_item": 4,
        "memory_usefulness_label": 3,
        "usefulness_tool_excerpt": 5,
    }

    deleted = await memory_admin_call("projects.delete", _actor(), body={"project": "/p"})
    assert deleted.body == {
        "deletedMemories": 1,
        "deletedLabels": 0,
        "deletedExcerpts": 0,
        "deletedRecallQueries": 0,
    }
    assert (await _remaining())["memory_injection_event"] == 2
    assert (await _remaining())["usefulness_tool_excerpt"] == 5


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch) -> Callable[..., MemoryExtension]:
    """Register one extension after every module is imported, so each test also proves that its
    hook is resolved when the caller runs and not when the module loads."""
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)

    def register_one(**hooks: Any) -> MemoryExtension:
        extension = MemoryExtension(**hooks)
        monkeypatch.setattr(extensions, "_registered", [extension])
        return extension

    return register_one


async def _delete(session: Any, model: Any, *predicates: Any) -> int:
    return (await session.execute(delete(model).where(*predicates))).rowcount


class _Eraser:
    """A provider that deletes the rows of the add-on tables the scope names, as an add-on would."""

    async def before_erasure(self, owner_id: str) -> None:
        return None

    async def erase_for_memories(
        self,
        session: Any,
        *,
        user_id: str,
        memory_ids: Any,
        event_ids: Any,
        protected_event_ids: Any,
    ) -> dict[str, int]:
        judged = MemoryUsefulnessJudgement
        deleted = await _delete(
            session,
            judged,
            judged.userId == user_id,
            or_(judged.memoryId.in_(memory_ids), judged.eventId.in_(event_ids)),
        )
        return {"memory_usefulness_judgement": deleted}

    async def erase_for_sessions(
        self, session: Any, *, user_id: str, project: str | None, session_ids: list[str]
    ) -> int:
        row = UsefulnessToolExcerpt
        return await _delete(
            session,
            row,
            row.userId == user_id,
            row.project == project,
            row.sessionId.in_(session_ids),
        )

    async def erase_project(self, session: Any, *, user_id: str, project: str | None) -> int:
        row = UsefulnessToolExcerpt
        return await _delete(session, row, row.userId == user_id, row.project == project)

    async def erase_user(self, session: Any, *, user_id: str) -> None:
        await _delete(session, UsefulnessToolExcerpt, UsefulnessToolExcerpt.userId == user_id)


class _Spy:
    """An erasure provider that records every call.

    With *inner* it then runs that provider, so the rows really go. Without it nothing is deleted
    and ``erase_project`` answers *excerpts*.
    """

    def __init__(
        self, calls: list[tuple[Any, ...]], *, inner: Any = None, excerpts: int = 0
    ) -> None:
        self.calls = calls
        self.inner = inner
        self.excerpts = excerpts
        self.in_transaction: list[bool] = []

    async def _ids(self, session: Any, scope: Any) -> list[int]:
        return sorted(await session.scalars(scope))

    async def before_erasure(self, owner_id: str) -> None:
        self.calls.append(("before_erasure", owner_id))
        if self.inner:
            await self.inner.before_erasure(owner_id)

    async def erase_for_memories(
        self,
        session: Any,
        *,
        user_id: str,
        memory_ids: Any,
        event_ids: Any,
        protected_event_ids: Any,
    ) -> dict[str, int]:
        self.in_transaction.append(session.in_transaction())
        self.calls.append(
            (
                "erase_for_memories",
                user_id,
                await self._ids(session, memory_ids),
                await self._ids(session, event_ids),
                await self._ids(session, protected_event_ids),
            )
        )
        if not self.inner:
            return {}
        return await self.inner.erase_for_memories(
            session,
            user_id=user_id,
            memory_ids=memory_ids,
            event_ids=event_ids,
            protected_event_ids=protected_event_ids,
        )

    async def erase_for_sessions(
        self, session: Any, *, user_id: str, project: str | None, session_ids: list[str]
    ) -> int:
        self.in_transaction.append(session.in_transaction())
        self.calls.append(("erase_for_sessions", user_id, project, list(session_ids)))
        if not self.inner:
            return 0
        return await self.inner.erase_for_sessions(
            session, user_id=user_id, project=project, session_ids=session_ids
        )

    async def erase_project(self, session: Any, *, user_id: str, project: str | None) -> int:
        self.in_transaction.append(session.in_transaction())
        self.calls.append(("erase_project", user_id, project))
        if not self.inner:
            return self.excerpts
        return await self.inner.erase_project(session, user_id=user_id, project=project)

    async def erase_user(self, session: Any, *, user_id: str) -> None:
        self.in_transaction.append(session.in_transaction())
        self.calls.append(("erase_user", user_id))
        if self.inner:
            await self.inner.erase_user(session, user_id=user_id)


class _FailingBefore(_Spy):
    async def before_erasure(self, owner_id: str) -> None:
        self.calls.append(("before_erasure", owner_id))
        raise RuntimeError("owner revocation failed")


class _FailAfter(_Spy):
    """Runs the in-tree deletes for one hook method, then raises, as a provider that fails late."""

    def __init__(self, calls: list[tuple[Any, ...]], *, fail_in: str) -> None:
        super().__init__(calls, inner=_Eraser())
        self.fail_in = fail_in
        self.deleted: Any = None

    async def _finish(self, name: str, result: Any) -> Any:
        if name == self.fail_in:
            self.deleted = result
            raise RuntimeError("provider failed after its deletes")
        return result

    async def erase_for_memories(self, session: Any, **scope: Any) -> dict[str, int]:
        return await self._finish(
            "erase_for_memories", await super().erase_for_memories(session, **scope)
        )

    async def erase_for_sessions(self, session: Any, **scope: Any) -> int:
        return await self._finish(
            "erase_for_sessions", await super().erase_for_sessions(session, **scope)
        )

    async def erase_project(self, session: Any, **scope: Any) -> int:
        return await self._finish("erase_project", await super().erase_project(session, **scope))


def _mark_transaction_open(
    monkeypatch: pytest.MonkeyPatch, module: Any, calls: list[tuple[Any, ...]]
) -> None:
    real = module.get_memory_sessionmaker

    def opened() -> Any:
        calls.append(("transaction_open",))
        return real()

    monkeypatch.setattr(module, "get_memory_sessionmaker", opened)


def _principal(user_id: str, *, consented: bool) -> PrincipalSnapshot:
    return PrincipalSnapshot(
        userId=user_id,
        enabled=True,
        approvedAt=None,
        role="member",
        orgId=None,
        memoryEnabled=True,
        memorySelfEnabled=True,
        memoryAdminEnabled=False,
        sessionContentOptIn=True,
        captureUnattributedEnabled=False,
        agentMemoryOptInAt=None,
        usefulnessJudgeOptInAt=_TS if consented else None,
        usefulnessJudgeEnabledAt=_TS if consented else None,
        usefulnessCrosscheckOptInAt=None,
        usefulnessJudgeEnabled=True,
    )


_SEEDED = {
    "session_memory": 4,
    "memory_injection_event": 4,
    "memory_usefulness_judgement": 4,
    "memory_usefulness_crosscheck": 4,
    "memory_usefulness_backfill_run": 2,
    "memory_usefulness_backfill_item": 4,
    "memory_usefulness_label": 3,
    "usefulness_tool_excerpt": 5,
}


async def _stored(*keys: str) -> dict[str, Any]:
    async with get_memory_sessionmaker()() as session:
        return await settings_store.get_many(session, keys)


async def test_knob_registration_adds_defaults_and_view_keys(
    db_engine: Any, register: Callable[..., MemoryExtension]
) -> None:
    """Before registration the key is unknown. After it the key survives normalization, a write,
    the audit filter and the settings view, and the derived row is stored with the write."""
    assert "memoryProbeKnob" not in knob_store.knob_snapshot()
    assert "memoryProbeKnob" not in await knob_store.set_knobs({"memoryProbeKnob": 9})
    assert await _stored("memoryProbeKnob") == {}
    knob_store.reset_for_testing()

    derived = MagicMock(return_value={"memoryProbeStamp": "stamp-1"})
    register(
        knobs=KnobRegistration(
            defaults={"memoryProbeKnob": 7},
            setting_keys=("memoryProbeKnob",),
            derived_writes=derived,
        )
    )
    assert knob_store.knob_snapshot()["memoryProbeKnob"] == 7
    assert knob_store._normalize({"memoryProbeKnob": 5})["memoryProbeKnob"] == 5
    assert knob_store._normalize({})["memoryProbeKnob"] == 7

    result = await memory_admin_call(
        "settings.put", _master_admin(), body={"updates": {"memoryProbeKnob": 9}, "resetKeys": []}
    )
    assert result.body["memoryProbeKnob"] == 9
    (event,) = result.audit
    assert (event.before, event.after) == ({"memoryProbeKnob": 7}, {"memoryProbeKnob": 9})
    derived.assert_called_once_with({"memoryProbeKnob": 9})
    assert await _stored("memoryProbeKnob", "memoryProbeStamp") == {
        "memoryProbeKnob": 9,
        "memoryProbeStamp": "stamp-1",
    }
    assert "memoryProbeStamp" not in knob_store.knob_snapshot()


async def test_erasure_hook_runs_on_session_erase(
    db_engine: Any, register: Callable[..., MemoryExtension], monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed_world()
    calls: list[tuple[Any, ...]] = []
    spy = _Spy(calls, inner=_Eraser())
    register(erasure=spy)
    _mark_transaction_open(monkeypatch, sessions_admin, calls)
    body = {"project": "/p", "sessionIds": ["s1"]}

    with monkeypatch.context() as conflict:
        conflict.setattr(
            sessions_admin,
            "other_project_sessions",
            AsyncMock(side_effect=SessionErasureConflict(count=2)),
        )
        with pytest.raises(MemoryAdminError) as refused:
            await memory_admin_call("sessions.erase", _actor(), body=body)
    assert refused.value.status_code == 409
    assert ("erase_for_sessions", "a", "/p", ["s1"]) in calls
    assert await _remaining() == _SEEDED, "a hook commit would have kept the deletes"

    calls.clear()
    spy.in_transaction.clear()
    erased = await memory_admin_call("sessions.erase", _actor(), body=body)
    assert calls == [
        ("before_erasure", "a"),
        ("transaction_open",),
        ("erase_for_memories", "a", [], [1], [3]),
        ("erase_for_memories", "a", [1], [1], [3]),
        ("erase_for_sessions", "a", "/p", ["s1"]),
    ]
    assert spy.in_transaction == [True, True, True]
    assert erased.body["deleted"]["usefulness_tool_excerpt"] == 1
    assert erased.body["deleted"]["memory_usefulness_judgement"] == 1
    assert (await _remaining())["usefulness_tool_excerpt"] == 4

    again = await memory_admin_call("sessions.erase", _actor(), body=body)
    assert again.body["deleted"]["usefulness_tool_excerpt"] == 0, "a provider adds its count key"


async def test_erasure_hook_runs_on_project_delete_and_principal_paths(
    db_engine: Any, register: Callable[..., MemoryExtension], monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed_world()
    calls: list[tuple[Any, ...]] = []
    spy = _Spy(calls, excerpts=42)
    register(erasure=spy)
    _mark_transaction_open(monkeypatch, projects_admin, calls)

    deleted = await memory_admin_call("projects.delete", _actor(), body={"project": "/p"})
    assert deleted.body["deletedExcerpts"] == 42
    assert deleted.body["deletedMemories"] == 2
    unattributed = await memory_admin_call("projects.delete", _actor(), body={"project": "(none)"})
    assert unattributed.body["deletedExcerpts"] == 42
    assert calls == [
        ("before_erasure", "a"),
        ("transaction_open",),
        ("erase_project", "a", "/p"),
        ("before_erasure", "a"),
        ("transaction_open",),
        ("erase_project", "a", None),
    ]
    assert (await _remaining())["usefulness_tool_excerpt"] == 5, "the hook owns the excerpt rows"

    calls.clear()
    spy.in_transaction.clear()
    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.upsert_principal(session, _principal("a", consented=True))
        assert calls == [], "a first mirror erases nothing"
        await principals.upsert_principal(session, _principal("a", consented=False))
        assert calls == [("erase_user", "a")], "a withdrawal erases the owner"
        await principals.delete_principal(session, "a")
        assert calls[1:] == [("erase_user", "a")], "a removal erases the owner"
        await principals.upsert_principal(session, _principal("b", consented=True))
        await principals.prune_orphans(session, user_ids=[], org_ids=[])
    assert calls[2:] == [("erase_user", "a"), ("erase_user", "b")], "a sweep erases each orphan"
    assert spy.in_transaction == [True] * 4


async def test_failing_before_erasure_aborts_erasure(
    db_engine: Any, register: Callable[..., MemoryExtension], monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed_world()
    calls: list[tuple[Any, ...]] = []
    register(erasure=_FailingBefore(calls, inner=_Eraser()))
    _mark_transaction_open(monkeypatch, sessions_admin, calls)
    _mark_transaction_open(monkeypatch, projects_admin, calls)

    with pytest.raises(RuntimeError, match="owner revocation failed"):
        await memory_admin_call(
            "sessions.erase", _actor(), body={"project": "/p", "sessionIds": ["s1"]}
        )
    with pytest.raises(RuntimeError, match="owner revocation failed"):
        await memory_admin_call("projects.delete", _actor(), body={"project": "/p"})
    with pytest.raises(RuntimeError, match="owner revocation failed"):
        await purge.purge_user(get_memory_sessionmaker(), "a")

    assert calls == [("before_erasure", "a")] * 3, "no transaction opened and no delete ran"
    assert await _remaining() == _SEEDED


@pytest.mark.parametrize(
    ("hook", "operation", "body"),
    [
        ("erase_for_memories", "sessions.erase", {"project": "/p", "sessionIds": ["s1"]}),
        ("erase_for_sessions", "sessions.erase", {"project": "/p", "sessionIds": ["s1"]}),
        ("erase_project", "projects.delete", {"project": "/p"}),
    ],
)
async def test_a_hook_that_fails_after_its_deletes_rolls_everything_back(
    db_engine: Any,
    register: Callable[..., MemoryExtension],
    hook: str,
    operation: str,
    body: dict[str, Any],
) -> None:
    await _seed_world()
    spy = _FailAfter([], fail_in=hook)
    register(erasure=spy)

    with pytest.raises(RuntimeError, match="provider failed after its deletes"):
        await memory_admin_call(operation, _actor(), body=body)

    deleted = spy.deleted if isinstance(spy.deleted, int) else sum(spy.deleted.values())
    assert deleted > 0, "the hook deleted rows before it failed"
    assert await _remaining() == _SEEDED


def test_knob_defaults_need_a_setting_key_each() -> None:
    with pytest.raises(ValueError, match=r"\['memoryHidden'\]"):
        KnobRegistration(
            defaults={"memoryShown": 1, "memoryHidden": 2}, setting_keys=("memoryShown",)
        )
    KnobRegistration(defaults={"memoryShown": 1}, setting_keys=("memoryShown", "memoryExtra"))


async def test_user_purge_revokes_first_and_still_drains_every_table(
    db_engine: Any, register: Callable[..., MemoryExtension]
) -> None:
    await _seed_world()
    calls: list[tuple[Any, ...]] = []
    register(erasure=_Spy(calls))

    report = await purge.purge_user(get_memory_sessionmaker(), "a")

    assert calls == [("before_erasure", "a"), *[("erase_user", "a")] * 3]
    assert report.failed_table is None
    assert report.deleted["usefulness_tool_excerpt"] == 4
    assert report.deleted["memory_usefulness_label"] == 2
    assert await _remaining() == {
        "session_memory": 1,
        "memory_injection_event": 1,
        "memory_usefulness_judgement": 1,
        "memory_usefulness_crosscheck": 1,
        "memory_usefulness_backfill_run": 2,
        "memory_usefulness_backfill_item": 1,
        "memory_usefulness_label": 1,
        "usefulness_tool_excerpt": 1,
    }


_PROVIDER_OWNED = (
    UsefulnessSettlement,
    MemoryUsefulnessLabel,
    MemoryUsefulnessJudgement,
    MemoryUsefulnessCrosscheck,
    MemoryUsefulnessBackfillItem,
    UsefulnessToolExcerpt,
)


async def _rows_per_owner() -> dict[str, Counter[str]]:
    async with get_memory_sessionmaker()() as session:
        return {
            model.__tablename__: Counter(await session.scalars(select(model.userId)))
            for model in _PROVIDER_OWNED
        }


async def test_user_purge_without_extension_erases_every_provider_owned_table_for_one_owner(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extensions, "_registered", [])
    await _seed_world()
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all([_settlement(1, "a", 1), _settlement(2, "a", 2), _settlement(3, "b", 4)])
    before = await _rows_per_owner()
    assert all(owners["a"] > 0 and owners["b"] > 0 for owners in before.values())

    report = await purge.purge_user(get_memory_sessionmaker(), "a")

    assert await _rows_per_owner() == {
        table: Counter(b=owners["b"]) for table, owners in before.items()
    }
    assert report.failed_table is None
    assert {table: report.deleted[table] for table in before} == {
        table: owners["a"] for table, owners in before.items()
    }


def _run_cli(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    return file


def test_config_validation_hook_aborts_db_upgrade(
    database: Path,
    register: Callable[..., MemoryExtension],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse() -> None:
        raise ValueError("bad value hunter2")

    register(config_validators=(refuse,))
    ensure = MagicMock(wraps=cli.ensure_memory_database)
    monkeypatch.setattr(cli, "ensure_memory_database", ensure)

    assert _run_cli("db", "upgrade") == 1

    ensure.assert_not_called()
    assert not database.exists()
    failure = capsys.readouterr().err
    assert "configuration check failed (ValueError)" in failure
    assert "hunter2" not in failure


def test_a_passing_config_validator_lets_db_upgrade_continue(
    database: Path,
    register: Callable[..., MemoryExtension],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    validator = MagicMock()
    register(config_validators=(validator,))
    ensure = MagicMock(wraps=cli.ensure_memory_database)
    monkeypatch.setattr(cli, "ensure_memory_database", ensure)

    assert _run_cli("db", "upgrade") == 0

    validator.assert_called_once_with()
    ensure.assert_called_once_with()
    assert database.exists()
    assert "memory: create_all (SQLite)" in capsys.readouterr().out


async def test_config_validation_hook_aborts_service_boot(
    make_service: ServiceFactory, register: Callable[..., MemoryExtension]
) -> None:
    passing, failing = MagicMock(), MagicMock(side_effect=ValueError("bad value"))
    register(config_validators=(passing, failing))

    with pytest.raises(ValueError, match="bad value"):
        await make_service()

    passing.assert_called_once_with()
    failing.assert_called_once_with()


async def _claim_run(db: Any, subject: str, run_id: str | None) -> Any:
    return await attempt_fence.claim(db.sm, **claim_kwargs(subject, run_id=run_id))


async def test_claim_with_a_run_is_refused_without_extension(
    fence_db: Any, clock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no extension no gate can admit a run, so a claim that names one is refused and leaves
    no trace. A claim without a run id never reaches a gate."""
    monkeypatch.setattr(extensions, "_registered", [])
    refused = await _claim_run(fence_db, "with-run", "any-run")
    assert (refused.status, refused.claim) == ("run_refused", None)
    assert await fence_db.fence("with-run") is None
    assert (await _claim_run(fence_db, "no-run", None)).status == "claimed"


async def test_claim_gate_extension_decides(
    fence_db: Any, clock: Any, register: Callable[..., MemoryExtension]
) -> None:
    gate = AsyncMock(return_value=True)
    register(admit_claim_run=gate)

    admitted = await _claim_run(fence_db, "admitted", "any-run")
    assert admitted.status == "claimed"
    (call,) = gate.await_args_list
    assert call.kwargs == {
        "run_id": "any-run",
        "user_id": "user-1",
        "reservation_usd": 0.25,
        "now_iso": clock.now_iso(),
    }

    gate.return_value = False
    refused = await _claim_run(fence_db, "refused", "any-run")
    assert (refused.status, refused.claim) == ("run_refused", None)
    assert await fence_db.fence("refused") is None

    gate.reset_mock()
    assert (await _claim_run(fence_db, "no-run", None)).status == "claimed"
    gate.assert_not_awaited()


def _excerpt_body() -> dict[str, Any]:
    return {"excerpts": [{"user_id": "u", "ts": _TS, "tool": "Bash", "excerpt": "build ok"}]}


async def test_excerpt_route_goes_through_the_hook(
    make_service: ServiceFactory, register: Callable[..., MemoryExtension]
) -> None:
    client = await make_service()
    capture = AsyncMock(return_value=CaptureExcerptsResult(3, {"policy": 1}))
    register(capture_excerpts=capture)

    response = await client.post("/v1/capture/excerpts", headers=AUTH, json=_excerpt_body())

    assert response.status_code == 200
    assert response.json() == {"accepted": 3, "dropped": {"policy": 1}}
    ((excerpts,),) = [call.args for call in capture.await_args_list]
    assert [(e.user_id, e.tool, e.excerpt) for e in excerpts] == [("u", "Bash", "build ok")]


async def test_capture_excerpts_without_extension_stores_nothing(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route stays and answers with the empty result, even for a user who consents."""
    client = await make_service()
    monkeypatch.setattr(extensions, "_registered", [])
    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.upsert_principal(session, _principal("u", consented=True))

    response = await client.post("/v1/capture/excerpts", headers=AUTH, json=_excerpt_body())

    assert response.status_code == 200
    assert response.json() == {"accepted": 0, "dropped": {}}
    async with get_memory_sessionmaker()() as session:
        assert await session.scalar(select(func.count()).select_from(UsefulnessToolExcerpt)) == 0
