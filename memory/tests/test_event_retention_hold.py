"""An add-on can hold injection events out of the age sweep through
``MemoryExtension.event_retention_hold``, and the sweep deletes no event while the stored event
window is unknown. A held event keeps its signals and its recall query. Erasure ignores the hold.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import ColumnElement, exists, false, func, select, true
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import aliased

from memtrunk_memory import service_workers
from memtrunk_memory.repositories import memory_injection_query, purge
from memtrunk_memory.shared import extensions, settings_store
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryInjectionEvent,
    MemoryInjectionQuery,
    MemoryInjectionSignal,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

# Older and newer than the default event window of 30 days.
OLD = 40
NEW = 1


def _days_ago(days: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _event(
    id: int, *, days: float = OLD, owner: str = "a", sid: str = "s", **extra: Any
) -> MemoryInjectionEvent:
    return MemoryInjectionEvent(
        id=id, userId=owner, sessionId=sid, ts=_days_ago(days), outcome="injected", **extra
    )


def _query(event_id: int, *, days: float = OLD, owner: str = "a") -> MemoryInjectionQuery:
    return MemoryInjectionQuery(
        eventId=event_id,
        userId=owner,
        createdAt=_days_ago(days),
        text="scrubbed query",
        chars=14,
        rawChars=14,
        capChars=100,
        truncated=False,
        sha256="0" * 64,
        version=1,
        path="eager",
        multiHop=False,
        timeWindow=False,
    )


def _full(
    id: int, *, days: float = OLD, owner: str = "a", sid: str = "s", **extra: Any
) -> tuple[Any, ...]:
    """One event with its signal and its recall query, all of the same age."""
    return (
        _event(id, days=days, owner=owner, sid=sid, **extra),
        MemoryInjectionSignal(eventId=id, memoryId=1, attributed=True, method="x"),
        _query(id, days=days, owner=owner),
    )


def _marker(sid: str, owner: str = "a") -> SessionMemory:
    ts = _days_ago(NEW)
    return SessionMemory(
        userId=owner, sessionId=sid, ts=ts, role="user", content="hold", enrichedAt=ts
    )


def _marked_sessions() -> ColumnElement[bool]:
    """A correlated EXISTS, as an add-on writes it: an event of a marked session is held."""
    return exists(
        select(SessionMemory.id).where(
            SessionMemory.userId == MemoryInjectionEvent.userId,
            SessionMemory.sessionId == MemoryInjectionEvent.sessionId,
            SessionMemory.content == "hold",
        )
    )


async def _seed(*rows: Any) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()


async def _store(**knobs: Any) -> None:
    """Store settings rows. The sweep reads them on its first tick."""
    async with get_memory_sessionmaker()() as session:
        for key, value in knobs.items():
            await settings_store.upsert_key(session, key, value)
        await session.commit()


async def _survivors() -> tuple[set[int], set[int], set[int]]:
    """The event ids that still have an event, a signal and a recall query."""
    async with get_memory_sessionmaker()() as session:
        events, signals, queries = [
            set(await session.scalars(select(column)))
            for column in (
                MemoryInjectionEvent.id,
                MemoryInjectionSignal.eventId,
                MemoryInjectionQuery.eventId,
            )
        ]
    return events, signals, queries


def _all(*ids: int) -> tuple[set[int], set[int], set[int]]:
    return set(ids), set(ids), set(ids)


def _register(monkeypatch: pytest.MonkeyPatch, *added: MemoryExtension) -> None:
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", list(added))


def _holding(predicate: Callable[[], Any], calls: list[int] | None = None) -> MemoryExtension:
    async def hold() -> Any:
        if calls is not None:
            calls.append(1)
        return predicate()

    return MemoryExtension(event_retention_hold=hold)


@pytest.fixture(autouse=True)
def small_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_workers, "_SWEEP_BATCH", 2)


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    lines: list[str] = []
    logger = SimpleNamespace(warn=lines.append, debug=lambda _line: None)
    monkeypatch.setattr(service_workers, "logger", logger)
    return lines


@pytest.mark.parametrize("registered", [False, True], ids=["no-add-on", "hold-returns-none"])
async def test_with_nothing_held_the_old_events_signals_and_queries_expire(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, registered: bool
) -> None:
    _register(monkeypatch, *([_holding(lambda: None)] if registered else []))
    await _seed(*_full(1), *_full(2), *_full(3), *_full(4, days=NEW))

    await service_workers._sweep_injection_events()

    assert await _survivors() == _all(4)


async def test_a_correlated_hold_keeps_its_events_and_their_signals_and_queries(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    _register(monkeypatch, _holding(_marked_sessions, calls))
    held, unheld = range(1, 6), range(6, 11)
    # The held rows are the oldest ones, and they fill more than two batches of two rows.
    await _seed(
        _marker("kept"),
        _marker("free", owner="b"),
        *(row for id in held for row in _full(id, days=OLD + 20, sid="kept")),
        *(row for id in unheld for row in _full(id, sid="free")),
    )

    await service_workers._sweep_injection_events()

    assert await _survivors() == _all(*held)
    assert len(calls) == 1


async def test_a_predicate_that_is_null_for_a_row_keeps_the_event_and_its_query(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, _holding(lambda: MemoryInjectionEvent.agentId == "held"))
    await _seed(*_full(1), *_full(2, agentId="other"), *_full(3, agentId="held"))

    await service_workers._sweep_injection_events()

    assert await _survivors() == _all(1, 3)


def _agent_is(agent: str) -> Any:
    """A correlated scalar subquery: true, false or NULL for an event, by its agent id."""
    other = aliased(MemoryInjectionEvent)
    query = select(other.agentId == agent).where(other.id == MemoryInjectionEvent.id)
    return query.scalar_subquery()


def _agent_is_not_free() -> ColumnElement[bool]:
    return ~func.coalesce(MemoryInjectionEvent.agentId == "free", false())


# Each predicate holds event 1 and event 3 of the next test, and not event 2. The two subquery
# forms are NULL for event 3.
_SHAPES = {
    "negated-function": _agent_is_not_free,
    "scalar-subquery": lambda: _agent_is("held"),
    "negated-scalar-subquery": lambda: ~_agent_is("free"),
}


@pytest.mark.parametrize("shape", list(_SHAPES))
async def test_a_negated_or_scalar_predicate_holds_the_same_events_and_queries(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    _register(monkeypatch, _holding(_SHAPES[shape]))
    await _seed(*_full(1, agentId="held"), *_full(2, agentId="free"), *_full(3))

    await service_workers._sweep_injection_events()

    assert await _survivors() == _all(1, 3)


async def test_the_query_delete_keeps_the_predicate_whole_on_postgresql() -> None:
    session = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(rowcount=0)))

    await memory_injection_query.delete_older_than(
        session, before_iso="x", limit=1, keep=_agent_is_not_free()
    )

    statement = session.execute.await_args.args[0]
    sql = str(statement.compile(dialect=postgresql.dialect()))
    # A function argument: no operator after the predicate can bind to a part of it.
    assert "coalesce(NOT coalesce(" in sql


async def test_the_query_of_a_held_event_outlives_the_capture_window(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _store(memoryCaptureRetentionDays=1)
    _register(monkeypatch, _holding(_marked_sessions))
    await _seed(_marker("kept"), *_full(1, days=10, sid="kept"), *_full(2, days=10, sid="free"))

    await service_workers._sweep_injection_events()

    assert await _survivors() == ({1, 2}, {1, 2}, {1})


async def test_only_a_query_of_a_held_event_of_the_same_user_is_held(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _store(memoryCaptureRetentionDays=1)
    _register(monkeypatch, _holding(true))
    await _seed(
        _event(1, days=NEW),
        _query(1, days=10),
        _query(1, days=10, owner="b"),
        _query(999, days=10),
    )

    await service_workers._sweep_injection_events()

    async with get_memory_sessionmaker()() as session:
        rows = await session.execute(
            select(MemoryInjectionQuery.userId, MemoryInjectionQuery.eventId)
        )
    assert [tuple(row) for row in rows] == [("a", 1)]


async def test_only_the_first_registered_hold_applies(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(
        monkeypatch,
        MemoryExtension(),
        _holding(lambda: MemoryInjectionEvent.id == 1),
        _holding(lambda: MemoryInjectionEvent.id == 2),
    )
    await _seed(*_full(1), *_full(2))

    await service_workers._sweep_injection_events()

    assert await _survivors() == _all(1)


async def test_a_hold_that_raises_deletes_nothing_and_logs_the_type_only(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, warnings: list[str]
) -> None:
    def fail() -> None:
        raise RuntimeError("sentinel-secret-text")

    _register(monkeypatch, _holding(fail))
    await _seed(*_full(1), *_full(2))

    await service_workers._sweep_injection_events()

    assert await _survivors() == _all(1, 2)
    (warning,) = warnings
    assert "RuntimeError" in warning and "sentinel" not in warning


@pytest.mark.filterwarnings("ignore:Bitwise inversion:DeprecationWarning")
@pytest.mark.parametrize("value", [True, False, "held"], ids=["true", "false", "str"])
async def test_a_hold_that_returns_no_predicate_deletes_nothing(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, value: Any
) -> None:
    _register(monkeypatch, _holding(lambda: value))
    await _seed(*_full(1), *_full(2))

    with pytest.raises((ArgumentError, TypeError)):
        await service_workers._sweep_injection_events()

    assert await _survivors() == _all(1, 2)


async def test_unloadable_settings_delete_no_event_that_a_stored_window_keeps(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, warnings: list[str]
) -> None:
    await _store(memoryInjectionEventRetentionDays=365)
    monkeypatch.setattr(settings_store, "get_all", AsyncMock(side_effect=RuntimeError("down")))
    await _seed(*_full(1, days=90), *_full(2, days=400))

    await service_workers._sweep_injection_events()

    assert await _survivors() == _all(1, 2)
    assert warnings == []


@pytest.mark.parametrize("days", [0, -1, "30", True], ids=["zero", "negative", "str", "bool"])
async def test_an_unusable_stored_event_window_deletes_no_event_and_warns(
    db_engine: Any, warnings: list[str], days: Any
) -> None:
    await _store(memoryInjectionEventRetentionDays=days)
    await _seed(*_full(1, days=90), *_full(2, days=NEW))

    await service_workers._sweep_injection_events()

    assert await _survivors() == _all(1, 2)
    (warning,) = warnings
    assert "event prune skipped" in warning and str(days) not in warning


@pytest.mark.parametrize(("window", "kept"), [(5, {3}), (365, {1, 2, 3})])
async def test_the_stored_window_decides_which_events_expire(
    db_engine: Any, window: int, kept: set[int]
) -> None:
    await _store(memoryInjectionEventRetentionDays=window, memoryCaptureRetentionDays=3650)
    await _seed(_event(1, days=90), _event(2, days=6), _event(3, days=NEW), _event(4, days=400))

    await service_workers._sweep_injection_events()

    events, _signals, _queries = await _survivors()
    assert events == kept


async def test_a_user_purge_removes_held_events_signals_and_queries(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register(monkeypatch, _holding(true))
    await _seed(*_full(1), *_full(2), *_full(3, owner="b"))
    await service_workers._sweep_injection_events()
    assert await _survivors() == _all(1, 2, 3)

    report = await purge.purge_user(get_memory_sessionmaker(), "a")

    assert report.failed_table is None
    assert await _survivors() == _all(3)


def test_the_getter_answers_none_without_a_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    _register(monkeypatch)
    assert extensions.get_event_retention_hold() is None
    _register(monkeypatch, MemoryExtension())
    assert extensions.get_event_retention_hold() is None
    _register(monkeypatch, _holding(true))
    monkeypatch.setenv(extensions.ENV_VAR, "off")
    assert extensions.get_event_retention_hold() is None
