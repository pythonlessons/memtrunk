"""An add-on can hold memories out of the retention sweep through ``MemoryExtension.retention_hold``.

Core knows nothing about why a row is held. With no hold registered the sweep expires every
sweepable row, as before.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.exc import ArgumentError

from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared import extensions, knob_store, settings_store
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

MODES = ["active-days", "calendar-days"]


def _stamp(days_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _turn(content: str, *, days_ago: float, **extra: Any) -> SessionMemory:
    return SessionMemory(
        userId="a",
        project="/p",
        sessionId=None,
        ts=_stamp(days_ago),
        tier="working",
        role="user",
        content=content,
        enrichedAt=_stamp(days_ago),
        **extra,
    )


async def _configure(mode: str) -> None:
    async with get_memory_sessionmaker()() as session:
        for key, value in {
            "memoryRetentionDays": 1,
            "memoryRetentionMode": mode,
            "memoryConsolidationEnabled": False,
        }.items():
            await settings_store.upsert_key(session, key, value)
        await session.commit()
    await knob_store.reload()


async def _seed(*rows: SessionMemory) -> dict[str, int]:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()
        return {row.content: row.id for row in rows}


async def _contents() -> set[str]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(SessionMemory.content)))


def _register(monkeypatch: pytest.MonkeyPatch, extension: MemoryExtension) -> None:
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [extension])


def _hold_ids(monkeypatch: pytest.MonkeyPatch, held: set[int]) -> None:
    _register(monkeypatch, MemoryExtension(retention_hold=lambda: SessionMemory.id.in_(held)))


@pytest.mark.parametrize("mode", MODES)
async def test_a_held_memory_survives_the_sweep_and_the_others_expire(
    db_engine, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    await _configure(mode)
    ids = await _seed(
        _turn("held", days_ago=10),
        _turn("expired", days_ago=10),
        _turn("also-expired", days_ago=10),
        _turn("new", days_ago=0),
    )
    _hold_ids(monkeypatch, {ids["held"]})
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 2
    assert await _contents() == {"held", "new"}


@pytest.mark.parametrize("mode", MODES)
async def test_a_sweep_with_no_hold_expires_every_sweepable_row(
    db_engine, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(extensions, "_registered", [])
    await _configure(mode)
    await _seed(_turn("old-1", days_ago=10), _turn("old-2", days_ago=10), _turn("new", days_ago=0))
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 2
    assert await _contents() == {"new"}


async def test_held_rows_do_not_fill_the_batch(db_engine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 2)
    await _configure("calendar-days")
    ids = await _seed(
        *(_turn(f"held-{n}", days_ago=10) for n in range(4)),
        *(_turn(f"old-{n}", days_ago=10) for n in range(3)),
    )
    _hold_ids(monkeypatch, {ids[f"held-{n}"] for n in range(4)})
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 3
    assert await _contents() == {f"held-{n}" for n in range(4)}


async def test_a_hold_that_is_null_for_a_row_keeps_the_row(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure("calendar-days")
    await _seed(_turn("old", days_ago=10, lastAccessedAt=None), _turn("new", days_ago=0))
    extension = MemoryExtension(retention_hold=lambda: SessionMemory.consolidatedAt > "x")
    _register(monkeypatch, extension)
    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 0
    assert await _contents() == {"old", "new"}


async def test_a_hold_never_limits_erasure(db_engine, monkeypatch: pytest.MonkeyPatch) -> None:
    ids = await _seed(_turn("held-project", days_ago=10), _turn("held-null", days_ago=10))
    _hold_ids(monkeypatch, set(ids.values()))
    async with get_memory_sessionmaker()() as session:
        assert await session_memory.delete_by_project(session, user_id="a", project="/p") == 2
        await session.commit()
    assert await _contents() == set()


async def test_the_getter_answers_none_without_an_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(extensions, "_registered", [])
    assert extensions.get_retention_hold() is None


def _raising_hold() -> Any:
    raise RuntimeError("hold failed")


@pytest.mark.filterwarnings("ignore:Bitwise inversion:DeprecationWarning")
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("provider", "error"),
    [
        (_raising_hold, RuntimeError),
        (lambda: None, TypeError),
        (lambda: True, (ArgumentError, TypeError)),
        (lambda: False, (ArgumentError, TypeError)),
        (lambda: "held", TypeError),
    ],
    ids=["raises", "none", "true", "false", "str"],
)
async def test_a_hold_provider_that_fails_or_returns_no_predicate_deletes_nothing(
    db_engine,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    provider: Any,
    error: type[Exception] | tuple[type[Exception], ...],
) -> None:
    await _configure(mode)
    await _seed(_turn("old-1", days_ago=10), _turn("old-2", days_ago=10), _turn("new", days_ago=0))
    _register(monkeypatch, MemoryExtension(retention_hold=provider))
    with pytest.raises(error):
        await enrichment.run_memory_sweep(get_memory_sessionmaker())
    assert await _contents() == {"old-1", "old-2", "new"}
