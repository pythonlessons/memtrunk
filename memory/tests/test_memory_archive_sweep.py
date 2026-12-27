"""The settings of the archive and their effect on the retention sweep."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.admin.settings_view import memory_settings_view
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import (
    capture_inbox,
    erased_turns,
    session_memory,
    session_memory_archive,
)
from memtrunk_memory.shared import extensions, knob_store, settings_store
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.knob_defaults import MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.models import SessionMemory, SessionMemoryArchive
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.runtime_config import (
    archive_export_enabled,
    inactive_retention_days,
    retention_action,
)
from tests.test_memory_archive_batch import _archive, _live, _principal, _seed, _text, _turn
from tests.test_memory_retention_batches import MODES, _stamp

ACTION, DAYS, EXPORT = (
    "memoryRetentionAction",
    "memoryInactiveRetentionDays",
    "memoryArchiveExportEnabled",
)


def _store(**values: object) -> None:
    knob_store._cache = dict(values)
    knob_store._normalized_cache = None


async def _configure(mode: str, **extra: Any) -> None:
    async with get_memory_sessionmaker()() as session:
        for key, value in {
            "memoryRetentionDays": 1,
            "memoryRetentionMode": mode,
            "memoryConsolidationEnabled": False,
            **extra,
        }.items():
            await settings_store.upsert_key(session, key, value)
        await session.commit()
    await knob_store.reload()


@pytest.fixture(autouse=True)
def _no_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extensions, "_registered", [])


def test_the_shipped_defaults_keep_the_archive_closed() -> None:
    assert MEMORY_KNOB_DEFAULTS[ACTION] == "delete"
    assert MEMORY_KNOB_DEFAULTS[DAYS] == 0
    assert MEMORY_KNOB_DEFAULTS[EXPORT] is False


@pytest.mark.parametrize(
    ("stored", "effective"),
    [
        (None, "delete"),
        ("delete", "delete"),
        ("retain-inactive", "retain-inactive"),
        ("RETAIN-INACTIVE", "delete"),
        ("archive", "delete"),
        ("", "delete"),
        (True, "delete"),
        (1, "delete"),
        (["retain-inactive"], "delete"),
    ],
)
def test_the_retention_action_reads_a_stored_value_that_it_does_not_know_as_delete(
    stored: object, effective: str
) -> None:
    _store(**({} if stored is None else {ACTION: stored}))
    assert retention_action() == effective


@pytest.mark.parametrize(
    ("stored", "effective"),
    [
        (None, 0),
        (0, 0),
        (30, 30),
        (3650, 3650),
        (3651, 0),
        (-5, 0),
        ("30", 0),
        (True, 0),
        (30.0, 0),
    ],
)
def test_an_inactive_window_outside_the_range_or_not_an_int_keeps_the_archive(
    stored: object, effective: int
) -> None:
    _store(**({} if stored is None else {DAYS: stored}))
    assert inactive_retention_days() == effective


@pytest.mark.parametrize(
    ("stored", "effective"),
    [(None, False), (True, True), (False, False), (1, False), ("true", False), ("yes", False)],
)
def test_the_export_gate_opens_only_on_the_boolean_true(stored: object, effective: bool) -> None:
    _store(**({} if stored is None else {EXPORT: stored}))
    assert archive_export_enabled() is effective


def test_the_settings_view_shows_the_values_that_the_sweep_uses() -> None:
    stored = {ACTION: "archive-it", DAYS: 99999, EXPORT: True}
    _store(**stored)
    view = memory_settings_view(stored)
    assert (view[ACTION], view[DAYS], view[EXPORT]) == ("delete", 0, True)


def test_the_settings_view_lists_the_keys_with_their_defaults_when_nothing_is_stored() -> None:
    _store()
    view = memory_settings_view({})
    assert (view[ACTION], view[DAYS], view[EXPORT]) == ("delete", 0, False)


@pytest.mark.parametrize("mode", MODES)
async def test_the_sweep_archives_what_it_deletes_when_the_action_is_retain_inactive(
    db_engine, mode: str
) -> None:
    await _principal("a", opted_in=True)
    await _configure(mode, **{ACTION: "retain-inactive"})
    await _seed(_turn("old-1"), _turn("old-2"), _turn("new", days_ago=0))

    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 2

    assert sorted(_text(row) for row in await _archive()) == ["old-1", "old-2"]
    assert await _live() == {"new"}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("action", [None, "delete"])
async def test_the_sweep_archives_nothing_when_the_action_is_delete_or_unset(
    db_engine, mode: str, action: str | None
) -> None:
    await _principal("a", opted_in=True)
    await _configure(mode, **({} if action is None else {ACTION: action}))
    await _seed(_turn("old-1"), _turn("new", days_ago=0))

    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 1

    assert await _archive() == []
    assert await _live() == {"new"}


@pytest.mark.parametrize("mode", MODES)
async def test_a_held_memory_is_not_archived_by_the_sweep(
    db_engine, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    await _principal("a", opted_in=True)
    await _configure(mode, **{ACTION: "retain-inactive"})
    held_id, _other, _new = await _seed(_turn("held"), _turn("expired"), _turn("new", days_ago=0))
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(
        extensions,
        "_registered",
        [MemoryExtension(retention_hold=lambda: SessionMemory.id == held_id)],
    )

    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 1

    assert [_text(row) for row in await _archive()] == ["expired"]
    assert await _live() == {"held", "new"}


async def test_every_batch_of_a_long_sweep_archives_its_own_rows(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 2)
    await _configure("calendar-days", **{ACTION: "retain-inactive"})
    await _seed(*(_turn(f"old-{n}") for n in range(5)))

    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 5

    assert sorted(_text(row) for row in await _archive()) == [f"old-{n}" for n in range(5)]
    assert await _live() == set()


async def test_a_sweep_whose_archive_write_fails_raises_and_deletes_nothing(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    await _configure("calendar-days", **{ACTION: "retain-inactive"})
    await _seed(_turn("old-1"), _turn("old-2"))
    monkeypatch.setattr(session_memory, "_archive_row", lambda *a, **k: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        await enrichment.run_memory_sweep(get_memory_sessionmaker())

    assert await _live() == {"old-1", "old-2"}
    assert await _archive() == []


async def test_a_failing_archive_purge_does_not_skip_the_live_sweep_and_still_fails_the_tick(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure("calendar-days", **{DAYS: 30})
    await _seed(_turn("old"), _turn("new", days_ago=0))
    monkeypatch.setattr(session_memory_archive, "delete_older_than", lambda *a, **k: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        await enrichment.run_memory_sweep(get_memory_sessionmaker())

    assert await _live() == {"new"}


async def test_a_failed_read_of_a_place_deletes_no_archived_turn(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure("calendar-days", **{DAYS: 30})
    await _seed_archive(40, 1)

    async def broken(*_args: Any) -> set[str]:
        raise ZeroDivisionError

    monkeypatch.setattr(erased_turns, "_store_places", broken)

    with pytest.raises(ZeroDivisionError):
        await enrichment.run_memory_sweep(get_memory_sessionmaker())

    assert await _archived_ids() == [1]


async def test_a_failing_capture_sweep_skips_no_other_sweep_and_still_fails_the_tick(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure("calendar-days", **{DAYS: 30})
    await _seed(_turn("old"), _turn("new", days_ago=0))
    await _seed_archive(40, 1)

    async def broken(*_args: Any, **_kwargs: Any) -> int:
        raise ZeroDivisionError

    monkeypatch.setattr(capture_inbox, "delete_old", broken)

    with pytest.raises(ZeroDivisionError):
        await enrichment.run_memory_sweep(get_memory_sessionmaker())

    assert await _live() == {"new"}
    assert await _archived_ids() == []


async def test_each_failed_sweep_is_logged_by_its_error_type(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error of the live sweep replaces the two others, so each one is logged where it is
    caught."""
    await _configure("calendar-days", **{DAYS: 30})
    lines: list[str] = []
    monkeypatch.setattr(enrichment.logger, "warn", lambda line, *_a, **_k: lines.append(line))

    def raising(error: type[Exception]) -> Any:
        async def broken(*_args: Any, **_kwargs: Any) -> int:
            raise error("quasarmarker")

        return broken

    monkeypatch.setattr(capture_inbox, "delete_old", raising(ValueError))
    monkeypatch.setattr(session_memory_archive, "delete_older_than", raising(KeyError))
    monkeypatch.setattr(enrichment, "_sweep_live_memory", raising(ZeroDivisionError))

    with pytest.raises(ZeroDivisionError):
        await enrichment.run_memory_sweep(get_memory_sessionmaker())

    assert [line for line in lines if "sweep" in line] == [
        "[MemoryEnrichment] _sweep_capture_inbox failed: ValueError",
        "[MemoryEnrichment] _sweep_archive failed: KeyError",
    ]


async def _seed_archive(archived_days_ago: float, memory_id: int) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add(
            SessionMemoryArchive(
                memoryId=memory_id,
                userId="a",
                ts=_stamp(400),
                role="user",
                tier="working",
                archivedAt=_stamp(archived_days_ago),
            )
        )
        await session.commit()


async def _archived_ids() -> list[int]:
    async with get_memory_sessionmaker()() as session:
        return sorted(await session.scalars(select(SessionMemoryArchive.memoryId)))


@pytest.mark.parametrize("action", ["retain-inactive", "delete"])
async def test_the_sweep_deletes_archive_rows_older_than_the_inactive_window(
    db_engine, action: str
) -> None:
    await _configure("calendar-days", **{ACTION: action, DAYS: 30})
    await _seed_archive(40, 1)
    await _seed_archive(20, 2)

    await enrichment.run_memory_sweep(get_memory_sessionmaker())

    assert await _archived_ids() == [2]


async def test_zero_inactive_days_keep_the_archive_for_ever(db_engine) -> None:
    await _configure("calendar-days", **{ACTION: "retain-inactive", DAYS: 0})
    await _seed_archive(3000, 1)

    await enrichment.run_memory_sweep(get_memory_sessionmaker())

    assert await _archived_ids() == [1]


async def test_the_inactive_window_counts_from_archiving_not_from_the_memory_age(
    db_engine,
) -> None:
    await _principal("a", opted_in=True)
    await _configure("calendar-days", **{ACTION: "retain-inactive", DAYS: 30})
    await _seed(_turn("ancient", days_ago=900))

    await enrichment.run_memory_sweep(get_memory_sessionmaker())
    await enrichment.run_memory_sweep(get_memory_sessionmaker())

    assert [_text(row) for row in await _archive()] == ["ancient"]


async def test_the_archive_purge_runs_in_bounded_batches(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 2)
    await _configure("calendar-days", **{DAYS: 30})
    for memory_id in range(1, 8):
        await _seed_archive(40, memory_id)

    await enrichment.run_memory_sweep(get_memory_sessionmaker())
    assert len(await _archived_ids()) == 3

    await enrichment.run_memory_sweep(get_memory_sessionmaker())
    assert len(await _archived_ids()) == 0


async def test_an_invalid_memory_retention_window_still_lets_the_archive_age_out(
    db_engine,
) -> None:
    await _configure("calendar-days", memoryRetentionDays=0, **{DAYS: 30})
    await _seed_archive(40, 1)

    assert await enrichment.run_memory_sweep(get_memory_sessionmaker()) == 0

    assert await _archived_ids() == []
