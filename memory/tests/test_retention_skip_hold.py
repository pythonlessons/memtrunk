"""The retention skip runs while an extension registers a retention hold."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from collections.abc import Callable

import pytest
from sqlalchemy import ColumnElement, or_, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import aliased

from memtrunk_memory.ingestion import enrichment, enrichment_backlog_cache
from memtrunk_memory.repositories import retention_skip, stats
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import MemoryCaptureTurn, SessionMemory
from tests import enrichment_retention_support as aged
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.enrichment_retention_support import NEW_SESSION
from tests.erase_race_support import PROJECT, USER, Sessionmaker
from tests.test_memory_retention_hold import _register

sm = coverage.sm

Predicate = Callable[[], ColumnElement[bool]]

COVERED = "covered-user"


async def _settings(mode: str = "calendar-days") -> None:
    # A calendar window of 3 days keeps each turn of these tests days away from its edge. One
    # active day is enough, because the edge of that mode follows the days of the stored rows.
    await aged.settings(mode, memoryRetentionDays=3 if mode == "calendar-days" else 1)


async def _anchor(sm: Sessionmaker, *users: str) -> None:
    """A new row for each user, so that each scope has an active day."""
    for user in users:
        await aged.capture(sm, f"new turn of {user}", 0, user=user, session_id=NEW_SESSION)
    await aged.tick(sm)
    retention_skip.forget()


def _by_id() -> ColumnElement[bool]:
    return SessionMemory.id == 0


def _of_covered_user() -> ColumnElement[bool]:
    return SessionMemory.userId == COVERED


def _turns_of_covered_user() -> ColumnElement[bool]:
    return MemoryCaptureTurn.userId == COVERED


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_hold_by_row_id_keeps_the_row_and_no_deleted_row_comes_again(
    sm, monkeypatch, mode: str
) -> None:
    await aged.settings(mode, memoryRetentionDays=36500)
    await aged.capture(sm, "held", 10)
    await aged.capture(sm, "expired", 10)
    await _anchor(sm, USER)
    kept = {"held", f"new turn of {USER}"}
    async with sm() as session:
        held = await session.scalar(select(SessionMemory.id).where(SessionMemory.content == "held"))
    _register(monkeypatch, MemoryExtension(retention_hold=lambda: SessionMemory.id == held))
    await _settings(mode)

    assert await enrichment.run_memory_sweep(sm) == 1
    await aged.capture(sm, "old turn with no row", 11)
    await aged.tick(sm)
    assert await aged.rows(sm) == kept

    assert await enrichment.run_memory_sweep(sm) == 0
    assert await aged.rows(sm) == kept


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_covered_turn_gets_its_row_and_the_sweep_keeps_it(
    sm, monkeypatch, mode: str
) -> None:
    extension = MemoryExtension(
        retention_hold=_of_covered_user, retention_hold_turns=_turns_of_covered_user
    )
    _register(monkeypatch, extension)
    await _settings(mode)
    await _anchor(sm, USER, COVERED)
    await aged.capture(sm, "covered old turn", 10, user=COVERED)
    await aged.capture(sm, "other old turn", 10)
    made = {f"new turn of {USER}", f"new turn of {COVERED}", "covered old turn"}

    await aged.tick(sm)
    assert await aged.rows(sm) == made

    assert await enrichment.run_memory_sweep(sm) == 0
    await aged.tick(sm)
    assert await aged.rows(sm) == made


def _origin() -> ColumnElement[bool]:
    return MemoryCaptureTurn.originClass == "kept"


def _origin_or_session() -> ColumnElement[bool]:
    return or_(MemoryCaptureTurn.originClass == "kept", MemoryCaptureTurn.sessionId == "s-kept")


def _origin_of_a_stored_session() -> ColumnElement[bool]:
    row = aliased(SessionMemory)
    return (
        select(row.id)
        .where(row.sessionId == MemoryCaptureTurn.sessionId, row.content == "anchor of s-kept")
        .exists()
    )


@pytest.mark.parametrize(
    ("predicate", "kept"),
    [
        (_origin, {"kept origin", "no origin"}),
        (lambda: ~_origin(), {"other origin", "no origin", "kept session"}),
        (_origin_or_session, {"kept origin", "no origin", "kept session"}),
        (_origin_of_a_stored_session, {"kept session"}),
        (lambda: ~_origin_of_a_stored_session(), {"kept origin", "other origin", "no origin"}),
    ],
    ids=["comparison", "negated_comparison", "or", "exists", "not_exists"],
)
async def test_the_turn_predicate_selects_the_old_turns_and_a_null_keeps_one(
    sm, monkeypatch, predicate: Predicate, kept: set[str]
) -> None:
    _register(monkeypatch, MemoryExtension(retention_hold=_by_id, retention_hold_turns=predicate))
    await _settings()
    await aged.capture(sm, "anchor of s-kept", 0, session_id="s-kept")
    await aged.tick(sm)
    await aged.capture(sm, "kept origin", 10, originClass="kept")
    await aged.capture(sm, "other origin", 10, originClass="other")
    await aged.capture(sm, "no origin", 10)
    await aged.capture(sm, "kept session", 10, session_id="s-kept", originClass="other")

    assert await enrichment_backlog_cache.get_enrichment_backlog(sm) == len(kept)
    assert await stats.awaiting_embedding_by_project(sm, user_id=USER) == {PROJECT: len(kept)}
    await aged.tick(sm)

    assert await aged.rows(sm) - {"anchor of s-kept"} == kept


@pytest.mark.parametrize(
    "predicate",
    [lambda: ~MemoryCaptureTurn.retentionExempt, lambda: ~_origin_of_a_stored_session()],
    ids=["column", "exists"],
)
async def test_the_turn_predicate_stays_whole_before_is_on_postgresql(
    sm, monkeypatch, predicate: Predicate
) -> None:
    _register(monkeypatch, MemoryExtension(retention_hold=_by_id, retention_hold_turns=predicate))
    await _settings()

    condition = await retention_skip.deleted_by_retention(sm)

    sql = str(condition.compile(dialect=postgresql.dialect()))
    assert "coalesce(NOT " in sql
    assert ", true) IS false" in sql


def _raising() -> ColumnElement[bool]:
    raise RuntimeError("turn predicate failed")


@pytest.mark.parametrize("predicate", [_raising, lambda: None], ids=["raises", "none"])
async def test_a_turn_predicate_that_fails_skips_no_turn(
    sm, monkeypatch, predicate: Predicate
) -> None:
    _register(monkeypatch, MemoryExtension(retention_hold=_by_id, retention_hold_turns=predicate))
    await _settings()
    await aged.capture(sm, "old turn", 10)

    await aged.tick(sm)

    assert await aged.rows(sm) == {"old turn"}


def _all_turns() -> ColumnElement[bool]:
    return MemoryCaptureTurn.id > 0


HOLD = MemoryExtension(retention_hold=_by_id)
TURNS = MemoryExtension(retention_hold_turns=_all_turns)
BOTH = MemoryExtension(retention_hold=_by_id, retention_hold_turns=_all_turns)


@pytest.mark.parametrize(
    ("registered", "made"),
    [
        ([HOLD, BOTH], set()),
        ([HOLD, TURNS], set()),
        ([TURNS, HOLD], set()),
        ([TURNS], set()),
        ([MemoryExtension(), BOTH], {"old turn"}),
        ([TURNS, BOTH], {"old turn"}),
    ],
    ids=[
        "second_hold_and_turns",
        "second_turns",
        "turns_before_the_hold",
        "turns_with_no_hold",
        "first_extension_has_no_hold",
        "first_extension_has_turns_only",
    ],
)
async def test_the_turn_predicate_counts_only_for_the_hold_that_applies(
    sm, monkeypatch, registered: list[MemoryExtension], made: set[str]
) -> None:
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", registered)
    await _settings()
    await aged.capture(sm, "old turn", 10)

    await aged.tick(sm)

    assert await aged.rows(sm) == made
