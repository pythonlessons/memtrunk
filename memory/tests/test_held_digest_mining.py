"""Digests that a closed switch holds back take no place in the batch of the mining stage.

They stay unmarked, so a later run mines them after the switch opens. The tests drive the real
mining stage with the helpers of ``test_mining_spend``.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import update

from memtrunk_memory.ingestion import consolidation, consolidation_memory_gate, mining_spend
from memtrunk_memory.repositories import principals, session_memory
from memtrunk_memory.shared.models import MemoryPrincipal
from tests.erase_race_support import PROJECT, USER, Sessionmaker, add_row, allow_deep
from tests.held_call_support import WITHDRAWALS, add_principal
from tests.settings_support import enable_auth
from tests.test_failed_digest_spend import sm  # noqa: F401 (fixture)
from tests.test_mining_spend import (
    DIGEST_TEXT,
    OTHER_USER,
    THIRD_PROJECT,
    _digest,
    _mine,
    _serve,
    _unmined,
)

ONE_GROUP = ["facts", "procedures"]


async def _closed(sm: Sessionmaker, *, minute: int = 0) -> int:
    """A digest of a project whose Deep switch is not open."""
    return await add_row(
        sm,
        userId=USER,
        ts=f"2020-01-01T00:{minute:02d}:00.000Z",
        content=DIGEST_TEXT,
        project=THIRD_PROJECT,
    )


@pytest.mark.parametrize("step", [1, 0], ids=["own_times", "one_time"])
@pytest.mark.parametrize("owner", [OTHER_USER, USER], ids=["other_user", "same_user"])
async def test_digests_of_a_closed_project_do_not_fill_the_batch(
    sm, monkeypatch, owner: str, step: int
) -> None:
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 2)
    held = [await _closed(sm, minute=n * step) for n in range(3)]
    await _digest(sm, owner, minute=5 * step)
    server = _serve(monkeypatch)

    await _mine(sm)

    assert server.calls == ONE_GROUP
    assert await _unmined(sm) == held

    await allow_deep(sm, USER, THIRD_PROJECT)
    await _mine(sm)

    assert await _unmined(sm) == held[2:]


async def test_the_batch_holds_no_more_than_its_limit(sm, monkeypatch) -> None:
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 2)
    held = await _closed(sm)
    open_ids = [await _digest(sm, minute=minute) for minute in range(1, 4)]
    _serve(monkeypatch)

    await _mine(sm)

    assert await _unmined(sm) == [held, open_ids[2]]


async def test_digests_of_a_memory_off_user_do_not_fill_the_batch(sm, monkeypatch) -> None:
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 2)
    held = [await _digest(sm, minute=minute) for minute in range(3)]
    await _digest(sm, OTHER_USER, minute=5)
    await add_principal(sm)
    await WITHDRAWALS["user"](sm)
    server = _serve(monkeypatch)
    enable_auth(monkeypatch)

    await _mine(sm)

    assert server.calls == ONE_GROUP
    assert await _unmined(sm) == held

    async with sm() as session, session.begin():
        await session.execute(update(MemoryPrincipal).values(memorySelfEnabled=True))
    await _mine(sm)

    assert await _unmined(sm) == held[2:]


async def test_a_failed_memory_lookup_on_a_later_page_mines_nothing(sm, monkeypatch) -> None:
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 2)
    ids = [await _closed(sm), await _digest(sm, minute=1), await _digest(sm, OTHER_USER, minute=2)]
    server = _serve(monkeypatch)
    enable_auth(monkeypatch)
    real = principals.hard_off_user_ids

    async def fails_for_the_second_page(session: Any, user_ids: Any) -> set[str]:
        if OTHER_USER in user_ids:
            raise RuntimeError("read failed")
        return await real(session, user_ids)

    monkeypatch.setattr(principals, "hard_off_user_ids", fails_for_the_second_page)

    await _mine(sm)

    assert server.calls == []
    assert await _unmined(sm) == ids


async def test_a_failed_switch_read_runs_one_time_and_holds_back_no_one(sm, monkeypatch) -> None:
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 2)
    unread = [await _digest(sm, minute=minute) for minute in range(5)]
    await _digest(sm, OTHER_USER, minute=7, project=PROJECT)
    server = _serve(monkeypatch)
    real, reads = consolidation_memory_gate.load_deep_scope, []

    async def one_user_fails(session: Any, user_id: str) -> Any:
        if user_id == USER:
            reads.append(user_id)
            raise RuntimeError("read failed")
        return await real(session, user_id)

    monkeypatch.setattr(consolidation_memory_gate, "load_deep_scope", one_user_fails)

    await _mine(sm)

    assert reads == [USER]
    assert server.calls == ONE_GROUP
    assert await _unmined(sm) == unread


def _periodic_worker(monkeypatch: pytest.MonkeyPatch, *, pages: int) -> list[int]:
    """Run the ticks as the periodic worker does, with a batch of 2 and *pages* pages in a call.
    Returns a list that gets one entry for each page read."""
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 2)
    monkeypatch.setattr(consolidation, "_task", object())
    monkeypatch.setattr(mining_spend, "_MAX_PAGES", pages)
    monkeypatch.setattr(mining_spend, "_resume_after", None)
    real, reads = session_memory.get_unconsumed_digests, []

    async def counted(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        reads.append(1)
        return await real(*args, **kwargs)

    monkeypatch.setattr(session_memory, "get_unconsumed_digests", counted)
    return reads


async def test_held_digests_beyond_the_page_bound_do_not_hold_back_another_user(
    sm, monkeypatch
) -> None:
    reads = _periodic_worker(monkeypatch, pages=2)
    held = [await _closed(sm, minute=minute) for minute in range(9)]
    await _digest(sm, OTHER_USER, minute=20)
    server = _serve(monkeypatch)

    for _ in range(2):
        reads.clear()
        await _mine(sm)
        assert (len(reads), server.calls) == (2, [])
    reads.clear()
    await _mine(sm)

    assert (len(reads), server.calls) == (2, ONE_GROUP)
    assert await _unmined(sm) == held


async def test_a_full_batch_moves_the_position_to_its_last_digest(sm, monkeypatch) -> None:
    _periodic_worker(monkeypatch, pages=2)
    held = [await _closed(sm, minute=minute) for minute in range(5)]
    open_ids = [await _digest(sm, OTHER_USER, minute=minute) for minute in range(10, 13)]
    _serve(monkeypatch)
    await _mine(sm)
    start = mining_spend._resume_after
    assert start is not None and start[1] == held[3]

    # The second page holds two open digests, and only the first one fits in the batch.
    await _mine(sm)

    assert mining_spend._resume_after == ("2020-01-01T00:11:00.000Z", open_ids[1])
    assert await _unmined(sm) == [*held, open_ids[2]]
    await _mine(sm)
    assert await _unmined(sm) == held


def _keep_all_digests(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """Stub both mining stages so that they consume no digest. Returns a list that gets the ids of
    each group that a stage receives."""
    groups: list[list[int]] = []

    async def keeps(_: Any, digests: list[dict[str, Any]], *, retry: set[int], paid: Any) -> int:
        if digests:
            groups.append([digest["id"] for digest in digests])
        retry.update(digest["id"] for digest in digests)
        return 0

    monkeypatch.setattr(consolidation, "consolidate_episodic_to_semantic", keeps)
    monkeypatch.setattr(consolidation, "consolidate_to_procedural", keeps)
    return groups


async def test_an_unconsumed_full_batch_does_not_stop_the_read(sm, monkeypatch) -> None:
    _periodic_worker(monkeypatch, pages=1)
    held = [await _closed(sm, minute=minute) for minute in range(2)]
    open_ids = [await _digest(sm, OTHER_USER, minute=minute) for minute in range(10, 12)]
    _serve(monkeypatch)
    groups = _keep_all_digests(monkeypatch)
    # The first call moves the position past the held digests. The second one fills the batch.
    await _mine(sm)
    await _mine(sm)
    assert groups == [open_ids]

    await allow_deep(sm, USER, THIRD_PROJECT)
    for _ in range(3):
        await _mine(sm)

    assert held in groups
    assert await _unmined(sm) == [*held, *open_ids]


async def test_the_end_of_the_rows_starts_again_at_the_oldest_digest(sm, monkeypatch) -> None:
    _periodic_worker(monkeypatch, pages=2)
    held = [await _closed(sm, minute=minute) for minute in range(5)]
    _serve(monkeypatch)
    await _mine(sm)
    await _mine(sm)
    assert mining_spend._resume_after is None

    await allow_deep(sm, USER, THIRD_PROJECT)
    await _mine(sm)

    assert await _unmined(sm) == held[2:]


async def test_a_run_with_no_periodic_worker_reads_all_pages_in_one_call(sm, monkeypatch) -> None:
    reads = _periodic_worker(monkeypatch, pages=1)
    monkeypatch.setattr(consolidation, "_task", None)
    # A position behind all rows. A call that reads it finds no digest.
    behind = ("9999-01-01T00:00:00.000Z", 0)
    monkeypatch.setattr(mining_spend, "_resume_after", behind)
    held = [await _closed(sm, minute=minute) for minute in range(9)]
    await _digest(sm, OTHER_USER, minute=20)
    server = _serve(monkeypatch)

    await _mine(sm)

    assert (len(reads), server.calls) == (6, ONE_GROUP)
    assert await _unmined(sm) == held
    assert mining_spend._resume_after == behind


async def test_a_failed_memory_lookup_keeps_the_position(sm, monkeypatch) -> None:
    _periodic_worker(monkeypatch, pages=2)
    await _closed(sm)
    before = ("2019-01-01T00:00:00.000Z", 0)
    monkeypatch.setattr(mining_spend, "_resume_after", before)

    async def fails(*_: Any) -> tuple[set[str], Exception]:
        return set(), RuntimeError("read failed")

    monkeypatch.setattr(mining_spend, "memory_off_verdict", fails)

    assert await mining_spend.minable_digests(sm, limit=2, bounded=True) == []

    assert mining_spend._resume_after == before
