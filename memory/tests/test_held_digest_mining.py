"""Digests that a closed switch holds back take no place in the batch of the mining stage.

They stay unmarked, so a later run mines them after the switch opens. The tests drive the real
mining stage with the helpers of ``test_mining_spend``.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import update

from memtrunk_memory.ingestion import consolidation, consolidation_memory_gate
from memtrunk_memory.repositories import principals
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
