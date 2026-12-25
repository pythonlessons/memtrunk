"""A read that fails for one user keeps only the parked turns of that user."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from sqlalchemy import event

from memtrunk_memory.repositories import parked_turns
from memtrunk_memory.shared.platform.engine import get_memory_engine
from memtrunk_memory.shared.platform.logs import logger
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import Sessionmaker

sm = coverage.sm

SECRET = "quasarmarker"


class Failure(Exception):
    pass


async def _parked_user(sm: Sessionmaker, user: str, *, loose: bool = False) -> list[int]:
    """One old turn of a closed project in the session of a parked job of *user*. With *loose* a
    turn with no project follows it."""
    session_id = f"s-{user}"
    await parked.switch(sm, on=False, user=user)
    values: dict[str, Any] = {"userId": user, "sessionId": session_id, "content": SECRET}
    ids = [await parked.turn(sm, **values)]
    if loose:
        ids.append(await parked.turn(sm, project=None, **values))
    await parked.park(sm, session_id, userId=user)
    return ids


@pytest.fixture
def warnings(monkeypatch) -> list[str]:
    lines: list[str] = []
    monkeypatch.setattr(logger, "warn", lambda message, *_a, **_k: lines.append(message))
    return lines


@pytest.fixture
def in_user_order(monkeypatch) -> None:
    monkeypatch.setattr(parked_turns.random, "sample", lambda users, _count: sorted(users))


@pytest.fixture
def fail_statements(sm) -> Iterator[Callable[[Callable[[str, tuple], bool]], list[tuple]]]:
    """Fail each statement that *fails* names. Return the parameters of the failed ones."""
    engine = get_memory_engine().sync_engine
    listeners = []

    def install(fails: Callable[[str, tuple], bool]) -> list[tuple]:
        failed: list[tuple] = []

        def listener(_conn, _cursor, statement, parameters, _context, _many) -> None:
            if fails(statement, tuple(parameters)):
                failed.append(tuple(parameters))
                raise Failure(f"statement timeout near {SECRET}")

        event.listen(engine, "before_cursor_execute", listener)
        listeners.append(listener)
        return failed

    yield install
    for listener in listeners:
        event.remove(engine, "before_cursor_execute", listener)


async def _sweep_fails(sm: Sessionmaker) -> None:
    """The sweep ends the work of the other users and then raises."""
    with pytest.raises(Failure):
        await parked.sweep(sm)


def _old_turns(statement: str) -> bool:
    return "GROUP BY consolidation_job.id" in statement


async def test_a_failed_read_of_one_user_leaves_the_others(sm, warnings, fail_statements) -> None:
    broken = await _parked_user(sm, "broken")
    healthy = await _parked_user(sm, "healthy")
    await parked.settings()
    fail_statements(lambda statement, params: _old_turns(statement) and "healthy" not in params)

    await _sweep_fails(sm)

    assert await parked.kept(sm, broken + healthy) == broken
    assert any("Failure" in line for line in warnings)
    assert not any(SECRET in line for line in warnings)


async def test_a_statement_for_all_users_that_fails_once_is_only_logged(
    sm, warnings, fail_statements
) -> None:
    ids = await _parked_user(sm, "u1") + await _parked_user(sm, "u2")
    await parked.settings()
    failed = fail_statements(
        lambda statement, params: _old_turns(statement) and not {"u1", "u2"} & set(params)
    )

    assert await parked.sweep(sm) == 2

    assert len(failed) == 1
    assert await parked.kept(sm, ids) == []
    assert any("Failure" in line for line in warnings)


async def test_the_sweep_raises_the_first_error(sm, monkeypatch, in_user_order) -> None:
    for name in ("u1", "u2"):
        await _parked_user(sm, name)
    await parked.settings()

    async def delete(session, *, user_id: str, **_kwargs: Any) -> int:
        raise Failure(user_id)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)

    with pytest.raises(Failure) as raised:
        await parked.sweep(sm)

    assert str(raised.value) == "u1"


async def test_a_failed_placing_pass_of_one_user_leaves_the_others(
    sm, monkeypatch, warnings
) -> None:
    broken = await _parked_user(sm, "broken", loose=True)
    healthy = await _parked_user(sm, "healthy", loose=True)
    await parked.settings()
    real = parked_turns.loose_places

    async def places(session, *, user_id: str, session_ids):
        if user_id == "broken":
            raise Failure(SECRET)
        return await real(session, user_id=user_id, session_ids=session_ids)

    monkeypatch.setattr(parked_turns, "loose_places", places)

    await _sweep_fails(sm)

    assert await parked.kept(sm, broken + healthy) == broken
    assert any("Failure" in line for line in warnings)
    assert not any(SECRET in line for line in warnings)


async def test_a_failed_delete_of_one_user_leaves_the_others(sm, monkeypatch, warnings) -> None:
    broken = await _parked_user(sm, "broken")
    healthy = await _parked_user(sm, "healthy")
    await parked.settings()
    real = parked_turns.delete_parked_turns

    async def delete(session, *, user_id: str, **kwargs: Any) -> int:
        if user_id == "broken":
            raise Failure(SECRET)
        return await real(session, user_id=user_id, **kwargs)

    monkeypatch.setattr(parked_turns, "delete_parked_turns", delete)

    await _sweep_fails(sm)

    assert await parked.kept(sm, broken + healthy) == broken
    assert not any(SECRET in line for line in warnings)


async def test_a_database_that_fails_each_read_ends_the_sweep(
    sm, warnings, fail_statements
) -> None:
    ids = await _parked_user(sm, "broken")
    await parked.settings()
    failed = fail_statements(lambda statement, _params: "FROM consolidation_job" in statement)

    await _sweep_fails(sm)

    assert len(failed) == 2
    assert await parked.kept(sm, ids) == ids
    assert not any(SECRET in line for line in warnings)


async def test_failures_in_a_row_end_the_reads(
    sm, monkeypatch, warnings, fail_statements, in_user_order
) -> None:
    for name in ("u1", "u2", "u3", "u4"):
        await _parked_user(sm, name)
    await parked.settings()
    monkeypatch.setattr(parked_turns, "_FAILURES_IN_A_ROW", 2)
    failed = fail_statements(lambda statement, _params: _old_turns(statement))

    await _sweep_fails(sm)

    assert len(failed) == 3


async def test_a_read_that_works_starts_the_count_again(
    sm, monkeypatch, warnings, fail_statements, in_user_order
) -> None:
    users = ("u1-bad", "u2-good", "u3-bad", "u4-good")
    ids = {name: await _parked_user(sm, name) for name in users}
    await parked.settings()
    monkeypatch.setattr(parked_turns, "_FAILURES_IN_A_ROW", 2)
    fail_statements(
        lambda statement, params: _old_turns(statement) and not {"u2-good", "u4-good"} & set(params)
    )

    await _sweep_fails(sm)

    left = await parked.kept(sm, [i for name in users for i in ids[name]])
    assert left == ids["u1-bad"] + ids["u3-bad"]


async def test_the_budget_of_the_sweep_ends_the_reads_after_a_failure(
    sm, monkeypatch, warnings, fail_statements
) -> None:
    await _parked_user(sm, "u1")
    await parked.settings()
    failed = fail_statements(lambda statement, _params: _old_turns(statement))

    failures: list[Exception] = []

    found = await parked_turns.old_parked_turns(
        sm, cutoff_iso=parked.NEWER, grace_cutoff_iso=None, deadline=0.0, failures=failures
    )

    assert found == []
    assert len(failed) == 1
    assert [type(exc) for exc in failures] == [Failure]


async def _only_the_loose_turn_waits(sm: Sessionmaker) -> None:
    """The turn of the project is read, so only the placing pass names the project of the turn
    with no project."""
    await parked.switch(sm, on=False, user="u1")
    await parked.turn(sm, userId="u1", sessionId="s-u1", consolidatedAt=parked.OLD)
    await parked.turn(sm, userId="u1", sessionId="s-u1", project=None)
    await parked.park(sm, "s-u1", userId="u1")


async def _old_turns_of(sm: Sessionmaker) -> list[parked_turns.OldTurns]:
    return await parked_turns.old_parked_turns(
        sm, cutoff_iso=parked.NEWER, grace_cutoff_iso=None, deadline=0.0, failures=[]
    )


async def test_the_read_of_old_turns_places_no_turn(sm, monkeypatch) -> None:
    await _only_the_loose_turn_waits(sm)
    monkeypatch.setattr(parked_turns, "loose_places", _cancelled)

    assert [(turns.project, turns.loose) for turns in await _old_turns_of(sm)] == [(None, True)]


async def _cancelled(*_args: Any, **_kwargs: Any) -> Any:
    raise asyncio.CancelledError


async def test_a_cancel_ends_the_read(sm, monkeypatch) -> None:
    await _only_the_loose_turn_waits(sm)
    monkeypatch.setattr(parked_turns, "loose_places", _cancelled)
    await parked.settings()

    with pytest.raises(asyncio.CancelledError):
        await parked.sweep(sm)


async def test_a_cancel_ends_the_delete(sm, monkeypatch) -> None:
    ids = await _parked_user(sm, "u1")
    await parked.settings()
    monkeypatch.setattr(parked_turns, "delete_parked_turns", _cancelled)

    with pytest.raises(asyncio.CancelledError):
        await parked.sweep(sm)

    assert await parked.kept(sm, ids) == ids
