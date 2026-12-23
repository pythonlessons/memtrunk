"""Changes and failures that happen while a tick with the backlog cursor selects its turns."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.ingestion import backlog_cursor, enrichment
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.repositories.principals import upsert_principal
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import PrincipalSnapshot, ProjectStateSnapshot
from tests.test_enrichment_backlog_cursor import (  # noqa: F401
    _ENV,
    _SHORT,
    _STEP,
    _boom,
    _Clock,
    _cursor,
    _enrich,
    _project,
    _recent,
    _settle,
    _tick,
    _turn,
    _worker,
    clock,
)
from tests.settings_support import reset_settings_caches


@pytest.mark.parametrize("name", ["first_enrichable_turn_id", "_read_rules"])
async def test_a_failed_cursor_query_does_not_hold_the_tick_back(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    await _turn(1)
    await _enrich(1)
    await _settle(clock)
    await _turn(2, content=_SHORT)
    await _turn(3)
    clock.now += _STEP
    await _tick()
    clock.now += _STEP
    real = getattr(backlog_cursor, name)
    calls: list[int] = []
    warnings: list[str] = []

    async def fails(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        # The first read of the rules belongs to the start of the tick.
        if name == "_read_rules" and len(calls) == 1:
            return await real(*args, **kwargs)
        raise TimeoutError("statement timeout")

    with monkeypatch.context() as broken:
        broken.setattr(backlog_cursor, name, fails)
        broken.setattr(backlog_cursor.logger, "warn", warnings.append)
        assert await _tick() == {3}

    assert warnings == ["[MemoryEnrichment] cursor query failed: TimeoutError: statement timeout"]
    assert _cursor() == 1
    assert await _tick() == {3}
    assert _cursor() == 2


async def _switch(on: bool, project: str = "/p") -> None:
    """Set the recall switch as a push of the user record does, which raises its version."""
    state = ProjectStateSnapshot(
        project=project,
        enabled=False,
        injectDisabled=not on,
        captureEnabled=True,
        deepMemoryEnabled=False,
        deepMemoryDisabled=False,
    )
    snapshot = PrincipalSnapshot(
        userId="u1",
        enabled=True,
        approvedAt=None,
        role="member",
        orgId=None,
        memoryEnabled=True,
        memorySelfEnabled=True,
        memoryAdminEnabled=True,
        sessionContentOptIn=True,
        captureUnattributedEnabled=False,
        agentMemoryOptInAt=None,
        usefulnessJudgeOptInAt=None,
        usefulnessJudgeEnabledAt=None,
        usefulnessCrosscheckOptInAt=None,
        usefulnessJudgeEnabled=False,
        projects=(state,),
    )
    async with get_memory_sessionmaker()() as session:
        await upsert_principal(session, snapshot)
        await session.commit()


@pytest.mark.parametrize(
    ("target", "name", "selected"),
    [
        (enrichment, "_cascade_disabled_pairs", set()),
        (backlog_cursor, "first_enrichable_turn_id", {1}),
    ],
    ids=["during-the-pair-scan", "during-the-cursor-search"],
)
async def test_a_switch_that_goes_off_and_on_inside_a_tick_loses_no_turn(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, target: Any, name: str, selected: set[int]
) -> None:
    await _switch(on=True)
    await _turn(1)
    await _tick()
    clock.now += _STEP
    real = getattr(target, name)

    async def off_and_on(*args: Any, **kwargs: Any) -> Any:
        await _switch(on=False)
        found = await real(*args, **kwargs)
        await _switch(on=True)
        return found

    with monkeypatch.context() as racing:
        racing.setattr(target, name, off_and_on)
        assert await _tick() == selected

    assert _cursor() == 0
    assert await _tick() == {1}


async def test_a_cursor_cleared_during_the_search_stays_cleared(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _turn(1)
    await _enrich(1)
    await _tick()
    clock.now += _STEP
    real = backlog_cursor._read_rules
    calls: list[int] = []

    async def clear_on_the_second_read(*args: Any) -> Any:
        calls.append(1)
        rules = await real(*args)
        if len(calls) == 2:
            backlog_cursor.clear()
        return rules

    monkeypatch.setattr(backlog_cursor, "_read_rules", clear_on_the_second_read)
    await _tick()

    assert len(calls) == 2
    assert _cursor() == 0


@pytest.mark.parametrize("leg", ["get_unenriched_for_sessions", "get_unenriched"])
@pytest.mark.parametrize("with_cursor", [True, False], ids=["cursor", "default"])
async def test_a_turn_that_commits_after_the_pair_scan_keeps_the_opt_out(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, with_cursor: bool, leg: str
) -> None:
    monkeypatch.setattr(enrichment, "effective_live_share_pct", lambda: 50)
    await _project("/off", injectDisabled=True)
    if with_cursor:
        await _turn(1, project="/off/sub")
    else:  # an older turn of the pair would keep the pair in the scan
        monkeypatch.delenv(_ENV)
        reset_settings_caches()
    await _turn(2, ts=_recent(), session_id="live")
    await _enrich(2)
    await _settle(clock)
    assert _cursor() == (2 if with_cursor else 0)
    real = getattr(session_memory, leg)

    async def commit_first(*args: Any, **kwargs: Any) -> Any:
        await _turn(3, project="/off/sub", ts=_recent(), session_id="live")
        await _turn(4, project=None, ts=_recent(), session_id="live")
        await _turn(5, user="u2", ts=_recent(), session_id="live")
        return await real(*args, **kwargs)

    with monkeypatch.context() as racing:
        racing.setattr(session_memory, leg, commit_first)
        assert await enrichment.enrich_batch(get_memory_sessionmaker()) == 2

    async with get_memory_sessionmaker()() as session:
        stored = set(await session.scalars(select(SessionMemory.sessionContentId)))
    assert stored == {2, 4, 5}


async def test_a_failed_check_of_the_switches_selects_nothing(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _turn(1)
    real = session_memory.get_unenriched

    with monkeypatch.context() as broken:

        async def break_the_next_read(*args: Any, **kwargs: Any) -> Any:
            rows = await real(*args, **kwargs)
            broken.setattr(backlog_cursor, "get_inject_scopes_by_user", _boom)
            return rows

        broken.setattr(session_memory, "get_unenriched", break_the_next_read)
        assert await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=10) is None

    assert await _tick() == {1}
