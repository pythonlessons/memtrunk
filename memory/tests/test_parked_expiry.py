"""A turn that waits behind a closed Deep memory switch expires by the normal retention rule.

Each test runs the real retention sweep on its own SQLite file. The turns are from 2020 and the
window is 1 day, so every turn is old enough to expire.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import delete, select, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import (
    consolidation,
    consolidation_memory_gate,
    enrichment,
    parked_expiry,
)
from memtrunk_memory.repositories import parked_turns, session_memory, unread_turns
from memtrunk_memory.shared.models import ConsolidationJob, MemoryPrincipal, SessionMemory
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.capture_support import capture_turn
from tests.erase_race_support import (
    ERASED,
    KEPT,
    OTHER_PROJECT,
    PROJECT,
    USER,
    Model,
    Sessionmaker,
    install,
)
from tests.held_call_support import add_principal
from tests.settings_support import reset_settings_caches

_job = coverage._job
sm = coverage.sm


async def _closed_session(sm: Sessionmaker, **fields: Any) -> list[int]:
    """Two old turns of a project that is off, with their parked job from the real worker."""
    await parked.switch(sm, on=False)
    ids = [await parked.turn(sm, **fields), await parked.turn(sm, role="assistant", **fields)]
    assert await consolidation.consolidate_working_to_episodic(sm) == 0
    job = await _job(sm)
    assert (job.status, job.lastDeferReason, job.project) == ("pending", "gate_off", PROJECT)
    return ids


def _after_the_wake_step(monkeypatch, change: Callable[[], Awaitable[None]]) -> None:
    """Commit *change* between the wake step of the sweep and its delete."""
    real = parked_expiry._wake_open

    async def then_change(*args: Any) -> Any:
        closed = await real(*args)
        await change()
        return closed

    monkeypatch.setattr(parked_expiry, "_wake_open", then_change)


@pytest.mark.parametrize("action", parked.ACTIONS)
@pytest.mark.parametrize("mode", parked.MODES)
async def test_the_turns_of_a_closed_project_expire(sm, mode: str, action: str) -> None:
    ids = await _closed_session(sm)
    await parked.newer_day(sm)
    await parked.settings(mode, action)

    assert await parked.sweep(sm) == 2

    assert await parked.kept(sm, ids) == []
    assert await parked.archived(sm) == (ids if action == "retain-inactive" else [])


async def test_a_day_inside_the_window_stays(sm) -> None:
    """One active day with a window of 1 day expires nothing."""
    ids = await _closed_session(sm)
    await parked.settings("active-days")

    assert await parked.sweep(sm) == 0

    assert await parked.kept(sm, ids) == ids


@pytest.mark.parametrize(
    "job",
    [
        None,
        {"lastDeferReason": None},
        *[
            {"lastDeferReason": reason}
            for reason in (
                "user_memory_off",
                "budget_cap",
                "budget_error",
                "turn_load_error",
                "no_summarizer",
                "summarizer_unavailable",
                "connection_lost",
                "statement_timeout",
                "stalled",
            )
        ],
        *[{"status": status} for status in ("claimed", "failed", "dead", "done")],
    ],
    ids=lambda job: "no_job" if job is None else str(next(iter(job.values()))),
)
async def test_a_turn_that_waits_for_another_reason_stays(sm, job: dict[str, Any] | None) -> None:
    await parked.switch(sm, on=False)
    ids = [await parked.turn(sm)]
    if job is not None:
        await parked.park(sm, **job)
    await parked.settings()

    assert await parked.sweep(sm) == 0

    assert await parked.kept(sm, ids) == ids


async def test_a_switch_that_opened_again_protects_its_turns_and_wakes_the_job(
    sm, monkeypatch
) -> None:
    ids = await _closed_session(sm)
    await parked.switch(sm, on=True)
    await parked.settings()
    install(monkeypatch, Model(), "digest")

    assert await parked.sweep(sm) == 0

    job = await _job(sm)
    assert (job.status, job.lastDeferReason, job.deferrals) == ("pending", None, 0)
    assert job.nextAttemptAt == job.updatedAt
    assert await parked.kept(sm, ids) == ids
    assert await consolidation.consolidate_working_to_episodic(sm) == 1


async def test_a_switch_that_opens_after_the_wake_step_stops_the_delete(sm, monkeypatch) -> None:
    """The delete transaction reads the gate again."""
    ids = await _closed_session(sm)
    await parked.settings()
    _after_the_wake_step(monkeypatch, lambda: parked.switch(sm, on=True))

    assert await parked.sweep(sm) == 0

    assert await parked.kept(sm, ids) == ids


async def test_a_job_that_a_worker_claims_before_the_delete_keeps_its_turns(
    sm, monkeypatch
) -> None:
    ids = await _closed_session(sm)
    await parked.settings()
    _after_the_wake_step(monkeypatch, lambda: parked.set_job(sm, status="claimed"))

    assert await parked.sweep(sm) == 0

    assert await parked.kept(sm, ids) == ids


@pytest.mark.parametrize("fails", ["first", "second"])
async def test_an_unread_gate_expires_nothing(sm, monkeypatch, fails: str) -> None:
    ids = await _closed_session(sm)
    await parked.settings()
    real = consolidation_memory_gate.load_deep_scope
    reads: list[str] = []

    async def read(*args: Any) -> Any:
        reads.append("read")
        if len(reads) == (1 if fails == "first" else 2):
            raise RuntimeError("gate store down")
        return await real(*args)

    monkeypatch.setattr(consolidation_memory_gate, "load_deep_scope", read)

    assert await parked.sweep(sm) == 0

    assert len(reads) == (1 if fails == "first" else 2)
    assert await parked.kept(sm, ids) == ids


async def test_a_memory_row_stays_while_its_capture_turn_exists(sm) -> None:
    """A deleted row would come back from its capture turn, and then expire again."""
    await parked.switch(sm, on=False)
    async with sm() as session, session.begin():
        # The capture turn is new enough to stay in the inbox. Its memory row is old.
        source = capture_turn(
            userId=USER,
            sessionId=ERASED,
            project=PROJECT,
            ts="2999-01-01T00:00:00.000Z",
            role="user",
            content="The user asked about the invoices of the billing service.",
        )
        session.add(source)
        await session.flush()
        source_id = source.id
    ids = [await parked.turn(sm, sessionContentId=source_id), await parked.turn(sm)]
    await parked.park(sm)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == ids[:1]
    assert await session_memory.get_unenriched(sm) == []


async def test_the_turns_of_an_open_project_in_the_session_stay(sm) -> None:
    ids = await _closed_session(sm)
    await parked.switch(sm, on=True, project=OTHER_PROJECT)
    other = await parked.turn(sm, project=OTHER_PROJECT, ts="2020-01-02T00:00:00.000Z")
    await parked.settings()

    assert await parked.sweep(sm) == 2

    assert await parked.kept(sm, [*ids, other]) == [other]


async def test_a_session_with_no_project_expires(sm) -> None:
    ids = [await parked.turn(sm, project=None)]
    assert await consolidation.consolidate_working_to_episodic(sm) == 0
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == []


async def test_a_recent_recall_keeps_a_parked_turn(sm) -> None:
    ids = await _closed_session(sm, lastAccessedAt="2999-01-01T00:00:00.000Z")
    await parked.settings()

    assert await parked.sweep(sm) == 0

    assert await parked.kept(sm, ids) == ids


async def test_a_project_that_the_job_does_not_name_is_read_from_the_turns(sm) -> None:
    """A job from before the release stored the project has none, or an old one."""
    await parked.switch(sm, on=False)
    await parked.switch(sm, on=True, project=OTHER_PROJECT)
    ids = [await parked.turn(sm)]
    await parked.park(sm, project=OTHER_PROJECT)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == []
    assert (await _job(sm)).project == PROJECT


DAY_2, DAY_3 = "2020-01-02T00:00:00.000Z", "2999-01-01T00:00:00.000Z"


async def _two_projects(sm: Sessionmaker, *, older_is_open: bool) -> None:
    """PROJECT holds the older turns of the session and OTHER_PROJECT the newer ones."""
    await parked.switch(sm, on=older_is_open)
    await parked.switch(sm, on=not older_is_open, project=OTHER_PROJECT)


async def test_the_closed_turns_expire_after_the_open_project_was_digested(
    sm, monkeypatch
) -> None:
    await _two_projects(sm, older_is_open=True)
    read = await parked.turn(sm)
    waits = await parked.turn(sm, project=OTHER_PROJECT, ts=DAY_2)
    install(monkeypatch, Model(), "digest")
    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    assert await consolidation.consolidate_working_to_episodic(sm) == 0
    job = await _job(sm)
    assert (job.status, job.lastDeferReason, job.project) == ("pending", "gate_off", OTHER_PROJECT)
    await parked.settings()

    # The digested turn expires by the normal rule, and the waiting one by the parked rule.
    assert await parked.sweep(sm) == 2

    assert await parked.kept(sm, [read, waits]) == []


@pytest.mark.parametrize("old", [True, False], ids=["old", "not_old"])
async def test_a_closed_project_expires_behind_an_older_open_one(sm, old: bool) -> None:
    """A job stays parked while the sweep expires turns of it, and else the sweep wakes it."""
    await _two_projects(sm, older_is_open=True)
    waits = await parked.turn(sm)
    closed = await parked.turn(sm, project=OTHER_PROJECT, ts=DAY_2 if old else DAY_3)
    await parked.park(sm, project=OTHER_PROJECT)
    await parked.settings()

    assert await parked.sweep(sm) == (1 if old else 0)

    assert await parked.kept(sm, [waits, closed]) == ([waits] if old else [waits, closed])
    assert (await _job(sm)).lastDeferReason == ("gate_off" if old else None)


@pytest.mark.parametrize("after", [True, False], ids=["after_an_open_turn", "before_it"])
async def test_a_turn_with_no_project_expires_only_when_no_project_can_read_it(
    sm, after: bool
) -> None:
    await parked.switch(sm, on=True)
    loose = await parked.turn(sm, project=None, ts=DAY_2 if after else parked.OLD)
    named = await parked.turn(sm, ts=parked.OLD if after else DAY_2)
    await parked.park(sm, project=None)
    await parked.settings()

    assert await parked.sweep(sm) == (0 if after else 1)

    assert await parked.kept(sm, [loose, named]) == sorted([loose, named] if after else [named])


async def test_the_expiry_of_unattributed_turns_leaves_those_of_a_project(sm) -> None:
    await parked.switch(sm, on=True)
    ids = [
        await parked.turn(sm, project=None),
        await parked.turn(sm, ts=DAY_2),
        await parked.turn(sm, project=None, ts=DAY_2),
    ]
    await parked.park(sm, project=None)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == ids[1:]


async def test_turns_with_no_project_expire_over_several_statements(sm, monkeypatch) -> None:
    monkeypatch.setattr(parked_turns, "IDS_PER_STATEMENT", 2)
    await parked.switch(sm, on=False)
    ids = [await parked.turn(sm)] + [await parked.turn(sm, project=None) for _ in range(5)]
    await parked.park(sm)
    await parked.settings()

    assert await parked.sweep(sm) == 6

    assert await parked.kept(sm, ids) == []


async def test_a_turn_with_no_project_expires_when_it_alone_is_old_and_unread(sm) -> None:
    """The turn of the closed PROJECT before it was read, so only the later turn waits."""
    await parked.switch(sm, on=False)
    read = await parked.turn(sm, tier="episodic", consolidatedAt=parked.OLD)
    loose = await parked.turn(sm, project=None, ts=DAY_2)
    await parked.park(sm)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, [read, loose]) == [read]


async def test_a_turn_with_no_project_expires_with_the_project_before_it(sm) -> None:
    """OTHER_PROJECT is open and older. PROJECT is off, and a turn with no project follows it."""
    await _two_projects(sm, older_is_open=False)
    older = await parked.turn(sm, project=OTHER_PROJECT)
    closed = await parked.turn(sm, ts=DAY_2)
    loose = await parked.turn(sm, project=None, ts=DAY_2)
    await parked.park(sm)
    await parked.settings()

    assert await parked.sweep(sm) == 2

    assert await parked.kept(sm, [older, closed, loose]) == [older]


@pytest.mark.parametrize("batch", [1, 500])
async def test_a_turn_expires_while_a_newer_turn_keeps_its_place(
    sm, monkeypatch, batch: int
) -> None:
    """With the turn of PROJECT gone, the turn after it keeps PROJECT as its stored place."""
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", batch)
    await _two_projects(sm, older_is_open=False)
    ids = [
        await parked.turn(sm, project=OTHER_PROJECT),
        await parked.turn(sm, ts=DAY_2),
        await parked.turn(sm, project=None, ts=DAY_3),
    ]
    await parked.park(sm)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == [ids[0], ids[2]]
    async with sm() as session:
        statement = select(SessionMemory.project, SessionMemory.placedProject).where(
            SessionMemory.id == ids[2]
        )
        assert (await session.execute(statement)).one() == (None, PROJECT)


async def test_a_later_project_expires_while_an_older_closed_one_has_no_cutoff(sm) -> None:
    """PROJECT has one active day, so nothing of it expires. OTHER_PROJECT has two."""
    await parked.switch(sm, on=False)
    await parked.switch(sm, on=False, project=OTHER_PROJECT)
    ids = [
        await parked.turn(sm, ts="2019-12-31T00:00:00.000Z"),
        await parked.turn(sm, project=OTHER_PROJECT),
    ]
    await parked.newer_day(sm, OTHER_PROJECT)
    await parked.park(sm)
    await parked.settings("active-days")

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == ids[:1]


async def _drop_mirror(sm: Sessionmaker) -> None:
    async with sm() as session, session.begin():
        await session.execute(delete(MemoryPrincipal))


@pytest.mark.parametrize("gone", ["before_the_sweep", "after_the_wake_step", "never"])
async def test_with_auth_on_a_user_with_no_mirror_row_keeps_each_turn(
    sm, monkeypatch, gone: str
) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    await add_principal(sm)
    await parked.switch(sm, on=False)
    ids = [await parked.turn(sm)]
    await parked.park(sm)
    await parked.settings()
    if gone == "before_the_sweep":
        await _drop_mirror(sm)
    elif gone == "after_the_wake_step":
        _after_the_wake_step(monkeypatch, lambda: _drop_mirror(sm))

    assert await parked.sweep(sm) == (1 if gone == "never" else 0)

    assert await parked.kept(sm, ids) == ([] if gone == "never" else ids)


async def test_many_parked_sessions_expire_in_batches(sm, monkeypatch) -> None:
    monkeypatch.setattr(parked_turns, "SESSIONS_PER_STATEMENT", 2)
    monkeypatch.setattr(unread_turns, "SESSIONS_PER_PASS", 2)
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 2)
    await parked.switch(sm, on=False)
    ids = []
    for n in range(7):
        ids += [await parked.turn(sm, sessionId=f"s-{n}") for _ in range(2)]
        await parked.park(sm, f"s-{n}")
    await parked.settings()

    assert await parked.sweep(sm) == 14

    assert await parked.kept(sm, ids) == []


async def test_turns_with_no_project_expire_in_many_parked_sessions(sm, monkeypatch) -> None:
    monkeypatch.setattr(unread_turns, "SESSIONS_PER_PASS", 2)
    await parked.switch(sm, on=False)
    ids = []
    for n in range(5):
        ids.append(await parked.turn(sm, sessionId=f"s-{n}"))
        ids.append(await parked.turn(sm, sessionId=f"s-{n}", project=None))
        await parked.park(sm, f"s-{n}")
    await parked.settings()

    assert await parked.sweep(sm) == 10

    assert await parked.kept(sm, ids) == []


async def test_with_no_time_left_in_the_budget_the_parked_turns_wait(sm, monkeypatch) -> None:
    """The time of the sweep ends in the first read of the parked turns."""
    ids = await _closed_session(sm)
    await parked.settings()
    now = [0.0]
    monkeypatch.setattr(enrichment, "time", SimpleNamespace(monotonic=lambda: now[0]))
    real = parked_turns.old_parked_turns

    async def read_slowly(*args: Any, **kwargs: Any) -> Any:
        found = await real(*args, **kwargs)
        now[0] = 100.0
        return found

    reads: list[str] = []
    real_gate = consolidation_memory_gate.load_deep_scope

    async def gate(*args: Any) -> Any:
        reads.append("read")
        return await real_gate(*args)

    monkeypatch.setattr(parked_turns, "old_parked_turns", read_slowly)
    monkeypatch.setattr(consolidation_memory_gate, "load_deep_scope", gate)

    assert await parked.sweep(sm) == 0

    assert (now, reads) == ([100.0], [])
    assert await parked.kept(sm, ids) == ids


async def _multi_tenant(sm: Sessionmaker, monkeypatch, **principal: Any) -> list[int]:
    """A parked session of a mirrored user, whose job still has the old reason."""
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    await add_principal(sm)
    await parked.switch(sm, on=False)
    ids = [await parked.turn(sm)]
    await parked.park(sm)
    if principal:
        async with sm() as session, session.begin():
            await session.execute(update(MemoryPrincipal).values(**principal))
    await parked.settings()
    return ids


@pytest.mark.parametrize(
    "principal",
    [
        {"memorySelfEnabled": False},
        {"memoryAdminEnabled": False},
        {"enabled": False},
        {"orgId": "org-without-a-row"},
        {"memoryGrants": {"deep": {"state": "off"}}},
    ],
    ids=["self_off", "admin_off", "user_disabled", "org_off", "admin_forbid"],
)
async def test_a_switch_of_the_whole_user_never_expires_a_turn(
    sm, monkeypatch, principal: dict[str, Any]
) -> None:
    ids = await _multi_tenant(sm, monkeypatch, **principal)

    assert await parked.sweep(sm) == 0

    assert await parked.kept(sm, ids) == ids


async def test_a_project_switch_of_a_mirrored_user_expires(sm, monkeypatch) -> None:
    ids = await _multi_tenant(sm, monkeypatch)

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == []


@pytest.mark.parametrize(("admin", "expired"), [("on", 0), ("off_by_default", 1)])
async def test_the_global_deep_off_of_the_user_keeps_what_only_it_closes(
    sm, monkeypatch, admin: str, expired: int
) -> None:
    """The user turned Deep memory off for all projects. The project has no setting of its own."""
    self_off = {"memorySelf": {"deep": {"state": "off"}}}
    if admin == "on":
        self_off["memoryGrants"] = {"deep": {"state": "on"}}
    ids = await _multi_tenant(sm, monkeypatch, **self_off)
    async with sm() as session, session.begin():
        row = await session.get(parked.MemoryPrincipalProject, (USER, PROJECT))
        row.deepMemoryDisabled = False

    assert await parked.sweep(sm) == expired

    assert len(await parked.kept(sm, ids)) == 1 - expired


async def test_with_consolidation_off_the_normal_sweep_takes_the_turns(sm) -> None:
    ids = [await parked.turn(sm, sessionId=KEPT)]
    await parked.settings()
    await api.set_memory_settings({"memoryConsolidationEnabled": False})

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == []


async def test_the_release_of_a_closed_gate_stores_the_project(sm) -> None:
    await _closed_session(sm)

    async with sm() as session:
        assert (await session.scalars(select(ConsolidationJob.project))).one() == PROJECT
        assert (await session.scalars(select(SessionMemory.project))).first() == PROJECT


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_sweep_with_no_old_turn_reads_no_gate(sm, monkeypatch, mode: str) -> None:
    """The window is 36500 days, so no turn is old enough. The open job waits for its claim."""
    await _closed_session(sm)
    await parked.switch(sm, on=True)
    await parked.newer_day(sm)
    await api.set_memory_settings({"memoryRetentionDays": 36500, "memoryRetentionMode": mode})

    async def read(*_args: Any) -> Any:
        raise AssertionError("the sweep read a gate")

    monkeypatch.setattr(consolidation_memory_gate, "load_deep_scope", read)

    assert await parked.sweep(sm) == 0

    assert (await _job(sm)).lastDeferReason == "gate_off"


@pytest.mark.parametrize("older_day", [False, True], ids=["newest_day", "older_day_too"])
async def test_each_scope_applies_its_own_cutoff(sm, monkeypatch, older_day: bool) -> None:
    """Another scope has a later cutoff. The turns of the newest day of this scope stay, and a
    session with no older turn reads no gate."""
    ids = await _closed_session(sm)
    older = "2019-01-01T00:00:00.000Z"
    await parked.turn(sm, sessionId="s-older", ts=older)
    if older_day:
        ids.append(await parked.turn(sm, ts=older))
    await parked.turn(sm, sessionId="s-a", project=OTHER_PROJECT, ts="2021-01-01T00:00:00.000Z")
    await parked.turn(sm, sessionId="s-b", project=OTHER_PROJECT, ts="2021-02-01T00:00:00.000Z")
    await parked.settings("active-days")
    real = consolidation_memory_gate.load_deep_scope
    reads: list[str] = []

    async def read(*args: Any) -> Any:
        reads.append("read")
        return await real(*args)

    monkeypatch.setattr(consolidation_memory_gate, "load_deep_scope", read)

    assert await parked.sweep(sm) == int(older_day)

    assert await parked.kept(sm, ids) == ids[:2]
    # One read for the wake step, and one for each of the two delete transactions.
    assert len(reads) == (3 if older_day else 0)


async def test_the_read_of_old_turns_returns_only_what_the_delete_would_take(sm) -> None:
    """A sweep with nothing to delete reads no row for each parked session."""
    await _closed_session(sm)
    await parked.turn(sm, lastAccessedAt="2999-01-01T00:00:00.000Z", ts="2018-01-01T00:00:00.000Z")

    async def old(cutoff_iso: str) -> list[tuple[str | None, str]]:
        found = await parked_turns.old_parked_turns(
            sm,
            cutoff_iso=cutoff_iso,
            grace_cutoff_iso="2020-01-01T00:00:00.000Z",
            deadline=0.0,
            failures=[],
        )
        return [(turns.project, turns.oldest_ts) for turns in found]

    assert await old(parked.OLD) == []
    assert await old(parked.NEWER) == [(PROJECT, parked.OLD)]
