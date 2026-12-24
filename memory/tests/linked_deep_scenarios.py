"""Scenarios of a project whose linked key is off. The SQLite and PostgreSQL tests share them.

The project of each writer inherits Deep memory from its parent folder, and it is linked to a git
key. Each writer runs through its real entry point (held_call_support.py).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import pytest
from sqlalchemy import delete, update

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.repositories import agent_report as report_repository
from memtrunk_memory.shared.models import MemoryPrincipal, MemoryPrincipalProject, SessionMemory
from tests.erase_race_support import (
    PROJECT,
    USER,
    Model,
    Sessionmaker,
    count,
    install,
    report_attempt,
    seed_report_run,
    seed_turns,
    stored,
)
from tests.held_call_scenarios import _held, nothing_written
from tests.held_call_support import Calls, add_principal, job_states, unmined_digests
from tests.settings_support import reset_settings_caches

GIT = "git:example.test/o/r"
PARENT = "/w"
LINKED_DIRECTORY = "/w/r"
SUBFOLDER = "/w/r/sub"
_REFUSED = "ineligible"


async def link(sm: Sessionmaker) -> None:
    """Link the project of the writers, and the directory above the subfolder, to the git key."""
    async with sm() as session, session.begin():
        await session.execute(
            update(MemoryPrincipal)
            .where(MemoryPrincipal.userId == USER)
            .values(links={PROJECT: GIT, LINKED_DIRECTORY: GIT})
        )


async def switch_git_off(sm: Sessionmaker) -> None:
    async with sm() as session, session.begin():
        session.add(MemoryPrincipalProject(userId=USER, project=GIT, deepMemoryDisabled=True))


async def inherit_from_the_parent(sm: Sessionmaker) -> None:
    """Replace the setting of the project itself with a setting of its parent folder."""
    async with sm() as session, session.begin():
        await session.execute(
            delete(MemoryPrincipalProject).where(
                MemoryPrincipalProject.userId == USER, MemoryPrincipalProject.project == PROJECT
            )
        )
        session.add(MemoryPrincipalProject(userId=USER, project=PARENT, deepMemoryEnabled=True))


# What happens before the writer starts, and what commits inside its model call.
COMMITS: dict[str, tuple[Callable[[Sessionmaker], Awaitable[None]], ...]] = {
    "switch": (link, switch_git_off),
    "link": (switch_git_off, link),
}


async def linked_switch_inside(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str, point: str, commit: str
) -> None:
    """The linked key goes off while the writer waits for a model call. No model call or embedding
    call follows, and nothing is stored."""
    earlier, inside = COMMITS[commit]
    calls = Calls(on={point: lambda: inside(sm)})
    job, before = await _held(sm, monkeypatch, place, calls)
    await inherit_from_the_parent(sm)
    await earlier(sm)

    result = await job.run()

    assert calls.on == {}, f"the writer made no call {point}"
    assert calls.seen[calls.seen.index(point) + 1 :] == []
    await nothing_written(sm)
    assert await stored(sm, job.candidate) == before
    if place == "digest":
        assert await job_states(sm) == [("pending", "gate_off")]
    elif place == "mining":
        assert await unmined_digests(sm) == 1
    else:
        assert result == _REFUSED


async def linked_off_before_the_run(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str, *, auth: str = "true"
) -> None:
    """The linked key is off before the writer starts. No model call is made."""
    calls = Calls()
    job, before = await _held(sm, monkeypatch, place, calls)
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    for change in (inherit_from_the_parent, link, switch_git_off):
        await change(sm)

    result = await job.run()

    assert calls.seen == []
    await nothing_written(sm)
    assert await stored(sm, job.candidate) == before
    if place == "digest":
        assert await job_states(sm) == [("pending", "gate_off")]
    elif place == "mining":
        assert await unmined_digests(sm) == 1
    else:
        assert result == _REFUSED


async def own_setting_wins(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str) -> None:
    """The project has its own setting, so a linked key that is off changes nothing."""
    calls = Calls()
    job, _before = await _held(sm, monkeypatch, place, calls)
    for change in (link, switch_git_off):
        await change(sm)

    await job.run()

    assert calls.seen
    if place == "digest":
        assert [status for status, _reason in await job_states(sm)] == ["done"]


async def subfolder_digest(
    sm: Sessionmaker,
    monkeypatch: pytest.MonkeyPatch,
    switched_off: bool,
    *,
    project: str = SUBFOLDER,
    auth: str = "true",
) -> None:
    """A session at or below a linked directory inherits Deep memory from the folder above it."""
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await add_principal(sm)
    await inherit_from_the_parent(sm)
    await link(sm)
    if switched_off:
        await switch_git_off(sm)
    await seed_turns(sm, project=project)
    model = Model()
    install(monkeypatch, model, "digest")

    await consolidation.consolidate_working_to_episodic(sm)

    assert model.calls == ([] if switched_off else ["digest"])
    assert [reason for _status, reason in await job_states(sm)] == [
        "gate_off" if switched_off else None
    ]


async def report_persist(
    sm: Sessionmaker,
    monkeypatch: pytest.MonkeyPatch,
    commit: str | None,
    *,
    project: str = PROJECT,
) -> None:
    """One paid agent report through the fence and ``persist``. With *commit* the linked key goes
    off inside the model call, and no report is stored."""
    await add_principal(sm)
    run = await seed_report_run(sm, project=project)
    await inherit_from_the_parent(sm)
    real = report_repository.enrollment
    if commit:
        await COMMITS[commit][0](sm)

    async def inside() -> None:
        monkeypatch.setattr(report_repository, "enrollment", real)
        if commit:
            await COMMITS[commit][1](sm)

    status = await report_attempt(sm, monkeypatch, run, inside)

    reports = await count(sm, SessionMemory, SessionMemory.tier == "agent_reported")
    async with sm() as session:
        enrolled = await real(session, user_id=USER, project=project)
    if commit:
        assert (reports, enrolled) == (0, None)
        assert status != "completed"
    else:
        assert (reports, status) == (1, "completed")
        assert enrolled is not None
