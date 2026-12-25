"""The waiting turns of one user, as the overview shows them and as the worker plans them. The SQLite
and PostgreSQL tests share it."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

from memtrunk_memory import api
from memtrunk_memory.ingestion.project_run import Run, RunTriggers, plan_job_run
from memtrunk_memory.repositories import principals
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.shared.platform.clock import now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, ProjectStateSnapshot
from memtrunk_memory.shared.runtime_config import get_settings
from tests.test_ledger_erase_forms import ORG, _principal

USER = "u1"
GIT = "git:example.org/alpha"
LINKED, KEPT, OPEN, OFF = "/work/alpha", "/work/kept", "/work/open", "/work/off"
# No setting names this project or a folder above it.
OUTSIDE = "/srv/other"
LINKS = {LINKED: GIT, KEPT: GIT}
DEEP_ON, DEEP_OFF = ["/work", KEPT], [GIT, OFF]
# The project of each turn of a session, oldest first.
SESSIONS: dict[str | None, list[str | None]] = {
    "linked": [LINKED],
    "linked-subfolder": [f"{LINKED}/sub"],
    "nearer-setting": [KEPT],
    "off": [OFF],
    "behind-open": [OPEN, None],
    "behind-closed": [OFF, None],
    "behind-linked": [LINKED, None],
    "no-earlier-turn": [None, OPEN],
    "no-project": [None],
    "outside": [OUTSIDE],
    None: [None],
}
ELIGIBLE = {KEPT: 1, OPEN: 3}
GATED = {LINKED: 3, f"{LINKED}/sub": 1, OFF: 3, OUTSIDE: 1, "(none)": 3}
# What the admin grant of the user changes: the eligible and the gated turns.
BY_GRANT = {
    None: (ELIGIBLE, GATED),
    "on": (ELIGIBLE | {OUTSIDE: 1}, {k: v for k, v in GATED.items() if k != OUTSIDE}),
    "off": ({}, ELIGIBLE | GATED),
}


def _turn(session_id: str | None, project: str | None, number: int) -> dict[str, Any]:
    return {
        "userId": USER,
        "sessionId": session_id,
        "project": project,
        "ts": f"2026-01-01T00:00:{number:02d}.000Z",
        "role": "user",
        "content": f"We keep the deploy steps of turn {number} in the Makefile of the project.",
        "tier": "working",
        "enrichedAt": "2026-01-01T00:00:00.000Z",
    }


async def _store(grant: str | None) -> None:
    states = tuple(
        ProjectStateSnapshot(key, False, False, True, key in DEEP_ON, key in DEEP_OFF)
        for key in DEEP_ON + DEEP_OFF
    )
    async with get_memory_sessionmaker()() as db:
        await principals.upsert_org(db, OrgSnapshot(ORG, True, True))
        grants = {"deep": {"state": grant}} if grant else {}
        snapshot = replace(_principal(USER), links=LINKS, projects=states, memoryGrants=grants)
        await principals.upsert_principal(db, snapshot)
        turns = [
            _turn(session_id, project, number)
            for session_id, projects in SESSIONS.items()
            for number, project in enumerate(projects)
        ]
        await insert_memories(db, turns)
        await db.commit()


async def _overview() -> dict[str, Any]:
    actor = api.MemoryActor(
        user_id=USER,
        role="user",
        org_id=ORG,
        auth_enabled=get_settings().auth_enabled,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )
    body = {"deepEnabledProjects": DEEP_ON, "deepDisabledProjects": DEEP_OFF}
    return (await api.memory_admin_call("reads.overview", actor, body=body)).body


async def _planned_by_the_worker() -> Counter[str]:
    """The turns that a run of each session takes now, by project."""
    now = RunTriggers(now_iso(), 1, 0)
    cache: dict[str, tuple[Any, ...]] = {}
    planned: Counter[str] = Counter()
    for session_id in filter(None, SESSIONS):
        job = {"userId": USER, "sessionId": session_id, "project": None, "attempts": 0}
        run = await plan_job_run(
            get_memory_sessionmaker(), job, max_chunks=10, gate_cache=cache, triggers=now
        )
        if isinstance(run, Run):
            planned[run.project] += len(run.turns)
    return planned


async def the_view_splits_the_waiting_turns_as_the_worker_does(grant: str | None = None) -> None:
    await _store(grant)

    body = await _overview()

    eligible, gated = body["awaitingConsolidationEligible"], body["awaitingConsolidationGated"]
    assert eligible == dict(await _planned_by_the_worker())
    assert (eligible, gated) == BY_GRANT[grant]
    assert body["awaitingConsolidation"] == ELIGIBLE | GATED
