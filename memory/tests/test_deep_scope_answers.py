"""The read of the Deep memory switches gives the same answer for each combination of the switches.

The oracle composes the answer from one getter for each input, one statement each. It does not call
``load_deep_scope`` or the read of the project switches.

With auth on the test reads 1009 users, one for each combination and one with no mirror row, so it
takes some seconds. With auth off no verdict is read, so it takes every 25th user.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from typing import Any

import pytest

from memtrunk_memory.ingestion import consolidation_memory_gate as gate
from memtrunk_memory.repositories import principals
from memtrunk_memory.shared.memory_state import admin_value, deep_root_default, deep_state
from memtrunk_memory.shared.models import (
    MemoryPrincipal,
    MemoryPrincipalOrg,
    MemoryPrincipalProject,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings

_AT = "2019-01-01T00:00:00.000Z"
_CHOICES = (None, "on", "off")
_LINKS = {"/w/path": "git:example/repo"}
# (deepMemoryEnabled, deepMemoryDisabled) of each project of each user.
_PROJECTS = {"on": (True, False), "off": (False, True), "both": (True, True), "no": (False, False)}
# No org, an org with no row, and mirrored orgs by (active, memoryEnabled, Deep default). An org
# that is open has each default. An org that is closed for one reason has the default on.
_ORGS = (
    None,
    "missing",
    *product((True,), (True,), _CHOICES),
    (False, True, "on"),
    (True, False, "on"),
)


def _deep(state: str | None) -> dict[str, Any]:
    return {} if state is None else {"deep": {"state": state, "at": _AT}}


def _org_id(org: Any) -> str | None:
    if org is None or org == "missing":
        return org
    return "-".join(str(part) for part in org)


def _principals() -> Iterator[MemoryPrincipal]:
    flags = product((True, False), repeat=4)
    for number, (four, org, grant, own) in enumerate(product(flags, _ORGS, _CHOICES, _CHOICES)):
        yield MemoryPrincipal(
            userId=f"u{number}",
            orgId=_org_id(org),
            enabled=four[0],
            memoryEnabled=four[1],
            memorySelfEnabled=four[2],
            memoryAdminEnabled=four[3],
            links=_LINKS,
            memoryGrants=_deep(grant),
            memorySelf=_deep(own),
            syncedAt=_AT,
        )


async def _seed() -> list[str]:
    """One mirrored user for each combination, then one with no mirror row."""
    users = list(_principals())
    ids = [user.userId for user in users] + ["ghost"]
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add_all(users)
        session.add_all(
            MemoryPrincipalOrg(
                orgId=_org_id(org),
                active=org[0],
                memoryEnabled=org[1],
                memoryDefaults=_deep(org[2]),
                syncedAt=_AT,
            )
            for org in _ORGS[2:]
        )
        session.add_all(
            MemoryPrincipalProject(
                userId=user_id, project=name, deepMemoryEnabled=on, deepMemoryDisabled=off
            )
            for user_id in ids
            for name, (on, off) in _PROJECTS.items()
        )
    return ids


async def _oracle(session: Any, user_id: str, auth: bool) -> tuple[Any, Any]:
    """What ``load_deep_scope`` and ``read_expiry_scope`` answer. The second one reads through
    ``read_deep_scope``."""
    enabled = await principals.get_deep_memory_enabled_projects(session, user_id)
    disabled = await principals.get_deep_memory_disabled_projects(session, user_id)
    links = await principals.get_links(session, user_id)
    row = (await principals.get_gate_inputs(session, [user_id])).get(user_id)
    if not auth or row is None:
        plain = (enabled, disabled, False, False, links, False)
        return plain, None if auth else plain
    state = deep_state(row)
    lowered = state.reason == "user_off" and (
        admin_value("deep", row["user"]["memoryGrants"], row["org_defaults"]).state == "on"
    )
    forbidden = state.reason == "forbidden"
    root = deep_root_default(state)
    loaded = (enabled, disabled, root, forbidden, links, lowered)
    off = await principals.hard_off_user_ids(session, [user_id])
    return loaded, None if off or forbidden else loaded


@pytest.mark.parametrize("auth", [True, False], ids=["auth_on", "auth_off"])
async def test_each_combination_of_the_switches_gives_the_answer_of_the_single_reads(
    db_engine, monkeypatch, auth: bool
) -> None:
    monkeypatch.setattr(get_memory_settings(), "auth_enabled", auth)
    ids = await _seed()
    if not auth:
        ids = ids[::25]
    wrong = []
    closed = 0

    async with get_memory_sessionmaker()() as session:
        for user_id in ids:
            scopes = (
                await gate.load_deep_scope(session, user_id),
                await gate.read_expiry_scope(session, user_id),
            )
            answers = tuple(None if scope is None else tuple(scope[:6]) for scope in scopes)
            if answers != (expected := await _oracle(session, user_id, auth)):
                wrong.append((user_id, answers, expected))
            closed += expected[1] is None
            await session.rollback()

        # A user with no mirror row has no verdict, so the write path still reads the switches.
        assert await gate.read_deep_scope(session, "ghost", lock=False) is not None

    assert wrong == []
    # The combinations hold users whom memory is off for, and others.
    assert (0 < closed < len(ids)) if auth else closed == 0
