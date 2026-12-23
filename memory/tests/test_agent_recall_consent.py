"""Consent to agent reports in the principal view, for several mixes of user and org values."""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.repositories import principals
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, PrincipalView
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from tests.test_memory_admin_layers import T0, T1, _off, _on, _push, _snapshot


@pytest.mark.parametrize(
    ("user", "defaults", "expected"),
    [
        ({}, {}, (False, None)),
        ({"agentMemoryOptInAt": T0}, {}, (True, T0)),
        ({"agentMemoryOptInAt": T0, "memorySelf": {"agent": _off()}}, {}, (False, None)),
        ({"memorySelf": {"agent": _on(T1)}}, {}, (True, T1)),
        ({}, {"agent": _on(T1)}, (True, T1)),
        ({}, {"agent": _on(None)}, (False, None)),
        ({"agentMemoryOptInAt": T0, "memoryGrants": {"agent": _off()}}, {}, (False, None)),
        ({"agentMemoryOptInAt": T0}, {"agent": _off()}, (False, None)),
    ],
)
async def test_load_view_carries_the_agent_consent(
    db_engine, user: dict[str, Any], defaults: dict[str, Any], expected: tuple[bool, str | None]
) -> None:
    org = OrgSnapshot("org-1", True, True, defaults)
    await _push(_snapshot(orgId="org-1", **user), org=org)

    async with get_memory_sessionmaker()() as session:
        view = await principals.load_view(session, "u1")

    assert view is not None and (view.agent_allowed, view.agent_since) == expected


def test_a_view_built_without_consent_is_closed() -> None:
    view = PrincipalView("u1", None, True, {}, ProjectInjectScope(frozenset(), frozenset()))

    assert (view.agent_allowed, view.agent_since) == (False, None)
