"""The owners that a recall searches, with project sharing on and off.

Members and principals are real database rows. The assertions cover the owner list and the project
keys that each added member is allowed for.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from memtrunk_memory.injection import recall_injection
from memtrunk_memory.repositories import memory_project_share, principals
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, PrincipalSnapshot

PROJECT = "proj-a"


def _principal(user_id: str, **overrides) -> PrincipalSnapshot:
    values = {
        "userId": user_id,
        "enabled": True,
        "approvedAt": None,
        "role": "user",
        "orgId": "org-1",
        "memoryEnabled": True,
        "memorySelfEnabled": True,
        "memoryAdminEnabled": True,
        "sessionContentOptIn": False,
        "captureUnattributedEnabled": False,
        "agentMemoryOptInAt": None,
        "usefulnessJudgeOptInAt": None,
        "usefulnessJudgeEnabledAt": None,
        "usefulnessCrosscheckOptInAt": None,
        "usefulnessJudgeEnabled": False,
    } | overrides
    return PrincipalSnapshot(**values)


async def _seed_pool() -> None:
    members = [
        _principal("caller"),
        _principal("eligible", links={"/work/repo": PROJECT}),
        _principal("other-org", orgId="org-2"),
        _principal("memory-off", memoryEnabled=False),
    ]
    async with get_memory_sessionmaker()() as session, session.begin():
        for org_id in ("org-1", "org-2"):
            await principals.upsert_org(
                session, OrgSnapshot(orgId=org_id, memoryEnabled=True, active=True)
            )
        for member in members:
            await principals.upsert_principal(session, member)
            await memory_project_share.join(session, PROJECT, member.userId)


async def _expand(user_id: str) -> tuple[str | list[str], dict[str, frozenset[str]]]:
    request = SimpleNamespace(state=SimpleNamespace())
    authorized: dict[str, frozenset[str]] = {}
    scope = await recall_injection._expand_share_scope(request, user_id, PROJECT, authorized)
    return scope, authorized


@pytest.mark.parametrize(
    "sharing, scope, authorized",
    [
        (True, ["caller", "eligible"], {"eligible": frozenset({PROJECT, "/work/repo"})}),
        (False, "caller", {}),
    ],
)
async def test_the_pool_holds_the_caller_and_only_eligible_members(
    db_engine, sharing: bool, scope: str | list[str], authorized: dict[str, frozenset[str]]
):
    await knob_store.set_knobs({"memoryProjectSharingEnabled": sharing})
    await _seed_pool()

    assert await _expand("caller") == (scope, authorized)


async def test_a_user_outside_the_pool_gets_no_members(db_engine):
    await knob_store.set_knobs({"memoryProjectSharingEnabled": True})
    await _seed_pool()

    assert await _expand("stranger") == ("stranger", {})
