"""The memory service's admin-layer verdicts over its mirror: the raw layers the gateway pushes, the
twin evaluators, and every reader that must honour an admin forbid or default.

The gateway's evaluator and this twin are pinned together in the backend's parity test; here each
reader is proven against its own store: the mirror round trip and the rolling-deploy shape, the
worker's hard-off read (an admin Deep forbid stops consolidation), the Deep scope the consolidation
gate caches, the judge's SQL forbid, the recall gate's org ``memory: on`` default and the share-pool
eligibility it must agree with.
"""

from __future__ import annotations

import pytest
from sqlalchemy import literal, select

from memtrunk_memory.api import PrincipalSnapshot
from memtrunk_memory.ingestion import consolidation_memory_gate as gate
from memtrunk_memory.repositories import principals
from memtrunk_memory.service_wire import OrgBody, PrincipalBody
from memtrunk_memory.shared.memory_state import (
    agent_report_window,
    deep_root_default,
    deep_state,
    feature_state,
    judge_self_consented,
    judge_state,
    memory_state,
)
from memtrunk_memory.shared.models import MemoryPrincipal
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, memory_hard_off, memory_open
from memtrunk_memory.shared.project_scope import deep_state_for_project, is_share_eligible
from tests.settings_support import reset_settings_caches

STAMP = "2026-01-01T00:00:00.000Z"
T0 = "2026-09-01T00:00:00.000Z"
T1 = "2026-10-01T00:00:00.000Z"


def _on(at: str | None = T0) -> dict:
    return {"state": "on", **({"at": at} if at else {})}


def _off(at: str | None = T0) -> dict:
    return {"state": "off", **({"at": at} if at else {})}


def _snapshot(user_id: str = "u1", **over) -> PrincipalSnapshot:
    fields = dict(
        userId=user_id,
        enabled=True,
        approvedAt=STAMP,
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
    )
    return PrincipalSnapshot(**(fields | over))


async def _push(snapshot: PrincipalSnapshot, *, org: OrgSnapshot | None = None) -> None:
    async with get_memory_sessionmaker()() as session:
        if org is not None:
            await principals.upsert_org(session, org)
        await principals.upsert_principal(session, snapshot)
        await session.commit()


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    yield
    reset_settings_caches()


async def test_the_raw_layers_round_trip_through_the_mirror_and_an_unchanged_push_keeps_the_version(
    db_engine,
):
    grants, own = {"deep": _on()}, {"agent": _off()}
    org = OrgSnapshot("org-1", True, True, {"judge": _off()})
    await _push(_snapshot(orgId="org-1", memoryGrants=grants, memorySelf=own), org=org)
    async with get_memory_sessionmaker()() as session:
        row = await principals.get_principal(session, "u1")
        assert (row.memoryGrants, row.memorySelf, row.version) == (grants, own, 1)
        assert (await principals.get_org_gate(session, "org-1"))[1] == {"judge": _off()}
        assert (await principals.upsert_principal(session, _snapshot(orgId="org-1", memoryGrants=grants, memorySelf=own))) is False
        assert (await principals.upsert_org(session, org)) is False
        changed = await principals.upsert_principal(
            session, _snapshot(orgId="org-1", memoryGrants={"deep": _off()}, memorySelf=own)
        )
        assert changed is True
        assert (await principals.get_principal(session, "u1")).version == 2


async def test_the_layers_default_to_empty_for_a_push_that_omits_them(db_engine):
    """The rolling-deploy shape: an older gateway pushes neither layer."""
    await _push(_snapshot())
    async with get_memory_sessionmaker()() as session:
        row = await principals.get_principal(session, "u1")
        assert (row.memoryGrants, row.memorySelf) == ({}, {})
        assert await principals.get_org_gate(session, None) == (None, {})
        assert await principals.get_org_gate(session, "ghost-org") == (None, {})


def test_the_wire_bodies_accept_a_push_with_and_without_the_new_fields():
    from dataclasses import asdict

    plain = {k: v for k, v in asdict(_snapshot()).items() if k not in {"userId", "memoryGrants", "memorySelf"}}
    assert PrincipalBody(**plain).to_snapshot("u1").memoryGrants == {}
    layered = PrincipalBody(**plain, memoryGrants={"deep": _on()}, memorySelf={"agent": _off()})
    snap = layered.to_snapshot("u1")
    assert (dict(snap.memoryGrants), dict(snap.memorySelf)) == ({"deep": _on()}, {"agent": _off()})
    assert OrgBody(memoryEnabled=True, active=True).to_snapshot("o").memoryDefaults == {}
    assert OrgBody(memoryEnabled=True, active=True, memoryDefaults={"judge": _off()}).to_snapshot(
        "o"
    ).memoryDefaults == {"judge": _off()}
    for bad in ({"memoryGrants": [1]}, {"stray": 1}):
        with pytest.raises(Exception):  # noqa: B017, PT011 - pydantic ValidationError
            PrincipalBody(**plain, **bad)


def test_the_org_memory_on_default_opens_recall_and_the_share_pool_without_a_user_grant():
    kwargs = dict(
        enabled=True,
        memory_enabled=False,
        memory_self_enabled=True,
        memory_admin_enabled=True,
        org_id="o",
        org_memory_enabled=True,
    )
    assert memory_open(**kwargs) is False
    assert memory_open(**kwargs, org_defaults={"memory": _on()}) is True
    assert memory_open(**kwargs, org_defaults={"memory": _off()}) is False
    closed = {**kwargs, "org_memory_enabled": False}
    assert memory_open(**closed, org_defaults={"memory": _on()}) is False  # the ceiling still holds
    share = dict(memory_enabled=False, memory_self_enabled=True, memory_admin_enabled=True)
    assert not is_share_eligible("/w", set(), set(), **share)
    assert is_share_eligible("/w", set(), set(), **share, org_defaults={"memory": _on()})
    assert not is_share_eligible(
        "/w", set(), {"/w"}, **share, org_defaults={"memory": _on()}
    )  # the inject cascade still decides the project


async def test_load_view_opens_a_member_through_the_org_default_and_closes_it_when_cleared(db_engine):
    org = OrgSnapshot("org-1", True, True, {"memory": _on()})
    await _push(_snapshot(orgId="org-1", memoryEnabled=False), org=org)
    async with get_memory_sessionmaker()() as session:
        assert (await principals.load_view(session, "u1")).open is True
        await principals.upsert_org(session, OrgSnapshot("org-1", True, True, {}))
        assert (await principals.load_view(session, "u1")).open is False


@pytest.mark.parametrize(
    ("grants", "own", "defaults", "blocked", "root_default"),
    [
        ({}, {}, {}, False, False),
        ({"deep": _off()}, {}, {}, True, False),
        ({}, {}, {"deep": _off()}, True, False),
        ({"deep": _on()}, {"deep": _off()}, {}, False, False),
        ({"deep": _off()}, {"deep": _off()}, {"deep": _on()}, True, False),
        ({}, {}, {"deep": _on()}, False, True),
        ({"deep": _on()}, {}, {"deep": _off()}, False, True),
    ],
)
def test_the_deep_verdict_over_the_layers(grants, own, defaults, blocked, root_default):
    state = deep_state(
        {
            "user": {
                "enabled": True,
                "memoryEnabled": False,
                "memoryGrants": grants,
                "memorySelf": own,
            },
            "org_memory_ok": True,
            "org_active": True,
            "org_defaults": defaults,
        }
    )
    assert (state.reason == "forbidden", deep_root_default(state)) == (blocked, root_default)
    assert memory_hard_off(
        enabled=True,
        memory_enabled=False,
        memory_self_enabled=True,
        memory_admin_enabled=True,
        org_id=None,
        org_memory_enabled=None,
        org_active=None,
        memory_grants=grants,
        memory_self=own,
        org_defaults=defaults,
    ) is blocked


async def test_an_admin_deep_forbid_is_a_hard_off_for_the_worker_read_but_not_for_the_decay_sql(
    db_engine, auth_on
):
    await _push(_snapshot("forbidden", memoryGrants={"deep": _off()}))
    await _push(_snapshot("plain"))
    org = OrgSnapshot("org-f", True, True, {"deep": _off()})
    await _push(_snapshot("by-org", orgId="org-f"), org=org)
    sm = get_memory_sessionmaker()
    off, error = await gate.memory_off_verdict(sm, {"forbidden", "plain", "by-org", "ghost"})
    assert (off, error) == ({"forbidden", "by-org"}, None)
    async with sm() as session:
        assert not await session.scalar(select(principals.hard_off_exists(literal("forbidden"))))


async def test_the_deep_scope_carries_the_admin_default_the_forbid_and_the_users_own_lowering(
    db_engine, auth_on
):
    org = OrgSnapshot("org-d", True, True, {"deep": _on()})
    await _push(_snapshot("defaulted", orgId="org-d"), org=org)
    await _push(_snapshot("lowered", orgId="org-d", memorySelf={"deep": _off()}))
    await _push(_snapshot("forbidden", orgId="org-d", memoryGrants={"deep": _off()}))
    await _push(_snapshot("none"))
    sm = get_memory_sessionmaker()
    scopes = {}
    for user_id in ("defaulted", "lowered", "forbidden", "none", "ghost"):
        async with sm() as session:
            scopes[user_id] = await gate.load_deep_scope(session, user_id)
    assert (scopes["defaulted"].root_default, scopes["defaulted"].forbidden) == (True, False)
    assert (scopes["lowered"].root_default, scopes["lowered"].forbidden) == (False, False)
    assert (scopes["forbidden"].root_default, scopes["forbidden"].forbidden) == (False, True)
    assert (scopes["none"].root_default, scopes["none"].forbidden) == (False, False)
    assert (scopes["ghost"].root_default, scopes["ghost"].forbidden) == (False, False)
    assert gate.deep_forbidden({"forbidden": tuple(scopes["forbidden"])}, "forbidden")
    assert not gate.deep_forbidden({}, "forbidden")
    assert not gate.deep_forbidden({"x": (set(), set())}, "x")  # a bare pair is a valid entry


async def test_the_deep_scope_is_only_the_explicit_sets_in_local_mode(db_engine):
    await _push(_snapshot("u1", memoryGrants={"deep": _off()}))
    async with get_memory_sessionmaker()() as session:
        scope = await gate.load_deep_scope(session, "u1")
    assert (scope.root_default, scope.forbidden) == (False, False)


def test_the_root_default_only_decides_a_project_with_no_explicit_ancestor():
    assert deep_state_for_project("/w/app", set(), set(), root_default=True) is True
    assert deep_state_for_project("/w/app", set(), set()) is False
    assert deep_state_for_project("/w/app", set(), {"/w"}, root_default=True) is False
    assert deep_state_for_project("/w/app", {"/w"}, set(), root_default=False) is True
    assert deep_state_for_project("git:x/y", set(), set(), root_default=True) is True
    assert deep_state_for_project("git:x/y", set(), {"git:x/y"}, root_default=True) is False


@pytest.mark.parametrize(
    ("user", "defaults", "active", "enabled_at"),
    [
        ({"agentMemoryOptInAt": T0}, None, True, T0),
        ({}, None, False, None),
        ({}, {"agent": _on(T1)}, True, T1),
        ({"memoryGrants": {"agent": _on(T0)}}, {"agent": _off()}, True, T0),
        ({"agentMemoryOptInAt": T0}, {"agent": _off()}, False, None),
        ({"agentMemoryOptInAt": T0, "memoryGrants": {"agent": _off()}}, {"agent": _on()}, False, None),
        ({"memorySelf": {"agent": _off()}}, {"agent": _on(T1)}, False, None),
        ({"agentMemoryOptInAt": T0, "memorySelf": {"agent": _off()}}, None, False, None),
        ({"memorySelf": {"agent": {"reset_at": T1}}}, {"agent": _on(T0)}, True, T1),
        ({}, {"agent": _on(None)}, False, None),
        ({"agentMemoryOptInAt": T1}, {"agent": _on(T0)}, True, T1),
    ],
)
def test_the_agent_consent_window(user, defaults, active, enabled_at):
    window = agent_report_window(user, defaults)
    assert (window.active, window.enabled_at) == (active, enabled_at)
    assert agent_report_window(None, defaults).active is False


def test_a_judge_forbid_is_read_from_either_layer_and_an_on_is_a_default():
    forbidding = feature_state("judge", {"memoryGrants": {"judge": _off()}}, user_choice=True)
    assert (forbidding.effective, forbidding.reason) == (False, "forbidden")
    assert feature_state("judge", {}, org_defaults={"judge": _off()}, user_choice=True).reason == (
        "forbidden"
    )
    on_default = feature_state(
        "judge", {"memoryGrants": {"judge": _on()}}, org_defaults={"judge": _on()}
    )
    assert (on_default.effective, on_default.reason) == (True, "admin_default")
    beside_on = feature_state(
        "judge", {"memoryGrants": {"judge": _on()}}, org_defaults={"judge": _off()}
    )
    assert (beside_on.effective, beside_on.reason) == (False, "forbidden")


async def test_the_judge_forbid_predicate_matches_the_python_reader(db_engine):
    org_forbid = OrgSnapshot("org-j", True, True, {"judge": _off()})
    await _push(_snapshot("by-org", orgId="org-j"), org=org_forbid)
    await _push(_snapshot("by-user", memoryGrants={"judge": _off()}))
    await _push(_snapshot("clear"))
    await _push(_snapshot("on-ignored", memoryGrants={"judge": _on()}))
    await _push(_snapshot("garbage", memoryGrants={"judge": {"state": "OFF"}}))
    sm = get_memory_sessionmaker()
    async with sm() as session:
        forbidden = {
            uid
            for uid in await session.scalars(
                select(MemoryPrincipal.userId).where(principals.judge_forbidden())
            )
        }
    assert forbidden == {"by-org", "by-user"}


async def test_the_judge_consent_reads_stop_at_a_forbid(db_engine):
    consenting = dict(
        usefulnessJudgeOptInAt=T0, usefulnessJudgeEnabledAt=T0, usefulnessJudgeEnabled=True
    )
    await _push(_snapshot("open", **consenting))
    await _push(_snapshot("shut", **consenting, memoryGrants={"judge": _off()}))
    async with get_memory_sessionmaker()() as session:
        assert await principals.list_judge_consenting_user_ids(session, limit=10) == ["open"]


def test_the_judge_verdict_treats_a_forbid_as_no_consent():
    own = {"enabled": True, "usefulnessJudgeEnabledAt": T0}
    assert judge_state(own).effective is True
    forbidden = own | {"memoryGrants": {"judge": _off()}}
    assert judge_state(forbidden).reason == "forbidden"
    assert judge_self_consented(forbidden) is False
    assert memory_state(
        memory_enabled=False, memory_self_enabled=True, memory_admin_enabled=True
    ).reason == "not_granted"
