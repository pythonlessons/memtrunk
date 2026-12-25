"""The memory service's own memory-on verdicts over its mirror.

``memory_state`` / ``memory_open`` / ``memory_hard_off`` are pure; ``hard_off_user_ids`` (the
worker's per-id read) and ``hard_off_exists`` (the decay scan's correlated SQL) are the same
verdict over ``memory_principal`` / ``memory_principal_org``. This pins the three against each
other over a full truth table, plus the two fail-open cases the worker depends on (a user with no
mirror row; local mode) and the one fail-closed case (a member whose org has no mirror row).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import pytest
from sqlalchemy import literal, select
from sqlalchemy.orm import aliased

from memtrunk_memory.ingestion import consolidation_memory_gate
from memtrunk_memory.repositories import principals
from memtrunk_memory.shared.memory_state import (
    HARD_OFF_REASONS,
    MemoryState,
    blocks_consolidation,
    memory_state,
)
from memtrunk_memory.shared.models import MemoryPrincipal, MemoryPrincipalOrg
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import memory_hard_off, memory_open
from tests.settings_support import reset_settings_caches

_BOOLS = (True, False)
_STAMP = "2026-01-01T00:00:00.000Z"
_ALL_ON = {"memory_enabled": True, "memory_self_enabled": True, "memory_admin_enabled": True}


@dataclass(frozen=True)
class _Org:
    """No Organization row for ``none``; ``missing`` names an org id the mirror has no row for."""

    key: str
    memory_on: bool = True
    active: bool = True
    named: bool = True
    mirrored: bool = True

    @property
    def org_id(self) -> str | None:
        return f"org-{self.key}" if self.named else None


_ORGS = (
    _Org("none", named=False),
    _Org("missing", mirrored=False),
    *(
        _Org(f"m{int(m)}a{int(a)}", memory_on=m, active=a)
        for m, a in itertools.product(_BOOLS, _BOOLS)
    ),
)


def _user_id(index: int) -> str:
    return f"user-{index:03d}"


async def _seed():
    """One principal per truth-table point; returns user id -> (org shape, flags)."""
    points = {}
    sm = get_memory_sessionmaker()
    async with sm() as session:
        session.add_all(
            MemoryPrincipalOrg(
                orgId=org.org_id, memoryEnabled=org.memory_on, active=org.active, syncedAt=_STAMP
            )
            for org in _ORGS
            if org.named and org.mirrored
        )
        grid = itertools.product(_BOOLS, _BOOLS, _BOOLS, _BOOLS, _ORGS)
        for index, (enabled, granted, admin_on, self_on, org) in enumerate(grid):
            user_id = _user_id(index)
            points[user_id] = (org, enabled, granted, admin_on, self_on)
            session.add(
                MemoryPrincipal(
                    userId=user_id,
                    enabled=enabled,
                    orgId=org.org_id,
                    memoryEnabled=granted,
                    memoryAdminEnabled=admin_on,
                    memorySelfEnabled=self_on,
                    syncedAt=_STAMP,
                )
            )
        await session.commit()
    return points


def _expected_hard_off(point) -> bool:
    org, enabled, granted, admin_on, self_on = point
    org_ok = not org.named or (org.mirrored and org.memory_on)
    org_active = not org.named or (org.mirrored and org.active)
    return not (enabled and org_active and org_ok and admin_on and self_on)


def test_memory_state_reasons_follow_the_fixed_term_order():
    assert memory_state(**_ALL_ON) == MemoryState(True, "on")
    assert memory_state(**_ALL_ON, local_mode=True, user_enabled=False) == MemoryState(
        True, "local"
    )
    assert memory_state(**_ALL_ON, user_enabled=False).reason == "user_disabled"
    assert memory_state(**_ALL_ON, org_active=False, org_memory_ok=False).reason == "org_inactive"
    assert memory_state(**_ALL_ON, org_memory_ok=False).reason == "org_off"
    off = {"memory_enabled": False, "memory_self_enabled": False, "memory_admin_enabled": False}
    assert memory_state(**off).reason == "admin_off"
    assert memory_state(**{**off, "memory_admin_enabled": True}).reason == "self_off"
    assert memory_state(**{**_ALL_ON, "memory_enabled": False}).reason == "not_granted"


def test_only_the_five_named_reasons_block_consolidation():
    assert HARD_OFF_REASONS == {"org_off", "org_inactive", "user_disabled", "admin_off", "self_off"}
    for reason in ("on", "local", "not_granted", *HARD_OFF_REASONS):
        state = MemoryState(reason in {"on", "local"}, reason)
        assert blocks_consolidation(state) is (reason in HARD_OFF_REASONS)


def test_a_user_lacking_only_the_grant_is_neither_open_nor_hard_off():
    kwargs = {"enabled": True, "memory_self_enabled": True, "memory_admin_enabled": True}
    kwargs |= {"org_id": None, "org_memory_enabled": None}
    assert memory_open(memory_enabled=False, **kwargs) is False
    assert memory_hard_off(memory_enabled=False, org_active=None, **kwargs) is False


def test_a_member_of_an_org_with_no_mirror_row_is_closed_and_hard_off():
    kwargs = {"enabled": True, "memory_enabled": True, "memory_self_enabled": True}
    kwargs |= {"memory_admin_enabled": True, "org_id": "ghost-org", "org_memory_enabled": None}
    assert memory_open(**kwargs) is False
    assert memory_hard_off(org_active=None, **kwargs) is True


def test_memory_open_ignores_the_org_active_flag_which_only_hard_off_reads():
    kwargs = {"enabled": True, "memory_enabled": True, "memory_self_enabled": True}
    kwargs |= {"memory_admin_enabled": True, "org_id": "o", "org_memory_enabled": True}
    assert memory_open(**kwargs) is True
    assert memory_hard_off(org_active=False, **kwargs) is True
    assert memory_hard_off(org_active=True, **kwargs) is False


async def test_the_repository_read_and_the_sql_twin_match_the_pure_verdict(db_engine):
    points = await _seed()
    expected = {user_id for user_id, point in points.items() if _expected_hard_off(point)}
    assert 0 < len(expected) < len(points)

    sm = get_memory_sessionmaker()
    async with sm() as session:
        assert await principals.hard_off_user_ids(session, list(points)) == expected
        outer = aliased(MemoryPrincipal)  # the real use correlates a foreign column
        by_exists = set(
            await session.scalars(
                select(outer.userId).where(principals.hard_off_exists(outer.userId))
            )
        )
    assert by_exists == expected


async def test_the_truth_table_is_not_vacuous(db_engine):
    """Every hard-off term is the deciding one somewhere, and a grant-less user is in neither set."""
    points = await _seed()
    reasons = {
        memory_state(
            user_enabled=enabled,
            memory_enabled=granted,
            memory_admin_enabled=admin_on,
            memory_self_enabled=self_on,
            org_memory_ok=not org.named or (org.mirrored and org.memory_on),
            org_active=not org.named or (org.mirrored and org.active),
        ).reason
        for org, enabled, granted, admin_on, self_on in points.values()
    }
    assert reasons == {
        "on",
        "user_disabled",
        "org_inactive",
        "org_off",
        "admin_off",
        "self_off",
        "not_granted",
    }


async def test_a_user_with_no_mirror_row_is_never_hard_off(db_engine):
    sm = get_memory_sessionmaker()
    async with sm() as session:
        assert await principals.hard_off_user_ids(session, ["ghost"]) == set()
        assert not await session.scalar(select(principals.hard_off_exists(literal("ghost"))))


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    yield
    reset_settings_caches()


async def test_the_worker_verdict_reads_the_mirror_in_auth_mode(db_engine, auth_on):
    points = await _seed()
    expected = {user_id for user_id, point in points.items() if _expected_hard_off(point)}

    off, error = await consolidation_memory_gate.memory_off_verdict(
        get_memory_sessionmaker(), set(points)
    )

    assert (off, error) == (expected, None)


async def test_the_worker_verdict_is_empty_in_local_mode(db_engine):
    await _seed()

    off, error = await consolidation_memory_gate.memory_off_verdict(
        get_memory_sessionmaker(), {_user_id(0), _user_id(1)}
    )

    assert (off, error) == (set(), None)


async def test_a_lookup_error_is_returned_not_raised_and_not_read_as_on(
    db_engine, auth_on, monkeypatch
):
    async def boom(*_args, **_kwargs):
        raise RuntimeError("gate store down")

    monkeypatch.setattr(principals, "hard_off_user_ids", boom)
    monkeypatch.setattr(principals, "get_gate_inputs", boom)

    off, error = await consolidation_memory_gate.memory_off_verdict(
        get_memory_sessionmaker(), {"u1"}
    )

    assert off == set()
    assert isinstance(error, RuntimeError)
    async with get_memory_sessionmaker()() as session:
        with pytest.raises(consolidation_memory_gate.MemoryGateDiscard) as raised:
            await consolidation_memory_gate.require_memory_on(session, "u1", "/w/p")
    assert isinstance(raised.value.error, RuntimeError)
