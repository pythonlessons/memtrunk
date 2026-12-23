"""Pure principal types and the one memory-side consent derivation.

A principal is memory's mirror of a gateway user (see ``shared.models.MemoryPrincipal``).
The snapshot dataclasses are the write shape the gateway builds and pushes; their field names
are the mirror column names on purpose, so the push payload and the table cannot drift apart.
``memory_open`` is the SINGLE place memory decides whether a user's memory is switched on, and
``memory_hard_off`` the single place it decides the worker must stop spending on them; both are
thin adapters over ``memory_state``. The gateway computes the same cascade in
``memory_gate.memory_state`` and a parity test pins the two together. A SQL predicate that needs
a different subset (agent-report consent) reads the raw columns itself and never reuses these.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .memory_state import blocks_consolidation, deep_state, memory_state
from .project_scope import ProjectInjectScope


@dataclass(frozen=True, slots=True)
class ProjectStateSnapshot:
    project: str
    enabled: bool
    injectDisabled: bool
    captureEnabled: bool
    deepMemoryEnabled: bool
    deepMemoryDisabled: bool
    judgeAdminValue: str | None = None
    judgeGrantedAt: str | None = None
    judgeEnabled: bool = False
    judgeDisabled: bool = False


@dataclass(frozen=True, slots=True)
class PrincipalSnapshot:
    userId: str
    enabled: bool
    approvedAt: str | None
    role: str
    orgId: str | None
    memoryEnabled: bool
    memorySelfEnabled: bool
    memoryAdminEnabled: bool
    sessionContentOptIn: bool
    captureUnattributedEnabled: bool
    agentMemoryOptInAt: str | None
    usefulnessJudgeOptInAt: str | None
    usefulnessJudgeEnabledAt: str | None
    usefulnessCrosscheckOptInAt: str | None
    usefulnessJudgeEnabled: bool
    summarizerFallbackAllowed: bool = False
    links: Mapping[str, str] = field(default_factory=dict)
    projects: tuple[ProjectStateSnapshot, ...] = ()
    memoryGrants: Mapping[str, Any] = field(default_factory=dict)
    memorySelf: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OrgSnapshot:
    orgId: str
    memoryEnabled: bool
    active: bool
    memoryDefaults: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PrincipalView:
    """One user's mirrored state as a recall request needs it: the consent verdict, the user's
    own path/git link map, and their resolved per-project inject scope. Loaded once per request
    and never cached across requests, so a console change lands on the very next one.

    ``agent_allowed`` is the consent for agent reports (``agent_report_window``) and
    ``agent_since`` is the start of that consent. The default is closed."""

    user_id: str
    org_id: str | None
    open: bool
    links: Mapping[str, str]
    scope: ProjectInjectScope
    agent_allowed: bool = False
    agent_since: str | None = None


def same_organization(org_id: str | None, other_org_id: str | None) -> bool:
    """Whether two people belong to one organization, the condition for every pooled read. Two
    people without an organization have nothing in common, so None never equals None here."""
    return bool(org_id) and org_id == other_org_id


def memory_open(
    *,
    enabled: bool,
    memory_enabled: bool,
    memory_self_enabled: bool,
    memory_admin_enabled: bool,
    org_id: str | None,
    org_memory_enabled: bool | None,
    org_defaults: object = None,
) -> bool:
    """Whether this user's memory is switched on right now: the user is enabled, all three of
    their memory flags are on (the grant may be the org's default ``memory: on`` in *org_defaults*),
    and their org (when they have one) is mirrored AND permits memory.
    ``org_memory_enabled`` is None when the org has no mirror row. That is CLOSED for a member
    with an ``org_id``: stricter than the gateway, which treats an unknown org as unrestricted,
    because a consent gate must not widen on a row it cannot see.

    This is the user-facing gate and it stays closed on anything unknown. It leaves the org's
    ``active`` flag out, exactly as the gateway's request-path verdict does; ``memory_hard_off``
    is the only verdict that reads it.
    """
    return memory_state(
        user_enabled=enabled,
        memory_enabled=memory_enabled,
        memory_self_enabled=memory_self_enabled,
        memory_admin_enabled=memory_admin_enabled,
        org_memory_ok=org_id is None or org_memory_enabled is True,
        org_defaults=org_defaults,
    ).effective


def memory_hard_off(
    *,
    enabled: bool,
    memory_enabled: bool,
    memory_self_enabled: bool,
    memory_admin_enabled: bool,
    org_id: str | None,
    org_memory_enabled: bool | None,
    org_active: bool | None,
    memory_grants: object = None,
    memory_self: object = None,
    org_defaults: object = None,
) -> bool:
    """Whether this user's memory is hard OFF - a state that must stop LLM consolidation: the user
    is disabled, their org is suspended or has memory off (or is not mirrored), the admin or the
    user switched memory off, or an admin layer FORBIDS Deep memory. A user who merely lacks the
    ``memoryEnabled`` grant is NOT hard off, and neither is one who turned Deep memory off
    themselves."""
    return blocks_consolidation(
        deep_state(
            {
                "user": {
                    "enabled": enabled,
                    "memoryEnabled": memory_enabled,
                    "memorySelfEnabled": memory_self_enabled,
                    "memoryAdminEnabled": memory_admin_enabled,
                    "memoryGrants": memory_grants,
                    "memorySelf": memory_self,
                },
                "org_memory_ok": org_id is None or org_memory_enabled is True,
                "org_active": org_id is None or org_active is True,
                "org_defaults": org_defaults,
            }
        )
    )
