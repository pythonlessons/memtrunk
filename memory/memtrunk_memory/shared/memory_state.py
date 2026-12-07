"""The memory-side evaluator of "is memory on for this user" and of the admin memory layers (a leaf:
imports nothing).

This is the twin of the gateway's ``memory_gate``: the same terms in the same order, over the memory
service's own mirror instead of a live user row. This package may not import the gateway, so the two
are separate implementations and the gateway's memory-gate parity test pins them together over the
full truth table. Change a term here and in the gateway module together.

Terms, first failing one names the ``reason``:

    1. ``local``          - the verdict is ON; nothing below is consulted.
    2. user enabled
    3. org active
    4. org memory gate
    5. ``memoryAdminEnabled``  - the admin hard gate
    6. ``memorySelfEnabled``   - the user's own opt-out
    7. the admin grant         - ``memoryEnabled`` OR an org default ``memory: on``

``blocks_consolidation`` is the worker's narrower "memory is hard OFF" verdict (terms 2 to 6) plus an
admin FORBID of Deep memory. The admin grant (term 7) never gates consolidation: Deep memory is a
self-scoped per-project opt-in that works without it. Callers pass only the terms their surface
really has; the rest stay permissive.

The admin layers (``Organization.memoryDefaults``, ``User.memoryGrants``, the user's ``memorySelf``)
arrive as the raw JSON the gateway mirrors. ``off`` FORBIDS a feature, ``on`` is a default the user
may switch off, absent means inherit; the parsers read every malformed entry as unset and never
raise. ``feature_state`` is the cascade (platform gates, admin off, the user's own choice, admin on,
built-in default) for Deep memory, agent memory and the usefulness judge. Agent memory is
FORWARD-ONLY when its consent derives from an admin default: ``agent_report_window`` reports the
instant before which no content may be ingested. The judge has a per-project layer too and resolves
through ``judge_state`` (first match wins, an admin ``off`` at any scope forbids).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, Literal, NamedTuple, cast

MemoryReason = Literal[
    "on",
    "local",
    "org_off",
    "org_inactive",
    "user_disabled",
    "admin_off",
    "self_off",
    "not_granted",
]

HARD_OFF_REASONS: Final[frozenset[MemoryReason]] = frozenset(
    {"org_off", "org_inactive", "user_disabled", "admin_off", "self_off"}
)


@dataclass(frozen=True, slots=True)
class MemoryState:
    effective: bool
    reason: MemoryReason


def memory_state(
    *,
    memory_enabled: bool,
    memory_self_enabled: bool,
    memory_admin_enabled: bool,
    user_enabled: bool = True,
    org_memory_ok: bool = True,
    org_active: bool = True,
    local_mode: bool = False,
    org_defaults: object = None,
) -> MemoryState:
    if local_mode:
        return MemoryState(True, "local")
    if not user_enabled:
        return MemoryState(False, "user_disabled")
    if not org_active:
        return MemoryState(False, "org_inactive")
    if not org_memory_ok:
        return MemoryState(False, "org_off")
    if not memory_admin_enabled:
        return MemoryState(False, "admin_off")
    if not memory_self_enabled:
        return MemoryState(False, "self_off")
    if not memory_enabled and not org_grants_memory(org_defaults):
        return MemoryState(False, "not_granted")
    return MemoryState(True, "on")


def blocks_consolidation(state: MemoryState | FeatureState) -> bool:
    return state.reason in HARD_OFF_REASONS or state.reason == "forbidden"


Feature = Literal["deep", "agent", "judge"]
AdminState = Literal["on", "off"]
Scope = Literal["org", "user", "project"]
Source = Literal[
    "admin-forbidden", "user-off", "user-on", "admin-user", "admin-org", "admin-project", "built-in"
]
FeatureReason = Literal[
    "on",
    "local",
    "org_off",
    "org_inactive",
    "user_disabled",
    "admin_off",
    "self_off",
    "not_granted",
    "forbidden",
    "user_off",
    "user_on",
    "admin_default",
    "built_in_on",
    "not_enabled",
]

_BOTH: Final[frozenset[AdminState]] = frozenset({"on", "off"})
_ADMIN_STATES: Final[dict[Scope, dict[str, frozenset[AdminState]]]] = {
    "org": {
        "memory": frozenset({"on"}),
        "deep": _BOTH,
        "agent": _BOTH,
        "judge": _BOTH,
    },
    "user": {"deep": _BOTH, "agent": _BOTH, "judge": _BOTH},
    "project": {"judge": _BOTH},
}
_SELF_FEATURES: Final[tuple[Feature, ...]] = ("deep", "agent", "judge")
_HARD_OFF_GATED: Final[frozenset[Feature]] = frozenset({"deep", "agent"})
_PLATFORM_SOURCE: Final[dict[str, Source]] = {
    "org_off": "admin-forbidden",
    "org_inactive": "admin-forbidden",
    "user_disabled": "admin-forbidden",
    "admin_off": "admin-forbidden",
    "self_off": "user-off",
}


@dataclass(frozen=True, slots=True)
class Grant:
    state: AdminState
    at: str | None = None


@dataclass(frozen=True, slots=True)
class AdminValue:
    state: AdminState | None = None
    scope: Scope | None = None
    at: str | None = None


@dataclass(frozen=True, slots=True)
class FeatureState:
    effective: bool
    source: Source
    reason: FeatureReason
    since: str | None = None


def _entry_state(entry: object, accepted: frozenset[AdminState]) -> Grant | None:
    if not isinstance(entry, Mapping):
        return None
    state, at = entry.get("state"), entry.get("at")
    if not isinstance(state, str) or state not in accepted:
        return None
    return Grant(cast(AdminState, state), at if isinstance(at, str) and at else None)


def parse_admin_layer(raw: object, scope: Scope) -> dict[str, Grant]:
    """The valid entries of a raw ``memoryDefaults`` / ``memoryGrants`` value for *scope*."""
    if not isinstance(raw, Mapping):
        return {}
    return {
        feature: grant
        for feature, accepted in _ADMIN_STATES[scope].items()
        if (grant := _entry_state(raw.get(feature), accepted)) is not None
    }


def parse_self_choices(raw: object) -> dict[Feature, Grant]:
    """The valid entries of a raw ``memorySelf`` value: the user's OWN explicit choices."""
    if not isinstance(raw, Mapping):
        return {}
    return {
        feature: choice
        for feature in _SELF_FEATURES
        if (choice := _entry_state(raw.get(feature), _BOTH)) is not None
    }


def org_grants_memory(org_defaults: object) -> bool:
    """True when the org's raw ``memoryDefaults`` carries a valid ``memory: on``."""
    return bool(org_defaults) and "memory" in parse_admin_layer(org_defaults, "org")


def admin_value(feature: Feature, grants: object = None, defaults: object = None) -> AdminValue:
    """The winning admin value for *feature*: the user grant, else the org default, else unset.
    The judge is the exception: an org ``off`` beats a user ``on`` (a hard forbid, see
    :func:`judge_admin_value`)."""
    user_grant = parse_admin_layer(grants, "user").get(feature)
    org_grant = parse_admin_layer(defaults, "org").get(feature)
    if (
        feature == "judge"
        and user_grant is not None
        and user_grant.state == "on"
        and org_grant is not None
        and org_grant.state == "off"
    ):
        return AdminValue(org_grant.state, "org", org_grant.at)
    if user_grant is not None:
        return AdminValue(user_grant.state, "user", user_grant.at)
    if org_grant is not None:
        return AdminValue(org_grant.state, "org", org_grant.at)
    return AdminValue()


def _instant(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def self_reset_floor(raw: object, feature: Feature) -> str | None:
    entry = raw.get(feature) if isinstance(raw, Mapping) else None
    reset = entry.get("reset_at") if isinstance(entry, Mapping) else None
    return reset if _instant(reset) is not None else None


def _floored(at: str | None, floor: str | None) -> str | None:
    if at is None or floor is None or (moment := _instant(at)) is None:
        return at
    return floor if (reset := _instant(floor)) is not None and reset > moment else at


def user_choice(
    feature: Feature, user: Mapping[str, Any] | None, *, legacy_on: bool = False
) -> bool | None:
    """The user's OWN explicit choice: the ``memorySelf`` entry, else *legacy_on* (a pre-existing
    consent column that can only say "yes")."""
    if (entry := parse_self_choices((user or {}).get("memorySelf")).get(feature)) is not None:
        return entry.state == "on"
    return True if legacy_on else None


def deep_user_choice(user: Mapping[str, Any] | None) -> bool | None:
    """The user's global Deep-memory choice: only an explicit ``off`` exists (False), else None."""
    entry = parse_self_choices((user or {}).get("memorySelf")).get("deep")
    return False if entry is not None and entry.state == "off" else None


def feature_state(
    feature: Feature,
    user: Mapping[str, Any] | None,
    *,
    org_defaults: object = None,
    user_choice: bool | None = None,
    built_in: bool = False,
    org_memory_ok: bool = True,
    org_active: bool = True,
    user_enabled: bool = True,
    local_mode: bool = False,
) -> FeatureState:
    """The effective state of *feature* for *user*; the same cascade, in the same order, as the
    gateway's ``feature_state``. *user* is a mapping with the gateway's key names (``memoryEnabled``,
    ``memorySelfEnabled``, ``memoryAdminEnabled``, ``memoryGrants``, ``memorySelf``)."""
    platform = _platform_state(
        user,
        org_defaults=org_defaults,
        org_memory_ok=org_memory_ok,
        org_active=org_active,
        user_enabled=user_enabled,
        local_mode=local_mode,
    )
    if feature in _HARD_OFF_GATED and platform.reason in HARD_OFF_REASONS:
        return FeatureState(False, _PLATFORM_SOURCE[platform.reason], platform.reason)
    admin = admin_value(feature, (user or {}).get("memoryGrants"), org_defaults)
    if admin.state == "off":
        return FeatureState(False, "admin-forbidden", "forbidden", admin.at)
    if user_choice is not None:
        return FeatureState(
            user_choice,
            "user-on" if user_choice else "user-off",
            "user_on" if user_choice else "user_off",
        )
    if admin.state == "on":
        source: Source = "admin-user" if admin.scope == "user" else "admin-org"
        since = _floored(admin.at, self_reset_floor((user or {}).get("memorySelf"), feature))
        return FeatureState(True, source, "admin_default", since)
    return FeatureState(built_in, "built-in", "built_in_on" if built_in else "not_enabled")


def _platform_state(
    user: Mapping[str, Any] | None,
    *,
    org_defaults: object,
    org_memory_ok: bool,
    org_active: bool,
    user_enabled: bool,
    local_mode: bool,
) -> MemoryState:
    if local_mode:
        return MemoryState(True, "local")
    if user is None:
        return MemoryState(False, "user_disabled")
    return memory_state(
        memory_enabled=bool(user.get("memoryEnabled", False)),
        memory_self_enabled=bool(user.get("memorySelfEnabled", True)),
        memory_admin_enabled=bool(user.get("memoryAdminEnabled", True)),
        user_enabled=user_enabled,
        org_memory_ok=org_memory_ok,
        org_active=org_active,
        org_defaults=org_defaults,
    )


def deep_state(gate: Mapping[str, Any]) -> FeatureState:
    """The user-level Deep-memory verdict from one gate-inputs entry (``user`` mapping plus
    ``org_memory_ok`` / ``org_active`` / ``org_defaults``)."""
    user = gate["user"]
    return feature_state(
        "deep",
        user,
        org_defaults=gate.get("org_defaults"),
        org_memory_ok=gate["org_memory_ok"],
        org_active=gate["org_active"],
        user_enabled=user["enabled"],
        user_choice=deep_user_choice(user),
    )


def deep_root_default(state: FeatureState) -> bool:
    """Whether an admin Deep default is ON for the user: the root default of their projects."""
    return state.reason == "admin_default"


@dataclass(frozen=True, slots=True)
class AgentReportWindow:
    """Whether agent-reported memory is active for a user and the forward cutoff of what may be
    ingested (``enabled_at``): the user's own enable stamp, or an admin default's ``at``."""

    active: bool
    enabled_at: str | None = None


def agent_report_window(
    user: Mapping[str, Any] | None, org_defaults: object = None
) -> AgentReportWindow:
    """Agent-memory consent for *user* from the two admin layers and the user's own choice.

    The consent layers ONLY: the memory hard-off terms are the worker's own gate, so folding them
    in here would change a verdict with every layer empty. ``user`` supplies ``agentMemoryOptInAt``
    (a legacy ON), ``memorySelf`` and ``memoryGrants``; a missing row is never active. Consent the
    user gave themselves has no cutoff beyond their own stamp. Consent that derives from an admin
    default reaches content only from the default's timestamp (raised to the user's reset floor) on,
    and an admin-derived ON with no known timestamp reaches none at all: the guard fails closed.
    """
    if user is None:
        return AgentReportWindow(False)
    own_stamp = user.get("agentMemoryOptInAt")
    state = feature_state(
        "agent",
        {"memoryGrants": user.get("memoryGrants"), "memorySelf": user.get("memorySelf")},
        org_defaults=org_defaults,
        user_choice=user_choice("agent", user, legacy_on=own_stamp is not None),
    )
    if not state.effective:
        return AgentReportWindow(False)
    if state.reason == "admin_default":
        return AgentReportWindow(state.since is not None, state.since)
    entry = parse_self_choices(user.get("memorySelf")).get("agent")
    return AgentReportWindow(True, own_stamp or (entry.at if entry else None))


def project_admin_grant(project: Mapping[str, Any] | None) -> Grant | None:
    """The master admin's per-project judge value of a mirrored project row (None = unset)."""
    if project is None:
        return None
    entry = {"state": project.get("judgeAdminValue"), "at": project.get("judgeGrantedAt")}
    return _entry_state(entry, _ADMIN_STATES["project"]["judge"])


def judge_admin_value(
    user: Mapping[str, Any] | None, project: Mapping[str, Any] | None, org_defaults: object = None
) -> AdminValue:
    """``off`` if ANY scope (the project, the user grant or the org default) holds one, else the most
    specific ``on`` (project, then user, then org), else unset."""
    base = admin_value("judge", (user or {}).get("memoryGrants"), org_defaults)
    grant = project_admin_grant(project)
    if grant is None or (grant.state == "on" and base.state == "off"):
        return base
    return AdminValue(grant.state, "project", grant.at)


def judge_self_off(user: Mapping[str, Any] | None) -> bool:
    """Whether the user's own global choice is a recorded judge OFF (``memorySelf.judge``), which is
    sticky against every admin ``on``. A ``memorySelf.judge`` ``on`` is not consent."""
    entry = parse_self_choices((user or {}).get("memorySelf")).get("judge")
    return entry is not None and entry.state == "off"


_ADMIN_SOURCE: Final[dict[Scope, Source]] = {
    "project": "admin-project",
    "user": "admin-user",
    "org": "admin-org",
}


def judge_state(
    user: Mapping[str, Any] | None,
    project: Mapping[str, Any] | None = None,
    org_defaults: object = None,
) -> FeatureState:
    """The usefulness judge's consent verdict for *user*, optionally for one *project* row. First
    match wins: the user row is enabled; an admin ``off`` at any scope forbids; the own per-project
    choice; the own global choice (sticky ``off``, ``usefulnessJudgeEnabledAt`` consents); an admin
    ``on`` (a default, forward-only); else off."""
    if user is None or not user.get("enabled", True):
        return FeatureState(False, "admin-forbidden", "user_disabled")
    admin = judge_admin_value(user, project, org_defaults)
    if admin.state == "off":
        return FeatureState(False, "admin-forbidden", "forbidden", admin.at)
    if project is not None and project.get("judgeDisabled") is True:
        return FeatureState(False, "user-off", "user_off")
    if project is not None and project.get("judgeEnabled") is True:
        return FeatureState(True, "user-on", "user_on")
    if judge_self_off(user):
        return FeatureState(False, "user-off", "user_off")
    if user.get("usefulnessJudgeEnabledAt") is not None:
        return FeatureState(True, "user-on", "user_on")
    if admin.state == "on" and admin.scope is not None:
        since = _floored(admin.at, self_reset_floor(user.get("memorySelf"), "judge"))
        return FeatureState(True, _ADMIN_SOURCE[admin.scope], "admin_default", since)
    return FeatureState(False, "built-in", "not_enabled")


class JudgeGate(NamedTuple):
    """Whether the judge may run, and the earliest instant an admin-derived consent reaches (None for
    the user's own consent, which has no cutoff)."""

    consented: bool
    cutoff: datetime | None


def judge_gate(
    user: Mapping[str, Any] | None,
    project: Mapping[str, Any] | None = None,
    *,
    event_ts: str | None = None,
    org_defaults: object = None,
) -> JudgeGate:
    """Whether the judge may run for *user* (and *project*), plus the forward-only cutoff. With
    *event_ts* an admin-derived consent reaches only an event at or after its cutoff; an unparseable
    timestamp or an undated admin ``on`` fails closed."""
    state = judge_state(user, project, org_defaults)
    if not state.effective:
        return JudgeGate(False, None)
    if state.reason != "admin_default":
        return JudgeGate(True, None)
    cutoff = _instant(state.since)
    if event_ts is None:
        return JudgeGate(True, cutoff)
    moment = _instant(event_ts)
    return JudgeGate(cutoff is not None and moment is not None and moment >= cutoff, cutoff)


def judge_self_consented(
    user: Mapping[str, Any] | None,
    org_defaults: object = None,
    project: Mapping[str, Any] | None = None,
) -> bool:
    """Whether the judge's consent is the user's OWN (never an admin default), net of an admin forbid.
    What tool-result excerpts require: admin-derived consent never unlocks them."""
    state = judge_state(user, project, org_defaults)
    return state.effective and state.reason != "admin_default"


def judge_own_since(
    user: Mapping[str, Any] | None,
    project: Mapping[str, Any] | None = None,
    org_defaults: object = None,
) -> str | None:
    """The instant the user's OWN global judge opt-in reads forward from, or None when the consent is
    a per-project own consent, an admin default or none at all."""
    own = (project or {}).get("judgeEnabled") is not True
    if not own or judge_state(user, project, org_defaults).reason != "user_on":
        return None
    return (user or {}).get("usefulnessJudgeEnabledAt")


def judge_event_allowed(
    user: Mapping[str, Any] | None,
    project: Mapping[str, Any] | None,
    event_ts: str,
    org_defaults: object = None,
) -> bool:
    """Whether the judge may read one event, at its ISO *event_ts*, of the user's *project*."""
    if not judge_gate(user, project, event_ts=event_ts, org_defaults=org_defaults).consented:
        return False
    since = judge_own_since(user, project, org_defaults)
    return since is None or event_ts >= since


def _utc_iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class JudgeConsent:
    """One user's judge consent over their projects, for a reader that gates EVENTS (each carries a
    project key and a timestamp). *projects* maps a project key to its mirrored project row; an event
    whose project has no row resolves at user level."""

    user: Mapping[str, Any]
    org_defaults: object
    projects: Mapping[str, Mapping[str, Any]]

    @classmethod
    def of(
        cls,
        user: Mapping[str, Any],
        org_defaults: object,
        project_rows: Iterable[Mapping[str, Any]],
    ) -> JudgeConsent:
        return cls(user, org_defaults, {row["project"]: row for row in project_rows})

    def _row(self, project: str | None) -> Mapping[str, Any] | None:
        return None if project is None else self.projects.get(project)

    def allows(self, project: str | None, event_ts: str) -> bool:
        """:func:`judge_event_allowed` for one event of *project*."""
        return judge_event_allowed(self.user, self._row(project), event_ts, self.org_defaults)

    def _consenting_rows(self) -> list[Mapping[str, Any] | None]:
        return [
            row
            for row in (None, *self.projects.values())
            if judge_gate(self.user, row, org_defaults=self.org_defaults).consented
        ]

    @property
    def consenting(self) -> bool:
        """Whether the user-level scope or any project consents (an event is gated by ``allows``)."""
        return bool(self._consenting_rows())

    @property
    def since(self) -> str | None:
        """A lower bound on the event instants that can pass :meth:`allows`; None when some consenting
        scope has no floor."""
        floors = []
        for row in self._consenting_rows():
            cutoff = judge_gate(self.user, row, org_defaults=self.org_defaults).cutoff
            floor = judge_own_since(self.user, row, self.org_defaults) or (
                cutoff and _utc_iso(cutoff)
            )
            if not floor:
                return None
            floors.append(floor)
        return min(floors, default=None)
