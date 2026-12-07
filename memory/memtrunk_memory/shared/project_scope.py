"""Pure per-project dimension-scope resolution for Deep memory and inject.

Two per-project dimensions resolve their
effective state through the SAME nearest-explicit-ancestor cascade and differ in exactly one
value: what a project with no explicit ancestor anywhere up its path falls back to. Deep memory
is opt-in, so that root default is OFF; inject is opt-out, so it is ON — nothing that
injected before the cascade goes dark. Both gates delegate here so the decision is unit-testable
in isolation, and a single implementation is what stops the two dimensions drifting apart again.

Lives in ``shared`` because both ``ingestion`` (the consolidation gate) and ``retrieval`` (the
recall scope) need it, and ``shared`` is the only sub-package every other one may import (the
layering DAG). Mirrored BY CONVENTION in the host application's frontend (which renders the same
inherited-vs-explicit tree) — keep the rules in step. ``memory/`` may import config/store/
shared/platform/logs/db + ML libs but NOT the host application's modules (the app dependency
graph), so the trivial path-segment logic is duplicated here rather than reusing the host's
project-path helper.

``path_segments`` / ``is_ancestor_or_self`` are PUBLIC and re-exported through ``memory/api.py``:
the host application's project resolver has a descendant->established-root project fold
that resolves the same whole-``/``-segment ancestor relation these two gates cascade over,
and one notion of path ancestry that the fold and the cascades share is what stops a
folded key and its inject/Deep state disagreeing about who its ancestors are.
"""

from __future__ import annotations

from collections.abc import Mapping, Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any

from .memory_service_wire import wire_str_set
from .memory_state import memory_state

_NO_PROJECT = "(none)"  # display sentinel for the NULL-project bucket — canonical definition


def path_segments(path: str) -> list[str]:
    """Real filesystem-path segments of *path* (empty parts dropped)."""
    return [s for s in path.split("/") if s]


def is_ancestor_or_self(ancestor: str, project: str) -> bool:
    """True iff *ancestor* is *project* itself or one of its filesystem-path ancestors, matched on
    whole ``/``-segments so ``/a/b`` covers ``/a/b/c`` but never the sibling ``/a/bc``."""
    a = path_segments(ancestor)
    p = path_segments(project)
    return len(a) <= len(p) and p[: len(a)] == a


def tri_state_for_project(
    project: str, enabled: AbstractSet[str], disabled: AbstractSet[str], *, root_default: bool
) -> bool:
    """Effective state of one per-project dimension for *project* under the ancestor rule.

    A filesystem-path project follows its NEAREST explicitly-set ancestor (longest matching
    segment-prefix, self included) across the *enabled* and *disabled* sets; a nearer explicit-OFF
    overrides an inherited-ON (nearest-ancestor-wins). No explicitly-set ancestor at all →
    *root_default*. A ``git:`` identity key is NOT a filesystem path — exact membership only, no
    prefix logic (it is its own project), so a path-shaped ``git:`` ancestor never covers it. A key
    in BOTH sets resolves the DISABLED way (fail-safe; unreachable via the mutually-exclusive repo
    setters, but neither gate may over-consolidate or over-inject on a corrupt pair).
    """
    if project.startswith("git:"):
        if project in disabled:
            return False
        return project in enabled or root_default
    best_len = -1
    best_on = False
    # Iterate disabled first: at equal depth (only possible for the same key in both sets) the
    # strict `>` keeps the disabled reading — fail-safe.
    for keys, state in ((disabled, False), (enabled, True)):
        for key in keys:
            if key.startswith("git:") or not is_ancestor_or_self(key, project):
                continue
            depth = len(path_segments(key))
            if depth > best_len:
                best_len, best_on = depth, state
    return best_on if best_len >= 0 else root_default


def expand_project_scope(links: Mapping[str, str], project: str) -> str | list[str]:
    """Widen *project* to every key sharing its git identity, per *links* (one user's
    pathKey -> gitKey map). Returns *project* unchanged when it doesn't participate in
    *links* at all — the hot-path no-op. Otherwise a deterministically sorted list of the
    gitKey plus every pathKey mapped to it (always including *project* itself).

    Twin of the host application's project-links ``expand_project_scope``, which routing keeps; a
    parity test pins the two together (memory may not import the gateway repository).
    """
    git_key = links.get(project) or (project if project in links.values() else None)
    if git_key is None:
        return project
    return sorted({git_key, *(path for path, git in links.items() if git == git_key)})


def deep_state_for_project(
    project: str,
    enabled: AbstractSet[str],
    disabled: AbstractSet[str],
    *,
    root_default: bool = False,
) -> bool:
    """Effective Deep-memory state for *project*: the shared cascade, opt-in default.

    No explicitly-set ancestor → *root_default*, which is OFF unless the user's ADMIN default for
    Deep memory is ON (``memory_state.deep_root_default``): LLM extraction costs money per session
    and must never run on a project nobody opted in, and an admin default is the one other party
    who may opt a user's projects in. A project the user set explicitly (on OR off) still wins. An
    admin FORBID is not expressed here: it is a user-level verdict the callers apply BEFORE any
    project, because it overrides even an explicit project ON.
    """
    return tri_state_for_project(project, enabled, disabled, root_default=root_default)


def inject_state_for_project(
    project: str, enabled: AbstractSet[str], disabled: AbstractSet[str]
) -> bool:
    """Effective memory-inject state for *project*: the shared cascade, opt-out default.

    No explicitly-set ancestor → ON. This deliberately DIVERGES from deep_state_for_project's
    opt-in OFF: inject has always been on by default, and darkening every project that has no row
    would be a silent regression for every user rather than a fix.
    """
    return tri_state_for_project(project, enabled, disabled, root_default=True)


def is_share_eligible(
    project: str,
    enabled: AbstractSet[str],
    disabled: AbstractSet[str],
    *,
    memory_enabled: bool,
    memory_self_enabled: bool,
    memory_admin_enabled: bool,
    org_defaults: object = None,
) -> bool:
    """Whether ONE share-pool member's rows may be pooled into a POOLMATE's recall of
    *project* — project sharing. *enabled* / *disabled* are that member's
    OWN explicit inject key sets, never the recalling caller's.

    Additive, never a bypass: sharing widens WHOSE rows a recall may see, and may never
    override a gate the owner already set for themselves. So an owner qualifies only when
    every gate that would let their OWN request recall for *project* still says yes — the
    master ``memoryEnabled`` opt-in, the admin's per-user ``memoryAdminEnabled`` gate,
    their own ``memorySelfEnabled`` toggle, AND *project*'s inject state resolving ON
    through the ancestor cascade over their sets (so a project they disabled only
    by an ancestor is excluded too).

    Deliberately per-OWNER and resolved BEFORE recall: ``recall``'s ``exclude_scope`` row
    filter carries exactly one caller's cascade and cannot tell which owner produced a
    row, so a pooled owner can only be vetted here — before their id enters the recall
    scope at all. Every id that survives this is already fully eligible, which is what
    lets the recall-side filter stay single-caller and unchanged.

    The three flags go through ``memory_state`` with its org, user-enabled and local-mode terms
    at their permissive defaults. The org terms are absent on purpose: the resolver only pools
    members of the caller's OWN org (and only ``enabled`` ones), and the caller's identical org
    gate has already passed upstream (``_memory_opt_in``) or there would be no recall to widen.

    *org_defaults* is the caller's org's raw ``memoryDefaults`` (the pool is same-org, so it is the
    member's too): an org default ``memory: on`` grants the member's own recall, so it must qualify
    them here too or their rows would silently drop out of a poolmate's recall.
    """
    return memory_state(
        memory_enabled=memory_enabled,
        memory_self_enabled=memory_self_enabled,
        memory_admin_enabled=memory_admin_enabled,
        org_defaults=org_defaults,
    ).effective and inject_state_for_project(project, enabled, disabled)


@dataclass(frozen=True, slots=True)
class ProjectInjectScope:
    """One caller's resolved inject scope — the explicit-ON / explicit-OFF project keys plus a
    per-instance memo, so a post-SQL row filter can ask "is this project's inject OFF?" per
    recalled row without re-walking the cascade for repeated keys.

    ``is_excluded(None)`` is ALWAYS False: a NULL-project row is global and is never
    disable-able, and the ``"(none)"`` display sentinel for that same bucket is not a
    real path either. The memo is short-lived by construction — one instance per request.
    """

    explicit_on: frozenset[str]
    explicit_off: frozenset[str]
    _memo: dict[str, bool] = field(default_factory=dict, repr=False, compare=False)

    def is_excluded(self, project: str | None) -> bool:
        """True iff *project*'s inject state resolves OFF through the ancestor cascade."""
        if project is None or project == _NO_PROJECT:
            return False
        if (excluded := self._memo.get(project)) is None:
            excluded = not inject_state_for_project(project, self.explicit_on, self.explicit_off)
            self._memo[project] = excluded
        return excluded

    def to_wire(self) -> dict[str, list[str]]:
        return {"explicit_on": sorted(self.explicit_on), "explicit_off": sorted(self.explicit_off)}

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> ProjectInjectScope:
        return cls(
            explicit_on=wire_str_set(data, "explicit_on"),
            explicit_off=wire_str_set(data, "explicit_off"),
        )
