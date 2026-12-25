"""Which share-pool members one request's recall pools in (memory project sharing).

The scope only ever widens from here, so every failure answers with the caller alone.
"""

from __future__ import annotations

from typing import AbstractSet

from ..repositories import principals
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.linked_sets import switch_reader
from ..shared.platform.logs import logger
from ..shared.principal import same_organization
from ..shared.project_scope import expand_project_scope, is_share_eligible
from ..shared.request_state import RequestStateCarrier
from ..shared.runtime_config import bool_setting


def asks_own_rows(request: RequestStateCarrier) -> bool:
    """Whether *request* asks for the rows of the caller only."""
    return bool(getattr(request.state, "_memory_own_rows_only", False))


def _member_authorized_keys(
    project: str, links: dict[str, str], enabled: AbstractSet[str], disabled: AbstractSet[str]
) -> frozenset[str]:
    """Only an owner's own links and inject cascade can authorize their pooled aliases."""
    keys = expand_project_scope(links, project)
    read = switch_reader(enabled, disabled)
    # The default of recall is on.
    return frozenset(
        key for key in ([keys] if isinstance(keys, str) else keys) if read(key, True)[0]
    )


async def _share_members(
    user_id: str, project: str, authorized: dict[str, frozenset[str]]
) -> str | list[str]:
    """*user_id* widened to every share-pool member of *project* eligible to be pooled in,
    caller STRICTLY at index 0 — or the bare *user_id* when nothing widens.

    Called only with the master switch already on (see ``_expand_share_scope``), and
    fail-CLOSED by that caller's single try/except: this may raise freely, and every raise
    degrades to the caller alone.

    Four narrowings, in order. Every principal is read from the memory-owned mirror, and a
    principal that is MISSING is excluded, never assumed eligible. The read takes only the members
    of the organization of *user_id*:

    * *user_id* must itself hold an active row for *project* AND have an enabled principal — sharing is
      symmetric, so a non-member neither gives nor receives.
    * A candidate must be in the caller's OWN org (``same_organization``). A person without an
      org is pooled with nobody, in either direction. The join checks the same rule, but a pool
      row outlives an org change and an older version stored rows of people without an org, so
      this check is the one that decides.
    * A candidate must be ``enabled``: a disabled account's memories are not pooled into
      anyone's recall.
    * A candidate must pass ``is_share_eligible`` on their OWN gates — the additive-never-
      a-bypass rule (their per-project inject cascade, read through batched ON/OFF key sets, with
      the linked keys of that member resolved).

    Index 0 is load-bearing beyond ordering: ``retrieval/recall.py::_metrics_user_id``
    reads it as "the requesting caller" when attributing a pooled recall's metrics.
    """
    from ..repositories import memory_project_share  # noqa: PLC0415

    async with get_memory_sessionmaker()() as db:
        rows = await memory_project_share.org_members(db, project, user_id)
        mirrored = {member.userId: member for member in rows}
        if (caller := mirrored.get(user_id)) is None or not caller.enabled:
            return user_id
        _, org_defaults = await principals.get_org_gate(db, caller.orgId)
        candidates = [
            member_id
            for member_id, member in mirrored.items()
            if member_id != user_id
            and same_organization(member.orgId, caller.orgId)
            and member.enabled
        ]
        scopes = await principals.load_inject_scopes(
            db, {member_id: mirrored[member_id].links for member_id in candidates}
        )
        eligible: dict[str, frozenset[str]] = {}
        for member_id, scope in scopes.items():
            member = mirrored[member_id]
            enabled, disabled = scope.explicit_on, scope.explicit_off
            if is_share_eligible(
                project,
                enabled,
                disabled,
                memory_enabled=member.memoryEnabled,
                memory_self_enabled=member.memorySelfEnabled,
                memory_admin_enabled=member.memoryAdminEnabled,
                org_defaults=org_defaults,
            ):
                eligible[member_id] = _member_authorized_keys(
                    project, member.links, enabled, disabled
                )
    if not eligible:
        return user_id
    authorized.update(eligible)
    return [user_id, *eligible]


async def _expand_share_scope(
    request: RequestStateCarrier,
    user_id: str,
    project: str | None,
    authorized: dict[str, frozenset[str]] | None = None,
) -> str | list[str]:
    """Widen *user_id* to *project*'s share pool (memory project-sharing), or leave
    it alone. Cached per request on request.state, keyed on the project it resolved for.

    **Fail-CLOSED — the one resolver on this path that is.** Every sibling in
    ``recall_injection`` (``_inject_scope``, ``_expand_project_scope``, ``_recall_scope``'s
    cross-project read) fails OPEN, because their failures narrow or restore pre-existing
    behavior. This one WIDENS whose memories a caller sees, so a failure that resolved "wider"
    would be a cross-user leak rather than a degraded feature: the master-switch read, the membership
    lookup and every per-member eligibility fetch therefore sit under ONE try/except with
    ONE degraded answer — the caller alone. Same discipline, and the same reasoning, as
    ``auth.dependencies.org_member_sees_usage``.

    The OUTER gate is unchanged: a request whose share lookup failed still proceeds with
    its own memory, exactly as today. Only the widening is refused, never the recall.

    Returns the bare *user_id* — not a singleton list — on every non-widening path, so the
    sharing-off hot path stays byte-identical to pre-sharing behavior by construction
    rather than by relying on ``_ownership_clause``'s scalar/one-element-IN equivalence.

    A None *project* can never match a ``(project, userId)`` membership row, so it returns
    unchanged without touching the DB. That is also what makes admin cross-project recall
    (``memoryCrossProject``) safe: ``_recall_scope`` passes the EFFECTIVE project, which is
    None there, and an unscoped recall has no single pool that could authorize widening it.
    A request for the own rows of the caller only reads no pool either.
    """
    if project is None or asks_own_rows(request):
        return user_id
    cached = getattr(request.state, "_memory_share_scope", None)
    if cached is not None and cached[0] == project:
        if authorized is not None:
            authorized.update(cached[2])
        return cached[1]
    resolved: dict[str, frozenset[str]] = {}
    try:
        if not bool_setting("memoryProjectSharingEnabled"):
            return user_id  # master switch off: zero DB work, and nothing worth caching
        scope = await _share_members(user_id, project, resolved)
    except Exception as exc:  # noqa: BLE001 — fail-CLOSED: never widen on an unresolved lookup
        logger.warn(
            f"[memory] share-scope lookup failed for user_id={user_id}: {type(exc).__name__}"
        )
        return user_id
    request.state._memory_share_scope = (project, scope, resolved)
    if authorized is not None:
        authorized.update(resolved)
    return scope
