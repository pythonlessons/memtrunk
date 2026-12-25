"""Memory's mirror of gateway identity: principal, org and per-project consent rows.

The gateway is the only writer (``upsert_*`` / ``delete_*`` / ``prune_orphans``, always on the
caller's session so the mirror commits or rolls back with the gateway write it reflects);
everything else in memory/ only reads. Every reader treats an absent row as "unknown", and
every consent caller turns unknown into DENY.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, fields
from typing import Any

from sqlalchemy import (
    ColumnElement,
    SQLColumnExpression,
    and_,
    delete,
    false,
    func,
    not_,
    or_,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared import extensions
from ..shared.linked_sets import resolve_linked_sets
from ..shared.models import (
    MemoryPrincipal,
    MemoryPrincipalOrg,
    MemoryPrincipalProject,
    MemoryInjectionQuery,
    UsefulnessToolExcerpt,
)
from ..shared.memory_state import AgentReportWindow, agent_report_window
from ..shared.platform.clock import now_iso
from ..shared.platform.logs import logger
from ..shared.principal import (
    OrgSnapshot,
    PrincipalSnapshot,
    PrincipalView,
    ProjectStateSnapshot,
    memory_hard_off,
    memory_open,
)
from ..shared.project_scope import ProjectInjectScope
from .memory_injection_query import delete_for_user as delete_recall_queries_for_user

_CHUNK = 500
_USER_FIELDS = tuple(
    f.name for f in fields(PrincipalSnapshot) if f.name not in {"links", "projects"}
)
_ORG_FIELDS = tuple(f.name for f in fields(OrgSnapshot))
_FRESH = {"populate_existing": True}


def _differs(row: Any, values: dict[str, Any]) -> bool:
    return any(getattr(row, name) != value for name, value in values.items())


async def _replace_projects(
    session: AsyncSession, user_id: str, projects: Iterable[ProjectStateSnapshot]
) -> bool:
    existing = {
        row.project: row
        for row in await session.scalars(
            select(MemoryPrincipalProject)
            .where(MemoryPrincipalProject.userId == user_id)
            .execution_options(**_FRESH)
        )
    }
    wanted = {state.project: asdict(state) for state in projects}
    changed = False
    for project, stale in existing.items():
        if project not in wanted:
            await session.delete(stale)
            changed = True
    for project, values in wanted.items():
        if (current := existing.get(project)) is None:
            session.add(MemoryPrincipalProject(userId=user_id, **values))
            changed = True
        elif _differs(current, values):
            for name, value in values.items():
                setattr(current, name, value)
            changed = True
    return changed


async def upsert_principal(session: AsyncSession, snapshot: PrincipalSnapshot) -> bool:
    """Make the mirror of *snapshot.userId* equal *snapshot*; True iff anything changed.

    A full replace, never a patch, so any two pushes for one user commute and the last writer
    wins with the state it just read. An unchanged snapshot writes nothing and keeps ``version``.
    Withdrawing usefulness-judge consent (a set timestamp becoming NULL) runs the registered
    erasure provider's user erase in the same transaction.
    """
    values = {name: getattr(snapshot, name) for name in _USER_FIELDS} | {
        "links": dict(snapshot.links),
        "memoryGrants": dict(snapshot.memoryGrants),
        "memorySelf": dict(snapshot.memorySelf),
    }
    row = (
        await session.scalars(
            select(MemoryPrincipal)
            .where(MemoryPrincipal.userId == snapshot.userId)
            .execution_options(**_FRESH)
        )
    ).first()
    projects_changed = await _replace_projects(session, snapshot.userId, snapshot.projects)
    if row is None:
        session.add(MemoryPrincipal(**values, version=1, syncedAt=now_iso()))
    elif _differs(row, values) or projects_changed:
        if row.usefulnessJudgeEnabledAt is not None and snapshot.usefulnessJudgeEnabledAt is None:
            await extensions.erasure_provider().erase_user(session, user_id=snapshot.userId)
        for name, value in values.items():
            setattr(row, name, value)
        row.version += 1
        row.syncedAt = now_iso()
    else:
        return False
    await session.flush()
    return True


async def list_judge_consenting_user_ids(session: AsyncSession, *, limit: int) -> list[str]:
    """Ids of enabled human users whose OWN judge consent is on, lowest id first, at most *limit*.

    The user's own consent alone (:func:`judge_consent_clause` without the admin default): this set
    decides whose tool-result excerpts are kept, and an admin-derived consent never unlocks them.
    The forbid and the own-off apply in SQL so the LIMIT counts only users who really consent.
    """
    return list(
        await session.scalars(
            select(MemoryPrincipal.userId)
            .where(judge_consent_clause(include_admin_default=False))
            .order_by(MemoryPrincipal.userId)
            .limit(limit)
        )
    )


async def get_judge_project_rows(session: AsyncSession, user_id: str) -> list[dict[str, Any]]:
    """The judge columns of each mirrored project row of *user_id*, shaped as
    ``memory_state.JudgeConsent`` reads them (a ``project`` key plus the four judge columns)."""
    rows = await session.scalars(
        select(MemoryPrincipalProject)
        .where(MemoryPrincipalProject.userId == user_id)
        .execution_options(**_FRESH)
    )
    return [
        {
            "project": row.project,
            "judgeAdminValue": row.judgeAdminValue,
            "judgeEnabled": row.judgeEnabled,
            "judgeDisabled": row.judgeDisabled,
            "judgeGrantedAt": row.judgeGrantedAt,
        }
        for row in rows
    ]


async def _erase_user_content(session: AsyncSession, user_id: str) -> None:
    """Drop the stores of scrubbed user content that outlive the mirror row: the rows that a
    registered erasure provider owns and the recall-query text."""
    await extensions.erasure_provider().erase_user(session, user_id=user_id)
    await delete_recall_queries_for_user(session, user_id=user_id)


async def delete_principal(session: AsyncSession, user_id: str) -> None:
    """Remove the mirror of a deleted gateway user and the user content memory holds for them."""
    await _erase_user_content(session, user_id)
    await session.execute(
        delete(MemoryPrincipalProject).where(MemoryPrincipalProject.userId == user_id)
    )
    await session.execute(delete(MemoryPrincipal).where(MemoryPrincipal.userId == user_id))


async def upsert_org(session: AsyncSession, snapshot: OrgSnapshot) -> bool:
    values = {name: getattr(snapshot, name) for name in _ORG_FIELDS if name != "orgId"} | {
        "memoryDefaults": dict(snapshot.memoryDefaults)
    }
    row = (
        await session.scalars(
            select(MemoryPrincipalOrg)
            .where(MemoryPrincipalOrg.orgId == snapshot.orgId)
            .execution_options(**_FRESH)
        )
    ).first()
    if row is None:
        session.add(
            MemoryPrincipalOrg(orgId=snapshot.orgId, **values, version=1, syncedAt=now_iso())
        )
    elif _differs(row, values):
        for name, value in values.items():
            setattr(row, name, value)
        row.version += 1
        row.syncedAt = now_iso()
    else:
        return False
    await session.flush()
    return True


async def delete_org(session: AsyncSession, org_id: str) -> None:
    await session.execute(delete(MemoryPrincipalOrg).where(MemoryPrincipalOrg.orgId == org_id))


async def prune_orphans(
    session: AsyncSession,
    *,
    user_ids: Collection[str],
    org_ids: Collection[str],
    removed_users: set[str] | None = None,
) -> int:
    """Delete every mirror row whose gateway entity is not in *user_ids* / *org_ids*; returns
    how many principals and orgs were removed. A resync's sweep: a mirror row has no live
    gateway row to be re-derived from, so only a full inventory can say it is orphaned. Also
    erases the recall-query text and the provider-owned rows of every such user, mirrored or not.
    Adds each such user to *removed_users*."""
    live_users, live_orgs = set(user_ids), set(org_ids)
    stored_users = set(await session.scalars(select(MemoryPrincipal.userId)))
    stale_projects = set(await session.scalars(select(MemoryPrincipalProject.userId).distinct()))
    # A user may own only provider-erased rows and have no mirror row: the sweep must still find them.
    content_owners = {
        owner
        for column in (UsefulnessToolExcerpt.userId, MemoryInjectionQuery.userId)
        for owner in await session.scalars(select(column).distinct())
    }
    stale_users = (stored_users | stale_projects | content_owners) - live_users
    stale_orgs = set(await session.scalars(select(MemoryPrincipalOrg.orgId))) - live_orgs
    if removed_users is not None:
        removed_users.update(stale_users)
    doomed_users, doomed_orgs = sorted(stale_users), sorted(stale_orgs)
    for start in range(0, len(doomed_users), _CHUNK):
        chunk = doomed_users[start : start + _CHUNK]
        for user_id in chunk:
            await _erase_user_content(session, user_id)
        await session.execute(
            delete(MemoryPrincipalProject).where(MemoryPrincipalProject.userId.in_(chunk))
        )
        await session.execute(delete(MemoryPrincipal).where(MemoryPrincipal.userId.in_(chunk)))
    for start in range(0, len(doomed_orgs), _CHUNK):
        chunk = doomed_orgs[start : start + _CHUNK]
        await session.execute(delete(MemoryPrincipalOrg).where(MemoryPrincipalOrg.orgId.in_(chunk)))
    return len(stale_users & stored_users) + len(stale_orgs)


async def get_principal(session: AsyncSession, user_id: str) -> MemoryPrincipal | None:
    return (
        await session.scalars(
            select(MemoryPrincipal)
            .where(MemoryPrincipal.userId == user_id)
            .execution_options(**_FRESH)
        )
    ).first()


async def get_principal_dict(session: AsyncSession, user_id: str) -> dict[str, Any] | None:
    """The mirrored user's consent columns as a plain dict keyed by column name, or None when
    unknown. The owner-gate callers read a few flags each and treat None as deny."""
    if (row := await get_principal(session, user_id)) is None:
        return None
    return {name: getattr(row, name) for name in _USER_FIELDS}


async def get_principals_by_ids(
    session: AsyncSession, user_ids: Iterable[str]
) -> dict[str, MemoryPrincipal]:
    if not (ids := list(user_ids)):
        return {}
    rows = await session.scalars(
        select(MemoryPrincipal).where(MemoryPrincipal.userId.in_(ids)).execution_options(**_FRESH)
    )
    return {row.userId: row for row in rows}


async def get_org_gate(
    session: AsyncSession, org_id: str | None
) -> tuple[bool | None, dict[str, Any]]:
    """The mirrored org's ``memoryEnabled`` and its raw ``memoryDefaults``: ``(None, {})`` when
    *org_id* is None or has no mirror row, which the consent gates read as unknown."""
    if org_id is None:
        return None, {}
    row = (
        await session.execute(
            select(MemoryPrincipalOrg.memoryEnabled, MemoryPrincipalOrg.memoryDefaults).where(
                MemoryPrincipalOrg.orgId == org_id
            )
        )
    ).first()
    return (None, {}) if row is None else (row[0], row[1] or {})


def _gate_user(row: Any) -> dict[str, Any]:
    """A mirrored principal as the mapping the layered evaluators read (the gateway's key names)."""
    return {
        "enabled": row.enabled,
        "memoryEnabled": row.memoryEnabled,
        "memorySelfEnabled": row.memorySelfEnabled,
        "memoryAdminEnabled": row.memoryAdminEnabled,
        "memoryGrants": row.memoryGrants,
        "memorySelf": row.memorySelf,
        "agentMemoryOptInAt": row.agentMemoryOptInAt,
    }


async def get_gate_inputs(
    session: AsyncSession, user_ids: Collection[str]
) -> dict[str, dict[str, Any]]:
    """Each mirrored user's gate inputs, in the shape ``memory_state.deep_state`` reads: the user
    mapping, ``org_memory_ok`` / ``org_active`` and the org's raw defaults. ``links`` is the path
    key to git key map of the user, so a caller does not read the row again for it.

    A user with no mirror row is ABSENT, never defaulted. A member of an org with no mirror row is
    CLOSED on both org terms (a consent gate must not widen on a row it cannot see)."""
    if not user_ids:
        return {}
    rows = await session.execute(
        select(MemoryPrincipal, MemoryPrincipalOrg)
        .outerjoin(MemoryPrincipalOrg, MemoryPrincipalOrg.orgId == MemoryPrincipal.orgId)
        .where(MemoryPrincipal.userId.in_(user_ids))
        .execution_options(**_FRESH)
    )
    return {
        principal.userId: {
            "user": _gate_user(principal),
            "org_memory_ok": principal.orgId is None or (org is not None and org.memoryEnabled),
            "org_active": principal.orgId is None or (org is not None and org.active),
            "org_defaults": (org.memoryDefaults or {}) if org is not None else {},
            "links": principal.links or {},
        }
        for principal, org in rows.all()
    }


async def hard_off_user_ids(session: AsyncSession, user_ids: Collection[str]) -> set[str]:
    """Which of *user_ids* have memory hard OFF, in one query (``memory_hard_off`` over the mirror).

    A user with no mirror row is ABSENT from the answer, never hard off: an offline harness
    can mint ids with no gateway user, and the worker must keep running for them. The consent gates
    above treat that same absence as deny; this verdict is the one deliberate exception, and it
    only ever decides whether to STOP spending. A member of an org with no mirror row IS hard off.
    An admin FORBID of Deep memory is hard off too (``blocks_consolidation``); it has no SQL twin
    in ``hard_off_exists``, because it overrides even a project the user turned ON.
    """
    if not user_ids:
        return set()
    rows = await session.execute(
        select(MemoryPrincipal, MemoryPrincipalOrg)
        .outerjoin(MemoryPrincipalOrg, MemoryPrincipalOrg.orgId == MemoryPrincipal.orgId)
        .where(MemoryPrincipal.userId.in_(user_ids))
        .execution_options(**_FRESH)
    )
    return {
        principal.userId
        for principal, org in rows.all()
        if memory_hard_off(
            enabled=principal.enabled,
            memory_enabled=principal.memoryEnabled,
            memory_self_enabled=principal.memorySelfEnabled,
            memory_admin_enabled=principal.memoryAdminEnabled,
            org_id=principal.orgId,
            org_memory_enabled=org.memoryEnabled if org is not None else None,
            org_active=org.active if org is not None else None,
            memory_grants=principal.memoryGrants,
            memory_self=principal.memorySelf,
            org_defaults=org.memoryDefaults if org is not None else None,
        )
    }


async def lock_gate_rows(session: AsyncSession, user_id: str) -> None:
    """Lock the mirror rows that decide the consent of *user_id* until the transaction ends.

    The lock is shared, so two writers of one user or one org do not wait for each other. A mirror
    write waits for them. The order is the principal and then its org, as for the agent reports.
    """
    org_id = await session.scalar(
        select(MemoryPrincipal.orgId)
        .where(MemoryPrincipal.userId == user_id)
        .with_for_update(read=True)
    )
    if org_id is not None:
        await session.execute(
            select(MemoryPrincipalOrg.orgId)
            .where(MemoryPrincipalOrg.orgId == org_id)
            .with_for_update(read=True)
        )


def _judge_layer_states(
    project: type[MemoryPrincipalProject] | None,
) -> list[SQLColumnExpression[str | None]]:
    """The raw state of each admin layer the judge reads: the project's ``judgeAdminValue`` (only
    with a *project*), the user grant and the org default, each NULL unless it is a string. The org
    default is a correlated scalar subquery, so the org needs no join: a member with no org row
    reads NULL."""
    org_state = (
        select(MemoryPrincipalOrg.memoryDefaults[("judge", "state")].as_string())
        .where(MemoryPrincipalOrg.orgId == MemoryPrincipal.orgId)
        .scalar_subquery()
    )
    layers = [MemoryPrincipal.memoryGrants[("judge", "state")].as_string(), org_state]
    return [project.judgeAdminValue, *layers] if project is not None else layers


def _any_judge_layer(
    project: type[MemoryPrincipalProject] | None, state: str
) -> ColumnElement[bool]:
    return or_(*(func.coalesce(layer == state, false()) for layer in _judge_layer_states(project)))


def judge_forbidden(project: type[MemoryPrincipalProject] | None = None) -> ColumnElement[bool]:
    """Correlated predicate on ``MemoryPrincipal``: an admin layer FORBIDS the usefulness judge.

    SQL twin of the gateway's ``memory_gate.judge_admin_value(...).state == "off"``: an admin ``off``
    is a hard forbid at every scope, so this is the OR of the user grant, the org default and, with a
    *project*, that project's ``judgeAdminValue``, whatever a more specific ``on`` says. ``coalesce``
    keeps the predicate two-valued across a missing key or a LEFT-JOIN miss, so ``NOT`` of it is well
    defined. Anything but the exact string ``off`` (another case, a non-object entry) is False,
    exactly as the tolerant parser reads it. With a *project* the caller must LEFT-JOIN
    ``MemoryPrincipalProject`` on (userId, project).
    """
    return _any_judge_layer(project, "off")


def judge_consent_clause(
    include_admin_default: bool = True, *, project: type[MemoryPrincipalProject] | None = None
) -> ColumnElement[bool]:
    """SQL twin of ``memory_state.judge_state(...).effective`` (the same ladder in the same order),
    so a ``LIMIT`` counts only users who really consent: the user is enabled, no admin forbid
    (:func:`judge_forbidden`), the own per-project choice (``judgeDisabled`` stops, ``judgeEnabled``
    consents; only with a *project*), then the own global choice (``memorySelf.judge`` ``off`` stops,
    ``usefulnessJudgeEnabledAt`` set consents) and, unless *include_admin_default* is False, an admin
    ``on``. With it False this is ``memory_state.judge_self_consented``: the user's own consent alone,
    which is what tool-result excerpts require. Requires the same LEFT-JOIN as :func:`judge_forbidden`
    with a *project*. The cutoff of an admin ``on`` has no SQL form (``memory_state.judge_gate``).
    """
    self_off = func.coalesce(
        MemoryPrincipal.memorySelf[("judge", "state")].as_string() == "off", false()
    )
    consent: ColumnElement[bool] = MemoryPrincipal.usefulnessJudgeEnabledAt.is_not(None)
    if include_admin_default:
        consent = or_(consent, _any_judge_layer(project, "on"))
    consent = and_(not_(self_off), consent)
    terms = [MemoryPrincipal.enabled.is_(True), not_(judge_forbidden(project))]
    if project is not None:
        terms.append(not_(project.judgeDisabled.is_(True)))
        consent = or_(project.judgeEnabled.is_(True), consent)
    return and_(*terms, consent)


def hard_off_exists(user_id: SQLColumnExpression[str]) -> ColumnElement[bool]:
    """Correlated EXISTS: the user *user_id* names has a mirror row AND is hard off.

    SQL twin of ``memory_hard_off`` for the set-shaped readers (the decay scan). A column naming a
    user with no row never matches, so ``~hard_off_exists(...)`` is the fail-open filter for ids
    an offline harness mints. Local mode has no SQL form; callers skip the filter there. An
    org with no mirror row fails both org terms, as in ``memory_hard_off``.
    """
    no_org = MemoryPrincipal.orgId.is_(None)
    return (
        select(MemoryPrincipal.userId)
        .outerjoin(MemoryPrincipalOrg, MemoryPrincipalOrg.orgId == MemoryPrincipal.orgId)
        .where(
            MemoryPrincipal.userId == user_id,
            not_(
                and_(
                    MemoryPrincipal.enabled.is_(True),
                    or_(no_org, MemoryPrincipalOrg.active.is_(True)),
                    or_(no_org, MemoryPrincipalOrg.memoryEnabled.is_(True)),
                    MemoryPrincipal.memoryAdminEnabled.is_(True),
                    MemoryPrincipal.memorySelfEnabled.is_(True),
                )
            ),
        )
        .exists()
    )


async def get_enabled_projects(session: AsyncSession, user_id: str) -> set[str]:
    """Projects the user has explicitly turned memory INJECT on for, from the mirror."""
    return set(
        await session.scalars(
            select(MemoryPrincipalProject.project).where(
                MemoryPrincipalProject.userId == user_id, MemoryPrincipalProject.enabled.is_(True)
            )
        )
    )


async def get_disabled_projects(session: AsyncSession, user_id: str) -> set[str]:
    """Projects the user has explicitly turned memory INJECT off for, from the mirror."""
    return set(
        await session.scalars(
            select(MemoryPrincipalProject.project).where(
                MemoryPrincipalProject.userId == user_id,
                MemoryPrincipalProject.injectDisabled.is_(True),
            )
        )
    )


async def get_capture_disabled_projects(session: AsyncSession, user_id: str) -> set[str]:
    """Projects with memory CAPTURE explicitly disabled by the user, from the mirror."""
    return set(
        await session.scalars(
            select(MemoryPrincipalProject.project).where(
                MemoryPrincipalProject.userId == user_id,
                MemoryPrincipalProject.captureEnabled.is_(False),
            )
        )
    )


async def get_links(session: AsyncSession, user_id: str) -> dict[str, str]:
    """The path key to git key map of *user_id*, empty with no mirror row. It always reads the
    row, also when the session holds an older copy."""
    stmt = select(MemoryPrincipal.links).where(MemoryPrincipal.userId == user_id)
    return await session.scalar(stmt) or {}


async def get_deep_memory_enabled_projects(session: AsyncSession, user_id: str) -> set[str]:
    return set(
        await session.scalars(
            select(MemoryPrincipalProject.project).where(
                MemoryPrincipalProject.userId == user_id,
                MemoryPrincipalProject.deepMemoryEnabled.is_(True),
            )
        )
    )


async def get_deep_memory_disabled_projects(session: AsyncSession, user_id: str) -> set[str]:
    return set(
        await session.scalars(
            select(MemoryPrincipalProject.project).where(
                MemoryPrincipalProject.userId == user_id,
                MemoryPrincipalProject.deepMemoryDisabled.is_(True),
            )
        )
    )


async def get_deep_memory_switches(
    session: AsyncSession, user_id: str
) -> tuple[set[str], set[str]]:
    """The projects that the user set Deep memory on for, and those set off, in one statement."""
    rows = await session.execute(
        select(
            MemoryPrincipalProject.project,
            MemoryPrincipalProject.deepMemoryEnabled,
            MemoryPrincipalProject.deepMemoryDisabled,
        ).where(
            MemoryPrincipalProject.userId == user_id,
            or_(
                MemoryPrincipalProject.deepMemoryEnabled.is_(True),
                MemoryPrincipalProject.deepMemoryDisabled.is_(True),
            ),
        )
    )
    enabled: set[str] = set()
    disabled: set[str] = set()
    for project, on, off in rows:
        if on:
            enabled.add(project)
        if off:
            disabled.add(project)
    return enabled, disabled


def _fold_scopes(
    rows: Iterable[tuple[str, str, bool, bool]],
) -> dict[str, tuple[set[str], set[str]]]:
    scopes: dict[str, tuple[set[str], set[str]]] = {}
    for owner, project, enabled, inject_disabled in rows:
        on, off = scopes.setdefault(owner, (set(), set()))
        if enabled:
            on.add(project)
        if inject_disabled:
            off.add(project)
    return scopes


# Each project row of a user that holds an explicit recall switch.
_SWITCHED = select(
    MemoryPrincipalProject.userId,
    MemoryPrincipalProject.project,
    MemoryPrincipalProject.enabled,
    MemoryPrincipalProject.injectDisabled,
).where(
    or_(
        MemoryPrincipalProject.enabled.is_(True),
        MemoryPrincipalProject.injectDisabled.is_(True),
    )
)


async def get_inject_scopes_by_user(session: AsyncSession) -> dict[str, tuple[set[str], set[str]]]:
    """Every user's explicit-ON / explicit-OFF inject key sets, in ONE query, for a worker that
    processes every user's rows in a batch. Users absent from the result have no
    explicit inject state, so every project of theirs resolves to the root default (ON)."""
    rows = await session.execute(_SWITCHED)
    return _fold_scopes(tuple(row) for row in rows.all())


async def load_inject_scopes(
    session: AsyncSession, links_by_user: Mapping[str, Mapping[str, str]]
) -> dict[str, ProjectInjectScope]:
    """The recall switches of each user of *links_by_user*, with the linked keys resolved."""
    if not links_by_user:
        return {}
    rows = await session.execute(_SWITCHED.where(MemoryPrincipalProject.userId.in_(links_by_user)))
    stored = _fold_scopes(tuple(row) for row in rows.all())
    scopes = {}
    for user_id, links in links_by_user.items():
        on, off = stored.get(user_id, (set(), set()))
        on, off = resolve_linked_sets(links, on, off, root_default=True)
        scopes[user_id] = ProjectInjectScope(frozenset(on), frozenset(off))
    return scopes


def _view_agent_window(principal: MemoryPrincipal, org_defaults: object) -> AgentReportWindow:
    """The agent-report consent for a recall. An error here closes agent reports only, and the
    rest of the user's memory stays as it is."""
    try:
        return agent_report_window(
            {
                "agentMemoryOptInAt": principal.agentMemoryOptInAt,
                "memoryGrants": principal.memoryGrants,
                "memorySelf": principal.memorySelf,
            },
            org_defaults,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[memory] agent consent read failed: {type(exc).__name__}")
        return AgentReportWindow(False)


async def load_view(session: AsyncSession, user_id: str) -> PrincipalView | None:
    """The user's principal as one recall request needs it, or None when there is no mirror row.

    None means UNKNOWN, which every consent caller must treat as deny. The org gate reads the
    org's own mirror row, so a missing org row closes a member that names one (memory_open).
    """
    if (principal := await get_principal(session, user_id)) is None:
        return None
    scope = (await load_inject_scopes(session, {user_id: principal.links}))[user_id]
    org_memory_enabled, org_defaults = await get_org_gate(session, principal.orgId)
    agent = _view_agent_window(principal, org_defaults)
    return PrincipalView(
        user_id=user_id,
        org_id=principal.orgId,
        open=memory_open(
            enabled=principal.enabled,
            memory_enabled=principal.memoryEnabled,
            memory_self_enabled=principal.memorySelfEnabled,
            memory_admin_enabled=principal.memoryAdminEnabled,
            org_id=principal.orgId,
            org_memory_enabled=org_memory_enabled,
            org_defaults=org_defaults,
        ),
        links=dict(principal.links),
        scope=scope,
        agent_allowed=agent.active,
        agent_since=agent.enabled_at,
    )
