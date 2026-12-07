"""Repository for ProjectMemorySource rows (per-user project-to-project memory-source
relationships).

Two creation paths feed the same table, gated by one shared recall-widening toggle:

- ``kind="submodule-auto"`` rows (the git-submodule identity-poisoning fix) are written
  by the host application's project resolver from a ``.gitmodules`` declaration
  detected in a proxied request body (extracted by the host's repo-identity helper)
  and read back by that same resolver, via ``known_source_keys_by_project(kind=
  "submodule-auto")``, to EXCLUDE a known submodule's own remote from ever winning the
  declaring project's own git-identity resolution.
- ``kind="manual"`` rows are written only by an explicit user action
  (the host application's add-project-memory-source route) — a one-directional
  relationship between any two of the caller's own project keys, requiring no git evidence
  at all.

The creation default is kind-dependent. A ``kind="submodule-auto"`` row is CREATED
``recallEnabled=True``: a superproject reading its submodule's memory is what makes submodule
isolation usable rather than merely correct, and the alternative is duplicating shared
submodule knowledge into every parent. A ``kind="manual"`` row still starts ``False`` —
declaring an arbitrary cross-project relationship and opting the caller's OWN recall into it
remain two distinct acts. Only the CREATE branch differs; the shared
column default stays ``False`` and no re-detection ever rewrites an existing row's
``recallEnabled``. ``source_recall_state_by_project`` is the recall-side state
reader, keeping explicit OFF distinct from no opinion and deliberately kind-agnostic (unlike ``known_source_keys_by_project``'s ``kind``
filter, which exists precisely because the git-identity mechanics must never see a
``kind="manual"`` row) — consulted by
``memory.injection.recall_injection._expand_linked_source_scope``, and keyed by the
DECLARING project alone, which is what makes the widening provably one-directional: there
is no reverse (by-sourceProject) lookup anywhere in this module. Self-scoped only — every
function takes user_id and never reads/writes another user's rows.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.platform import clock
from ..shared.models import ProjectMemorySource


def _as_dict(row: ProjectMemorySource) -> dict[str, Any]:
    return {
        "id": row.id,
        "userId": row.userId,
        "project": row.project,
        "sourceProject": row.sourceProject,
        "kind": row.kind,
        "submodulePath": row.submodulePath,
        "branch": row.branch,
        "recallEnabled": row.recallEnabled,
        "createdAt": row.createdAt,
        "updatedAt": row.updatedAt,
    }


async def upsert_declaration(
    session: AsyncSession,
    user_id: str,
    project: str,
    source_project: str,
    *,
    submodule_path: str | None = None,
    branch: str | None = None,
) -> dict[str, Any]:
    """Upsert this user's ``kind="submodule-auto"`` declaration for (project, sourceProject).

    Keyed on (userId, project, sourceProject) — re-observing the same declaration on a
    later request refreshes submodulePath/branch/updatedAt in place rather than inserting
    a duplicate. A ``kind="manual"`` row already at this key (written by the user) is
    NEVER touched beyond backfilling a currently-null submodulePath/branch when the caller
    supplies one — its kind and recallEnabled stay exactly as a user set them, mirroring
    project_link's manual-never-clobbered-by-auto precedent and the "auto-link, but
    never over an existing link" rule.

    A row CREATED here starts ``recallEnabled=True``. That is a property of the
    creation branch alone — never the shared column default (a ``kind="manual"`` row must
    still start False) and never an update, so a later re-detection can no longer resurrect
    a recall the user has since turned off.
    """
    row = (
        await session.scalars(
            select(ProjectMemorySource).where(
                ProjectMemorySource.userId == user_id,
                ProjectMemorySource.project == project,
                ProjectMemorySource.sourceProject == source_project,
            )
        )
    ).first()
    now = clock.now_iso()
    if row is None:
        row = ProjectMemorySource(
            id=str(uuid.uuid4()),
            userId=user_id,
            project=project,
            sourceProject=source_project,
            kind="submodule-auto",
            submodulePath=submodule_path,
            branch=branch,
            recallEnabled=True,
            createdAt=now,
            updatedAt=now,
        )
        session.add(row)
    elif row.kind == "manual":
        backfilled = False
        if row.submodulePath is None and submodule_path is not None:
            row.submodulePath = submodule_path
            backfilled = True
        if row.branch is None and branch is not None:
            row.branch = branch
            backfilled = True
        if backfilled:
            row.updatedAt = now
    else:
        row.submodulePath = submodule_path
        row.branch = branch
        row.updatedAt = now
    await session.flush()
    return _as_dict(row)


async def known_source_keys_by_project(
    session: AsyncSession, user_id: str, *, kind: str | None = None
) -> dict[str, set[str]]:
    """This user's project -> {sourceProject, ...} map, optionally filtered to one kind."""
    stmt = select(ProjectMemorySource.project, ProjectMemorySource.sourceProject).where(
        ProjectMemorySource.userId == user_id
    )
    if kind is not None:
        stmt = stmt.where(ProjectMemorySource.kind == kind)
    rows = await session.execute(stmt)
    grouped: dict[str, set[str]] = defaultdict(set)
    for project, source_project in rows.all():
        grouped[project].add(source_project)
    return dict(grouped)


async def list_for_user(session: AsyncSession, user_id: str) -> list[dict[str, Any]]:
    """Every project-memory-source row for this user, both kinds."""
    rows = (
        await session.scalars(
            select(ProjectMemorySource).where(ProjectMemorySource.userId == user_id)
        )
    ).all()
    return [_as_dict(row) for row in rows]


# ── Manual linking + one-directional recall widening + toggle ─────────────────


async def _get_row(
    session: AsyncSession, user_id: str, project: str, source_project: str
) -> ProjectMemorySource | None:
    """This user's row at (project, sourceProject), any kind, or None. Private — shared by
    every accessor below rather than each repeating the same WHERE clause."""
    return (
        await session.scalars(
            select(ProjectMemorySource).where(
                ProjectMemorySource.userId == user_id,
                ProjectMemorySource.project == project,
                ProjectMemorySource.sourceProject == source_project,
            )
        )
    ).first()


async def add_manual_source(
    session: AsyncSession, user_id: str, project: str, source_project: str
) -> dict[str, Any]:
    """Create this user's ``kind="manual"`` declaration for (project, sourceProject), or
    return an EXISTING row of EITHER kind at that key completely UNCHANGED.

    Idempotent on a duplicate: forgiving of a double-click, and of manually "adding" a pair
    ``upsert_declaration`` already auto-detected — never flips an existing row's kind, never
    resets its recallEnabled, never bumps updatedAt. A freshly-created row is always
    kind="manual" with recallEnabled at its column default (False) — declaring an arbitrary
    cross-project relationship and opting recall in on it are two distinct acts.
    ``upsert_declaration``'s creation branch is the one exception: a
    detected submodule is opted in outright, evidence a manual link by definition lacks.
    """
    if (row := await _get_row(session, user_id, project, source_project)) is not None:
        return _as_dict(row)
    now = clock.now_iso()
    row = ProjectMemorySource(
        id=str(uuid.uuid4()),
        userId=user_id,
        project=project,
        sourceProject=source_project,
        kind="manual",
        createdAt=now,
        updatedAt=now,
    )
    session.add(row)
    await session.flush()
    return _as_dict(row)


async def source_recall_state_by_project(
    session: AsyncSession, user_id: str
) -> dict[str, dict[str, bool]]:
    """Return this owner's source states, keeping explicit OFF distinct from no opinion."""
    rows = await session.execute(
        select(
            ProjectMemorySource.project,
            ProjectMemorySource.sourceProject,
            ProjectMemorySource.recallEnabled,
        ).where(ProjectMemorySource.userId == user_id)
    )
    grouped: dict[str, dict[str, bool]] = defaultdict(dict)
    for project, source, enabled in rows.all():
        grouped[project][source] = enabled
    return dict(grouped)


async def get_for_pair(
    session: AsyncSession, user_id: str, project: str, source_project: str
) -> dict[str, Any] | None:
    """This user's existing row at (project, sourceProject), any kind, or None — the public
    read the source-recall route uses to look up the PRIOR state for its audit entry before
    toggling, and to decide the 404-on-absent case."""
    row = await _get_row(session, user_id, project, source_project)
    return _as_dict(row) if row is not None else None


async def set_recall_enabled(
    session: AsyncSession, user_id: str, project: str, source_project: str, *, enabled: bool
) -> dict[str, Any] | None:
    """Toggle recallEnabled on this user's existing row at (project, sourceProject), for
    either kind. None when no row exists at that key — the caller 404s rather than silently
    creating one; a relationship must be declared (upsert_declaration or add_manual_source)
    before recall can be opted in on it. Idempotent: re-applying the state a row already has
    still succeeds (and still bumps updatedAt).
    """
    row = await _get_row(session, user_id, project, source_project)
    if row is None:
        return None
    row.recallEnabled = enabled
    row.updatedAt = clock.now_iso()
    await session.flush()
    return _as_dict(row)
