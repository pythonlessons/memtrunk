"""Repository for MemoryProjectShare rows (cross-user memory-sharing pool membership).

A "share pool" is every user with an active row for the same project key; membership
is symmetric (one row means both give AND receive — there are no separate
give/receive flags).

A row is a request to share and no authorization. Recall pools only people of one organization, so
the members of one project key can belong to several organizations, each a group of its own. The
row of a person without an organization has no effect.

A leave also stores a mark, so that the automatic join does not undo it. The mark is a row of the
same user whose project key has a reserved prefix and the user id. It is a row of its own because a
version that does not know the mark then reads it as the pool of a project that does not exist, with
one member. A flag on the membership row would turn a leave into a membership there.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection

from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.platform import clock
from ..shared.models import MemoryPrincipal, MemoryProjectShare
from ..shared.principal import same_organization
from ..shared.project_scope import expand_project_scope
from . import principals
from .erase_guard import begin_write

_LEFT_PREFIX = "\x1fleft:"
_IS_MEMBERSHIP = ~MemoryProjectShare.project.startswith(_LEFT_PREFIX, autoescape=True)


def _left_key(project: str, user_id: str) -> str:
    return f"{_LEFT_PREFIX}{user_id}:{project}"


async def lock_membership(session: AsyncSession, user_id: str) -> None:
    """Make the membership writes of *user_id* take turns until the transaction ends. Take it
    before the first read, so that a leave and an automatic join each see the other's result."""
    if session.get_bind().dialect.name != "postgresql":
        await begin_write(session)
        return
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
        {"key": f"memory-project-share:{user_id}"},
    )


async def list_members(session: AsyncSession, project: str) -> list[str]:
    """Every userId with an active share row for *project*."""
    rows = await session.scalars(
        select(MemoryProjectShare.userId).where(
            MemoryProjectShare.project == project, _IS_MEMBERSHIP
        )
    )
    return list(rows.all())


async def org_members(session: AsyncSession, project: str, user_id: str) -> list[MemoryPrincipal]:
    """The mirrored principals of the pool members of *project* who are in the organization of
    *user_id*, *user_id* included. It is empty of *user_id* when *user_id* is no member or has no
    organization. One statement, so that the members of other organizations are not read."""
    own_org = (
        select(MemoryPrincipal.orgId).where(MemoryPrincipal.userId == user_id).scalar_subquery()
    )
    rows = await session.scalars(
        select(MemoryPrincipal)
        .join(MemoryProjectShare, MemoryProjectShare.userId == MemoryPrincipal.userId)
        .where(
            MemoryProjectShare.project == project,
            MemoryPrincipal.orgId == own_org,
            _IS_MEMBERSHIP,
        )
        .execution_options(populate_existing=True)
    )
    return list(rows.all())


async def is_member(session: AsyncSession, project: str, user_id: str) -> bool:
    """Whether *user_id* has an active share row for *project*."""
    return user_id in await list_members(session, project)


async def has_left(session: AsyncSession, project: str, user_id: str) -> bool:
    """Whether *user_id* left *project*'s share pool by hand and did not join it again."""
    row = await session.scalar(
        select(MemoryProjectShare.id).where(
            MemoryProjectShare.project == _left_key(project, user_id),
            MemoryProjectShare.userId == user_id,
        )
    )
    return row is not None


async def join(session: AsyncSession, project: str, user_id: str) -> None:
    """Add *user_id* to *project*'s share pool, keyed on (project, userId), and remove the mark
    of an earlier leave.

    Idempotent: a second join for the same pair is a no-op, not an error — route
    handlers call this on every "turn sharing on" click, and a double-click or
    retry must not fail.
    """
    await lock_membership(session, user_id)
    await remove(session, _left_key(project, user_id), user_id)
    await _add_row(session, project, user_id)


async def _add_row(session: AsyncSession, project: str, user_id: str) -> None:
    row = (
        await session.scalars(
            select(MemoryProjectShare).where(
                MemoryProjectShare.project == project, MemoryProjectShare.userId == user_id
            )
        )
    ).first()
    if row is not None:
        return
    session.add(
        MemoryProjectShare(
            id=str(uuid.uuid4()),
            project=project,
            userId=user_id,
            joinedAt=clock.now_iso(),
            extra={},
        )
    )
    await session.flush()


async def leave(session: AsyncSession, project: str, user_id: str) -> list[str]:
    """Remove *user_id* from the share pool of *project* by their own choice, and store the mark
    that keeps the automatic join from adding them again. Both happen for each key that the link
    map of *user_id* joins to *project*, or for *project* alone without a mirrored principal.
    Returns these keys in order. Idempotent."""
    await lock_membership(session, user_id)
    principal = await principals.get_principal(session, user_id)
    keys = expand_project_scope(principal.links, project) if principal else project
    left = [keys] if isinstance(keys, str) else sorted(keys)
    for key in left:
        await remove(session, key, user_id)
        await _add_row(session, _left_key(key, user_id), user_id)
    return left


async def remove(session: AsyncSession, project: str, user_id: str) -> None:
    """Remove the membership row of *user_id* for *project* and keep the mark of a leave."""
    await session.execute(
        delete(MemoryProjectShare).where(
            MemoryProjectShare.project == project, MemoryProjectShare.userId == user_id
        )
    )


async def list_shared_projects_for_user(session: AsyncSession, user_id: str) -> list[str]:
    """Every project *user_id* currently has an active share row for."""
    rows = await session.scalars(
        select(MemoryProjectShare.project).where(
            MemoryProjectShare.userId == user_id, _IS_MEMBERSHIP
        )
    )
    return list(rows.all())


async def other_members(
    session: AsyncSession, user_id: str, projects: Collection[str], *, same_org_only: bool
) -> dict[str, list[str]]:
    """The pool members of each of *projects* besides *user_id*. With *same_org_only*, only those
    in the organization of *user_id*, the people whom recall can pool."""
    members = {
        project: [m for m in await list_members(session, project) if m != user_id]
        for project in sorted(projects)
    }
    if not same_org_only:
        return members
    mirrored = await principals.get_principals_by_ids(session, {user_id}.union(*members.values()))
    orgs = {member_id: row.orgId for member_id, row in mirrored.items()}
    return {
        project: [m for m in ids if same_organization(orgs.get(m), orgs.get(user_id))]
        for project, ids in members.items()
    }
