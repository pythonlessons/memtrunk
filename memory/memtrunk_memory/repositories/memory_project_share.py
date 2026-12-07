"""Repository for MemoryProjectShare rows (cross-user memory-sharing pool membership).

A "share pool" is every user with an active row for the same project key; membership
is symmetric (one row means both give AND receive — there are no separate
give/receive flags).
"""

from __future__ import annotations

import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.platform import clock
from ..shared.models import MemoryProjectShare
from . import principals


async def list_members(session: AsyncSession, project: str) -> list[str]:
    """Every userId with an active share row for *project*."""
    rows = await session.scalars(
        select(MemoryProjectShare.userId).where(MemoryProjectShare.project == project)
    )
    return list(rows.all())


async def is_member(session: AsyncSession, project: str, user_id: str) -> bool:
    """Whether *user_id* has an active share row for *project*."""
    row = (
        await session.scalars(
            select(MemoryProjectShare).where(
                MemoryProjectShare.project == project, MemoryProjectShare.userId == user_id
            )
        )
    ).first()
    return row is not None


async def join(session: AsyncSession, project: str, user_id: str) -> None:
    """Add *user_id* to *project*'s share pool, keyed on (project, userId).

    Idempotent: a second join for the same pair is a no-op, not an error — route
    handlers call this on every "turn sharing on" click, and a double-click or
    retry must not fail.
    """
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


async def leave(session: AsyncSession, project: str, user_id: str) -> None:
    """Remove *user_id* from *project*'s share pool. Idempotent: a no-op when not a member."""
    await session.execute(
        delete(MemoryProjectShare).where(
            MemoryProjectShare.project == project, MemoryProjectShare.userId == user_id
        )
    )


async def list_shared_projects_for_user(session: AsyncSession, user_id: str) -> list[str]:
    """Every project *user_id* currently has an active share row for."""
    rows = await session.scalars(
        select(MemoryProjectShare.project).where(MemoryProjectShare.userId == user_id)
    )
    return list(rows.all())


async def is_org_compatible(
    session: AsyncSession, project: str, candidate_user_id: str, candidate_org_id: str | None
) -> bool:
    """Whether *candidate_user_id* may join *project*'s share pool without crossing the
    same-org boundary: True when the pool has no existing members, the candidate
    is already one, or every existing member's mirrored orgId strictly equals
    *candidate_org_id* (including None, so two org-less personal users may still pool
    together). An existing member with NO mirrored principal is unknown, and unknown denies:
    the join is refused rather than assumed same-org.

    Shared by the manual join (``memory.admin.projects.share``) and the automatic
    identity-reconciliation fan-out join (``memory.admin.projects.share_fan_out``), so
    the two call sites can never diverge on this check.
    """
    existing_members = await list_members(session, project)
    if not existing_members or candidate_user_id in existing_members:
        return True
    mirrored = await principals.get_principals_by_ids(session, existing_members)
    return all(
        (member := mirrored.get(member_id)) is not None and member.orgId == candidate_org_id
        for member_id in existing_members
    )
