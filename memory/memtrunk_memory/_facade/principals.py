"""The gateway's write surface for memory's identity mirror.

The gateway pushes raw consent and scope inputs; memory derives its own verdicts from them.
Every writer takes the CALLER's session, so a push commits or rolls back with the gateway
write it mirrors. Memory reads the mirror itself and exports no read here.

A principal delete or prune also clears the saved recall blocks of this process that hold rows
of a removed user, after the caller's outer commit. So does a push that takes a user out of their
organization, because such a block can hold rows that the two sides no longer share.
"""

from __future__ import annotations

from collections.abc import Collection

from sqlalchemy.ext.asyncio import AsyncSession

from ..injection.ledger_erase import clear_on_commit
from ..repositories import principals
from ..repositories.principals import (
    delete_org as delete_principal_org,
    upsert_org as upsert_principal_org,
)
from ..shared.principal import OrgSnapshot, PrincipalSnapshot, ProjectStateSnapshot


async def upsert_principal(session: AsyncSession, snapshot: PrincipalSnapshot) -> bool:
    """``repositories.principals.upsert_principal``. The caller commits."""
    held = await principals.get_principal(session, snapshot.userId)
    if held is not None and held.orgId and held.orgId != snapshot.orgId:
        clear_on_commit(session).add(snapshot.userId)
    return await principals.upsert_principal(session, snapshot)


async def delete_principal(session: AsyncSession, user_id: str) -> None:
    """``repositories.principals.delete_principal``. The caller commits."""
    clear_on_commit(session).add(user_id)
    await principals.delete_principal(session, user_id)


async def prune_principals(
    session: AsyncSession, *, user_ids: Collection[str], org_ids: Collection[str]
) -> int:
    """``repositories.principals.prune_orphans``. The caller commits."""
    return await principals.prune_orphans(
        session, user_ids=user_ids, org_ids=org_ids, removed_users=clear_on_commit(session)
    )


__all__: list[str] = [
    "OrgSnapshot",
    "PrincipalSnapshot",
    "ProjectStateSnapshot",
    "delete_principal",
    "delete_principal_org",
    "prune_principals",
    "upsert_principal",
    "upsert_principal_org",
]
