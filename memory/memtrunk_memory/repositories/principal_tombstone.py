"""The closed row that a delete or a prune keeps for a user whose memory is off.

Captured turns and stored rows stay after a principal delete. A user with no mirror row does not
count as off, so the enrichment could then select the held text of an off user. A delete
therefore keeps a closed principal row for such a user when auth is on. The predicates that decide
"off" read the row as any other. The reads of a live principal leave it out (:data:`LIVE`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import Any

from sqlalchemy import ColumnElement, SQLColumnExpression, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from ..shared.models import MemoryPrincipal, MemoryPrincipalProject
from ..shared.platform.clock import now_iso
from ..shared.runtime_config import get_settings

# The ``role`` that marks a kept row. It is reserved: :func:`live_role` keeps a push from it.
_DELETED_ROLE = "memtrunk:deleted"

# The rows of ``MemoryPrincipal`` that stand for a gateway user.
LIVE = MemoryPrincipal.role != _DELETED_ROLE

# Every column of a kept row except its key, ``version`` and ``syncedAt``. ``orgId`` is None, so
# the row stays off also after its org row goes.
_CLOSED: dict[str, Any] = dict(
    role=_DELETED_ROLE,
    orgId=None,
    enabled=False,
    memoryEnabled=False,
    memorySelfEnabled=False,
    memoryAdminEnabled=False,
    sessionContentOptIn=False,
    captureUnattributedEnabled=False,
    usefulnessJudgeEnabled=False,
    summarizerFallbackAllowed=False,
    approvedAt=None,
    agentMemoryOptInAt=None,
    usefulnessJudgeOptInAt=None,
    usefulnessJudgeEnabledAt=None,
    usefulnessCrosscheckOptInAt=None,
    links={},
    memoryGrants={},
    memorySelf={},
)


def live_role(role: str) -> str:
    """The role to store for a pushed *role*. A push of the reserved mark stores ``member``."""
    return "member" if role == _DELETED_ROLE else role


async def drop_principals(
    session: AsyncSession,
    user_ids: Collection[str],
    *,
    off: Callable[[SQLColumnExpression[str]], ColumnElement[bool]],
) -> None:
    """Remove the mirror rows of *user_ids* and their project rows.

    With auth on, a user that *off* matches keeps a closed row in place of the delete. The row
    changes in place, so a shared row lock on it still holds the change back. A kept row then
    stays as it is. With auth off, each row goes. With auth on, the named rows are locked before
    *off* reads them, so the delete waits for an open push of a user.
    """
    await session.execute(
        delete(MemoryPrincipalProject).where(MemoryPrincipalProject.userId.in_(user_ids))
    )
    doomed = delete(MemoryPrincipal).where(MemoryPrincipal.userId.in_(user_ids))
    if get_settings().auth_enabled:
        # PostgreSQL: without this lock, the update below does not see a push that is still open,
        # and the delete then removes the row that the push turned off. The lock comes after the
        # project rows, where the writes below took the principal rows before. So the lock order
        # of the tables stays. SQLite ignores it, and its one write lock already serializes.
        await session.execute(
            select(MemoryPrincipal.userId)
            .where(MemoryPrincipal.userId.in_(user_ids))
            .order_by(MemoryPrincipal.userId)
            .with_for_update()
        )
        user = aliased(MemoryPrincipal)  # *off* reads this table, so the outer one needs a name.
        found = select(user.userId).where(user.userId.in_(user_ids), off(user.userId))
        await session.execute(
            update(MemoryPrincipal)
            .where(MemoryPrincipal.userId.in_(found), LIVE)
            .values(**_CLOSED, version=MemoryPrincipal.version + 1, syncedAt=now_iso())
        )
        doomed = doomed.where(LIVE)
    await session.execute(doomed)
