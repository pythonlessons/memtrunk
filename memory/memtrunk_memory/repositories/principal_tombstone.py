"""A delete or prune keeps a closed row when a missing row would release restricted text.

The checks for background work read the closed row. Reads of a live principal skip it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from typing import Any
from weakref import ref

from sqlalchemy import delete, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryPrincipal, MemoryPrincipalProject
from ..shared.platform.clock import now_iso
from ..shared.runtime_config import get_settings
from . import lock_wait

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


async def lock_consent(session: AsyncSession, user_id: str | None = None) -> None:
    """Protect the mirror until commit, including a principal that does not exist yet.

    PostgreSQL lock order for each service transaction:

    Operation                  Inventory   Owner       Then
    Org change or prune        exclusive   none        Mirror and erasure writes
    Principal push or delete   shared      exclusive   Mirror and erasure writes
    Direct capture             shared      exclusive   Session twin check and inbox insert
    Recall query capture       shared      exclusive   Query insert

    Only the first operation can wait. A later operation tries each lock without waiting,
    including an inventory upgrade. On conflict, roll back the whole transaction.
    A savepoint rollback can release locks, so each operation takes them again.
    """
    if session.get_bind().dialect.name != "postgresql":
        # The erase guard imports session_memory, which imports principals.
        from .erase_guard import begin_write  # noqa: PLC0415

        await begin_write(session)
        return
    root = session.sync_session.get_transaction()
    previous = session.info.get("memory_consent_transaction")
    composed = root is not None and previous is not None and previous() is root
    function = "pg_try_advisory_xact_lock" if composed else "pg_advisory_xact_lock"
    inventory = function if user_id is None else f"{function}_shared"
    locks: list[tuple[str, dict[str, str]]] = [(f"SELECT {inventory}(1, 0)", {})]
    if user_id is not None:
        locks.append((f"SELECT {function}(2, hashtext(:owner))", {"owner": user_id}))
    for statement, params in locks:
        if not composed:
            await lock_wait.wait_for_lock(session, text(statement), params)
        elif not await session.scalar(text(statement), params):
            raise RuntimeError("Conflicting consent change. Roll back the transaction.")
    transaction = session.sync_session.get_transaction()
    assert transaction is not None
    session.info["memory_consent_transaction"] = ref(transaction)


async def drop_principals(
    session: AsyncSession,
    user_ids: Collection[str],
    *,
    off: Callable[[AsyncSession, Collection[str]], Awaitable[set[str]]],
) -> None:
    """Remove the project rows and close restricted principals when auth is on.

    A project opt-out holds the whole user because the closed row keeps no project names.
    A new snapshot replaces the closed row and supplies the current switches.
    """
    projects = await session.execute(
        delete(MemoryPrincipalProject)
        .where(MemoryPrincipalProject.userId.in_(user_ids))
        .returning(MemoryPrincipalProject.userId, MemoryPrincipalProject.injectDisabled)
    )
    doomed = delete(MemoryPrincipal).where(MemoryPrincipal.userId.in_(user_ids))
    if get_settings().auth_enabled:
        # PostgreSQL: without this lock, the update below does not see a push that is still open,
        # and the delete then removes the row that the push turned off. The lock comes after the
        # project rows, where the writes below took the principal rows before. So the lock order
        # of the tables stays. SQLite ignores it, and its one write lock already serializes.
        locked = await session.scalars(
            select(MemoryPrincipal.userId)
            .where(MemoryPrincipal.userId.in_(user_ids))
            .order_by(MemoryPrincipal.userId)
            .with_for_update()
        )
        restricted = await off(session, user_ids)
        restricted.update(owner for owner, disabled in projects if disabled)
        await session.execute(
            update(MemoryPrincipal)
            .where(MemoryPrincipal.userId.in_(restricted), LIVE)
            .values(**_CLOSED, version=MemoryPrincipal.version + 1, syncedAt=now_iso())
        )
        # A project switch can outlive its principal.
        session.add_all(
            MemoryPrincipal(userId=owner, **_CLOSED, version=1, syncedAt=now_iso())
            for owner in restricted.difference(locked)
        )
        doomed = doomed.where(LIVE)
    await session.execute(doomed)
