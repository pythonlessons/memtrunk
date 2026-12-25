"""The wait for an advisory lock of PostgreSQL, with a time limit of its own.

A wait counts against ``statement_timeout``. A writer can hold the erase lock or the graph lock of
a user for longer than one statement of the memory pool may take.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from sqlalchemy import TextClause, text
from sqlalchemy.ext.asyncio import AsyncSession

LOCK_WAIT_MS: Final = 30_000
_READ_TIMEOUT: Final = text(
    "SELECT current_setting('statement_timeout'), "
    "extract(epoch FROM current_setting('statement_timeout')::interval) * 1000"
)
_SET_TIMEOUT: Final = text("SELECT set_config('statement_timeout', :value, true)")


async def wait_for_lock(
    session: AsyncSession, statement: TextClause, params: Mapping[str, str]
) -> None:
    """Run the lock *statement* with a limit of at least ``LOCK_WAIT_MS``, and then put the
    limit of the transaction back. A higher limit stays, and 0 means no limit.
    """
    previous, milliseconds = (await session.execute(_READ_TIMEOUT)).one()
    if raised := 0 < milliseconds < LOCK_WAIT_MS:
        await session.execute(_SET_TIMEOUT, {"value": str(LOCK_WAIT_MS)})
    await session.execute(statement, params)
    # A failed lock statement skips this. The rollback of the transaction or of the savepoint
    # then restores the value.
    if raised:
        await session.execute(_SET_TIMEOUT, {"value": previous})
