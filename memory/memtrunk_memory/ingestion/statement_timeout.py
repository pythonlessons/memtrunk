"""The raised statement timeout of the worker, for its write transactions and for the reads of an
ingest plan."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession, async_sessionmaker


async def apply_worker_statement_timeout(session: AsyncSession, timeout_ms: int) -> None:
    """Raise this transaction's statement_timeout above the memory-pool listener's 5s default,
    for the rest of *session*'s transaction.

    A later ``SET LOCAL`` in the same transaction supersedes the listener's ``after_begin``
    value. Under PgBouncer transaction pooling a session-level GUC would not reliably reach the
    statement that needs it. The worker calls this first in each write transaction and in each
    short session that reads for a plan. Every other memory-pool transaction keeps the default.
    Postgres only, because SQLite has no ``statement_timeout``. *timeout_ms* is an int from
    validated settings bounds, so the f-string is no injection surface. ``SET`` rejects bind
    parameters. A failure propagates, because keeping the 5s default silently is the bug that
    this exists to fix.
    """
    if cast(AsyncEngine | AsyncConnection, session.bind).dialect.name != "postgresql":
        return
    await session.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))


@asynccontextmanager
async def reading_session(
    sm: async_sessionmaker[AsyncSession], timeout_ms: int | None
) -> AsyncIterator[AsyncSession]:
    """A short session for the reads of a plan. The caller closes it before its next slow call.
    *timeout_ms* None keeps the default of the pool."""
    async with sm() as session:
        if timeout_ms is not None:
            await apply_worker_statement_timeout(session, timeout_ms)
        yield session
