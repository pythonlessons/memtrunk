"""A gate that holds a recall while a second session runs, and a check that an erase did its work."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.pool import StaticPool

from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker


class _Gate:
    """Stops one call of a patched coroutine after its real body, until the test releases it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> None:
        self.reached, self.release = asyncio.Event(), asyncio.Event()
        real = getattr(module, name)

        async def gated(*args: Any, **kwargs: Any) -> Any:
            result = await real(*args, **kwargs)
            self.reached.set()
            await self.release.wait()
            return result

        monkeypatch.setattr(module, name, gated)

    async def run(self, call: Awaitable[Any], meanwhile: Callable[[], Awaitable[Any]]) -> Any:
        """Run *call*, run *meanwhile* while the call waits and return the result of the call."""
        # On one connection, the rollback of one session ends the transaction of each other session.
        assert not isinstance(get_memory_engine().pool, StaticPool), (
            "A gate needs one connection for each session. Use install_session, not db_session."
        )
        task = asyncio.ensure_future(call)
        await asyncio.wait_for(self.reached.wait(), 30)
        await meanwhile()
        self.release.set()
        return await task


async def erase_and_check(erase: Callable[[], Awaitable[Any]], *gone: ColumnElement[bool]) -> None:
    """Run *erase*. A row matches *gone* before the erase, and no row matches after it."""

    async def count() -> int:
        async with get_memory_sessionmaker()() as session:
            return await session.scalar(select(func.count()).where(*gone))

    assert await count(), "There is no row to erase, so this check proves nothing."
    await erase()
    assert await count() == 0, "The erase did not remove its rows."
