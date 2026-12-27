"""The memory send gate of the jobs that send stored text to a model (``shared/send_gate.py``).

Each request of a scope reads the memory state of the user and the project first. When memory is
off, or the read fails, the request and each later one do not leave, and the scope raises
``MemoryGateDiscard``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial, wraps
from typing import Concatenate, ParamSpec, Protocol, TypeVar

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared import send_gate
from .consolidation_memory_gate import MemoryGateDiscard, require_memory_still_on
from .spend_meter import SpendMeter, spend_meter_scope

_Sessionmaker = async_sessionmaker[AsyncSession]
_P = ParamSpec("_P")
_T = TypeVar("_T")


class _Owned(Protocol):
    @property
    def user_id(self) -> str: ...
    @property
    def project(self) -> str | None: ...


@asynccontextmanager
async def memory_send_scope(
    sm: _Sessionmaker, user_id: str, project: str | None
) -> AsyncIterator[send_gate.SendGate]:
    """Gate each model request of this context on the memory state of *user_id* and *project*."""
    read = partial(require_memory_still_on, sm, user_id, project)
    async with send_gate.scope(read, refuse=MemoryGateDiscard) as gate:
        yield gate


@asynccontextmanager
async def job_send_scope(
    sm: _Sessionmaker, user_id: str, project: str | None, meter: SpendMeter
) -> AsyncIterator[None]:
    """``memory_send_scope`` for calls that *meter* records.

    A refusal before the first recorded request marks *meter* as settled, so the caller does not
    charge its estimate.
    """
    with spend_meter_scope(meter):
        gate = None
        try:
            async with memory_send_scope(sm, user_id, project) as gate:
                yield
        except MemoryGateDiscard:
            if gate is not None and gate.refusal is not None and not meter.attempts:
                meter.settled = True
            raise


def gated(
    owner: _Owned, call: Callable[Concatenate[_Sessionmaker, _P], Awaitable[_T]]
) -> Callable[Concatenate[_Sessionmaker, _P], Awaitable[_T]]:
    """*call* with each of its model requests gated on the user and the project of *owner*."""

    async def run(sm: _Sessionmaker, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        async with memory_send_scope(sm, owner.user_id, owner.project):
            return await call(sm, *args, **kwargs)

    return run


def ineligible_when_refused(
    stage: Callable[_P, Awaitable[str]],
) -> Callable[_P, Awaitable[str]]:
    """A report stage that gives the status ``ineligible`` when its send gate refused."""

    @wraps(stage)
    async def run(*args: _P.args, **kwargs: _P.kwargs) -> str:
        try:
            return await stage(*args, **kwargs)
        except MemoryGateDiscard:
            return "ineligible"

    return run
