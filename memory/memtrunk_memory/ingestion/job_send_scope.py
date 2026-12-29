"""The memory send gate of the jobs that send stored text to a model (``shared/send_gate.py``).

Each request of a scope reads the memory state of the user and the project first. Two scopes are
exceptions. A ``user_send_scope`` reads the state of the user only, because its work has no single
project. An ``owner_send_scope`` reads whether the memory of each user of a batch of rows is off.
When memory is off, or the read fails, the request and each later one do not leave, and the scope
raises ``MemoryGateDiscard``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterable, Mapping
from contextlib import asynccontextmanager
from functools import partial, wraps
from typing import Any, Concatenate, ParamSpec, Protocol, TypeVar

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.enrichment_backlog import off_user_ids
from ..repositories.principals import load_inject_scopes
from ..shared import send_gate
from ..shared.platform.logs import logger
from ..shared.runtime_config import get_settings
from .consolidation_memory_gate import (
    MemoryGateDiscard,
    memory_off_verdict,
    require_memory_still_on,
)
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


async def require_user_memory(sm: _Sessionmaker, user_id: str) -> None:
    """Raise ``MemoryGateDiscard`` when memory is off for *user_id*, or when the read failed.
    ``error`` is then the failed read. It reads no project switch, so it serves work that has no
    single project."""
    off, error = await memory_off_verdict(sm, {user_id})
    if off or error is not None:
        raise MemoryGateDiscard(error)


@asynccontextmanager
async def user_send_scope(sm: _Sessionmaker, user_id: str) -> AsyncIterator[send_gate.SendGate]:
    """Gate each model request of this context on ``require_user_memory``."""
    read = partial(require_user_memory, sm, user_id)
    async with send_gate.scope(read, refuse=MemoryGateDiscard) as gate:
        yield gate


async def require_owners_memory(
    sm: _Sessionmaker, user_ids: Collection[str], projects: Collection[tuple[str, str]]
) -> None:
    """Check the owners and the project switches of captured turns for each send."""
    if not get_settings().auth_enabled:
        return
    try:
        async with sm() as session:
            # A replacement between reads must not combine permissions from different snapshots.
            if projects:
                if session.get_bind().dialect.name == "postgresql":
                    await session.connection(
                        execution_options={"isolation_level": "REPEATABLE READ"}
                    )
                else:
                    connection = await session.connection()
                    raw = await connection.get_raw_connection()
                    if not getattr(raw.driver_connection, "in_transaction", False):
                        await connection.exec_driver_sql("BEGIN")
            off = await off_user_ids(session, user_ids)
            # Selection follows the project key and its ancestors without resolving links.
            scopes = await load_inject_scopes(session, {owner: {} for owner, _ in projects})
            excluded = any(scopes[owner].is_excluded(project) for owner, project in projects)
    except Exception as exc:  # noqa: BLE001 - an unread state sends nothing
        logger.warn(f"[MemoryEnrichment] memory state read failed: {type(exc).__name__}")
        raise MemoryGateDiscard(exc) from exc
    if off or excluded:
        raise MemoryGateDiscard


@asynccontextmanager
async def owner_send_scope(
    sm: _Sessionmaker, rows: Iterable[Mapping[str, Any]]
) -> AsyncIterator[send_gate.SendGate]:
    """Gate each model request of this context on ``require_owners_memory`` for the users of
    *rows*. One request can carry the text of all the rows, so one off user refuses it."""
    users: set[str] = set()
    projects: dict[tuple[str, str], None] = {}
    for row in rows:
        users.add(row["userId"])
        # Only the capture selectors return a role. Chunk backfill also returns a project.
        if "role" in row and row.get("project") is not None:
            projects[row["userId"], row["project"]] = None
    read = partial(require_owners_memory, sm, users, projects.keys())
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


def zero_when_refused(stage: Callable[_P, Awaitable[int]]) -> Callable[_P, Awaitable[int]]:
    """An enrichment pass that counts no row when its send gate refused."""

    @wraps(stage)
    async def run(*args: _P.args, **kwargs: _P.kwargs) -> int:
        try:
            return await stage(*args, **kwargs)
        except MemoryGateDiscard:
            return 0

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
