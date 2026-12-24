"""The worker-side "memory is hard OFF" verdict.

An admin, org or self OFF used to stop only recall injection: the consolidation worker never read
``memoryAdminEnabled``, ``memorySelfEnabled``, the org gate or whether the user is enabled. Every
worker loop that spends LLM money or mutates a user's derived rows now asks this module, so there is
one verdict per layer: ``principal.memory_hard_off`` here, its SQL twin
``principals.hard_off_exists`` for the set-shaped readers (the decay scan).

Hard OFF is every ``memory_state`` reason EXCEPT ``not_granted``: the admin grant never gated
consolidation (Deep memory is a self-scoped per-project opt-in), so gating on ``effective`` would
silently stop existing Deep users. Stored rows are never deleted by an OFF.

An admin FORBID of Deep memory (``memoryGrants`` / the org default ``deep: off``) is a hard off
too, resolved through ``memory_state.deep_state``: it overrides even a project the user turned ON,
so it cannot be a per-project ``gate_off``. It is released as ``user_memory_off`` like every other
hard off, because ``gate_off`` parking is expired by the retention sweep and an admin forbid must
never cause a deletion.

The worker asks before it spends. A user can withdraw while a model call runs. So
`require_memory_still_on` asks again before a later call, and `require_memory_on` asks in the
write transaction.

Fail-open vs fail-safe, decided here so no caller re-derives it:
- local mode (``auth_enabled`` False) and ids with NO mirror row (the evaluation harness) are never
  hard off;
- a lookup ERROR is returned, never raised, and never read as "on": the caller releases the job as
  a fault-kind reason instead of running (spend-safe, like the project gate's own probe).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, NamedTuple

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import principals
from ..repositories.erase_guard import begin_write
from ..shared.memory_state import deep_root_default, deep_state
from ..shared.platform.logs import logger
from ..shared.project_scope import deep_state_for_project
from ..shared.runtime_config import get_settings


class MemoryGateDiscard(Exception):
    """Raised by ``require_memory_on`` when the consent went away (or could not be read) during
    the model calls: no later call is made, a write transaction rolls back and nothing is stored. The
    spend already incurred stays on the caller's meter, which charges it. ``error`` is the lookup
    failure, or None. ``project_off`` is True when only the Deep memory switch of the project is
    off, and False for a hard off of the user."""

    def __init__(self, error: Exception | None = None, *, project_off: bool = False) -> None:
        super().__init__()
        self.error = error
        self.project_off = project_off


class DeepScope(NamedTuple):
    """One user's Deep-memory gate inputs, cached per tick by ``deep_memory_enabled_for``.

    ``enabled`` / ``disabled`` are the user's explicit per-project sets; ``root_default`` is their
    ADMIN Deep default (the fallback of a project with no explicit ancestor), lowered by the user's
    own global off; ``forbidden`` is an admin Deep FORBID, which overrides even an explicit project
    ON. The defaulted tail keeps a bare ``(enabled, disabled)`` pair a valid cache entry, so
    ``DeepScope(*entry)`` reads both."""

    enabled: set[str]
    disabled: set[str]
    root_default: bool = False
    forbidden: bool = False


DeepGateCache = dict[str, tuple[Any, ...]]


async def load_deep_scope(session: AsyncSession, user_id: str) -> DeepScope:
    """The user's explicit Deep sets plus their user-level Deep verdict, in one session.

    The verdict is read only in multi-tenant mode and only for a user with a mirror row (the
    evaluation harness mints ids with none), so local mode and no-row ids see exactly the
    explicit sets. Only an admin FORBID is carried as ``forbidden``: a platform hard off (org off,
    admin memory off, ...) is ``memory_off_verdict``'s, released before the project gate runs.
    """
    enabled = await principals.get_deep_memory_enabled_projects(session, user_id)
    disabled = await principals.get_deep_memory_disabled_projects(session, user_id)
    if (
        not get_settings().auth_enabled
        or (gate := (await principals.get_gate_inputs(session, [user_id])).get(user_id)) is None
    ):
        return DeepScope(enabled, disabled)
    state = deep_state(gate)
    return DeepScope(enabled, disabled, deep_root_default(state), state.reason == "forbidden")


def deep_forbidden(cache: Mapping[str, tuple[Any, ...]], user_id: str) -> bool:
    """Whether *cache* holds an admin Deep FORBID for *user_id* (False when it holds no entry)."""
    return user_id in cache and DeepScope(*cache[user_id]).forbidden


async def memory_off_verdict(
    sm: async_sessionmaker[AsyncSession], user_ids: Collection[str]
) -> tuple[set[str], Exception | None]:
    """``(hard_off_user_ids, None)``, or ``(set(), error)`` when the read failed.

    One query for the whole collection, in a fresh session of *sm*, so a caller needing a fresh
    single-user read passes ``{user_id}`` and a per-tick caller passes every claimed id.
    """
    if not user_ids or not get_settings().auth_enabled:
        return set(), None
    try:
        async with sm() as session:
            return await principals.hard_off_user_ids(session, user_ids), None
    except Exception as exc:  # noqa: BLE001 - erring toward NOT spending: the caller defers
        logger.warn(f"[MemoryConsolidation] memory gate lookup failed: {type(exc).__name__}")
        return set(), exc


async def require_memory_on(
    session: AsyncSession, user_id: str, project: str | None, *, lock: bool = True
) -> None:
    """Raise :class:`MemoryGateDiscard` unless *user_id* may have rows of *project* stored now.

    Call it in the write transaction, after the inserts and before the source check. It reads the
    hard off of the user and the Deep memory switch of the project. A failed read counts as "do
    not write".

    With *lock*, it first locks the mirror rows of the user in shared mode. Each mirror write that
    changes a user changes the principal row, so it cannot commit between this check and the
    commit. On SQLite the write lock does the same for every writer.
    """
    try:
        if lock:
            await begin_write(session)
            await principals.lock_gate_rows(session, user_id)
        if get_settings().auth_enabled and await principals.hard_off_user_ids(session, [user_id]):
            raise MemoryGateDiscard
        scope = await load_deep_scope(session, user_id)
    except MemoryGateDiscard:
        raise
    except Exception as exc:  # noqa: BLE001 - an unread consent stores nothing
        logger.warn(f"[MemoryConsolidation] memory gate lookup failed: {type(exc).__name__}")
        raise MemoryGateDiscard(exc) from exc
    if scope.forbidden:
        raise MemoryGateDiscard
    if project is None or not deep_state_for_project(
        project, scope.enabled, scope.disabled, root_default=scope.root_default
    ):
        raise MemoryGateDiscard(project_off=True)


async def require_memory_still_on(
    sm: async_sessionmaker[AsyncSession], user_id: str, project: str | None
) -> None:
    """The check of `require_memory_on` in a short session of its own, with no lock. Call it before
    a later model call or embedding call. It does not decide the write."""
    async with sm() as session:
        await require_memory_on(session, user_id, project, lock=False)
