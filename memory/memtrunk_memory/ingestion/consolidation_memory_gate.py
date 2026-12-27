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
write transaction. The send gate runs the same read before each model request of a digest job and
of a mining stage. It runs it before each request that the after-digest hook of an extension sends
through the async model clients of the package, and before the embedding, plan and label hook requests of
a report stage. The paid calls of the report stages use the consent read of their stage instead.

Fail-open vs fail-safe, decided here so no caller re-derives it:
- local mode (``auth_enabled`` False) and ids with NO mirror row (the evaluation harness) are never
  hard off;
- a lookup ERROR is returned, never raised, and never read as "on": the caller releases the job as
  a fault-kind reason instead of running (spend-safe, like the project gate's own probe).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import principals
from ..repositories.erase_guard import begin_write
from ..shared import send_gate
from ..shared.memory_state import (
    admin_value,
    blocks_consolidation,
    deep_root_default,
    deep_state,
)
from ..shared.platform.logs import logger
from ..shared.linked_sets import resolve_linked_sets, switch_reader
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
    ON. ``links`` is the path key to git key map of the user. ``self_off_default`` is True when the
    ADMIN Deep default is ON and the user's own global off lowers it. ``hard_off`` is True when
    memory is hard off for the user, an admin Deep FORBID included. ``mirrored`` is True when the
    scope holds the verdict of a mirror row, so never in local mode. The defaulted tail keeps a bare
    ``(enabled, disabled)`` pair a valid cache entry, so ``DeepScope(*entry)`` reads both."""

    enabled: set[str]
    disabled: set[str]
    root_default: bool = False
    forbidden: bool = False
    links: Mapping[str, str] = MappingProxyType({})
    self_off_default: bool = False
    hard_off: bool = False
    mirrored: bool = False

    def expires(self, project: str | None) -> bool:
        """Whether the waiting turns of *project* may expire: the gate is closed, and not only by
        the global switch of the user. A switch of the whole user never deletes a turn."""
        if self.allows(project):
            return False
        return not (self.self_off_default and self._replace(root_default=True).allows(project))

    def allowed(self, projects: Iterable[str]) -> set[str]:
        """The *projects* that ``allows`` says yes to. It resolves the linked keys one time, so the
        work grows with the projects plus the keys of this scope (``shared/linked_sets.py``)."""
        if self.forbidden:
            return set()
        sets = resolve_linked_sets(
            self.links, self.enabled, self.disabled, root_default=self.root_default
        )
        read = switch_reader(*sets)
        return {project for project in projects if read(project, self.root_default)[0]}

    def allows(self, project: str | None) -> bool:
        """Whether Deep memory is on for *project* (``shared/linked_deep.py``). Never for None."""
        return project is not None and project in self.allowed((project,))


DeepGateCache = dict[str, tuple[Any, ...]]


async def load_deep_scope(session: AsyncSession, user_id: str) -> DeepScope:
    """The user's explicit Deep sets, their links and their user-level verdict, in one session.

    It runs two statements. One reads the principal row one time, with its org. The other reads the
    project switches. The links hold in both modes. The verdict is read only in multi-tenant mode
    and only for a user with a mirror row (the evaluation harness mints ids with none), so local
    mode and no-row ids see the explicit sets and the links.
    """
    gate = (await principals.get_gate_inputs(session, [user_id])).get(user_id)
    enabled, disabled = await principals.get_deep_memory_switches(session, user_id)
    links = gate["links"] if gate else {}
    if gate is None or not get_settings().auth_enabled:
        return DeepScope(enabled, disabled, links=links)
    state = deep_state(gate)
    return DeepScope(
        enabled,
        disabled,
        deep_root_default(state),
        state.reason == "forbidden",
        links,
        state.reason == "user_off"
        and admin_value("deep", gate["user"]["memoryGrants"], gate["org_defaults"]).state == "on",
        hard_off=blocks_consolidation(state),
        mirrored=True,
    )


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


async def read_deep_scope(
    session: AsyncSession, user_id: str, *, lock: bool = True
) -> DeepScope | None:
    """The Deep scope of *user_id* now, or None when memory is hard off for the user or an admin
    forbids Deep memory.

    With *lock*, it first locks the mirror rows of the user in shared mode until the transaction
    ends. Each mirror write that changes a user changes the principal row, so the switches and the
    links that it returns stay true up to the commit. On SQLite the write lock does the same for
    every writer.
    """
    if lock:
        await begin_write(session)
        await principals.lock_gate_rows(session, user_id)
    scope = await load_deep_scope(session, user_id)
    return None if scope.hard_off else scope


async def read_expiry_scope(session: AsyncSession, user_id: str) -> DeepScope | None:
    """``read_deep_scope`` for a delete of turns that wait.

    With auth on, a user with no mirror row has no switch that a lock can hold. So the answer is
    None, and nothing of that user expires."""
    scope = await read_deep_scope(session, user_id)
    if scope is None or not get_settings().auth_enabled:
        return scope
    return scope if scope.mirrored else None


async def require_memory_on(
    session: AsyncSession, user_id: str, project: str | None, *, lock: bool = True
) -> None:
    """Raise :class:`MemoryGateDiscard` unless *user_id* may have rows of *project* stored now.

    Call it in the write transaction, after the inserts and before the source check. It reads the
    hard off of the user and the Deep memory switch of the project (``read_deep_scope``, which also
    takes *lock*). A failed read counts as "do not write". A job whose send gate refused a request
    does not write, also when memory is on again.
    """
    send_gate.raise_if_refused()
    try:
        scope = await read_deep_scope(session, user_id, lock=lock)
    except Exception as exc:  # noqa: BLE001 - an unread consent stores nothing
        logger.warn(f"[MemoryConsolidation] memory gate lookup failed: {type(exc).__name__}")
        raise MemoryGateDiscard(exc) from exc
    if scope is None:
        raise MemoryGateDiscard
    if not scope.allows(project):
        raise MemoryGateDiscard(project_off=True)


async def require_memory_still_on(
    sm: async_sessionmaker[AsyncSession], user_id: str, project: str | None
) -> None:
    """The check of `require_memory_on` in a short session of its own, with no lock. Call it before
    a later model call or embedding call. It does not decide the write."""
    async with sm() as session:
        await require_memory_on(session, user_id, project, lock=False)


async def deep_memory_enabled_for(
    sm: async_sessionmaker[AsyncSession],
    user_id: str,
    project: str | None,
    cache: DeepGateCache,
) -> bool:
    """Per-(user, project) Deep memory gate of a tick: ``DeepScope.allows`` for *project*.

    Opt-in: OFF unless the user turned it on for the project or a parent folder, or the ADMIN
    Deep default of the user is ON. A None project (the "(none)" bucket) is never eligible. The
    ``DeepScope`` of the user is loaded once and cached in *cache* (keyed by user_id). FAIL-SAFE:
    a lookup error resolves to False and never raises, so a transient error cannot cause spend on
    an unverified project and only defers to the next tick.
    """
    if project is None:
        return False
    if user_id not in cache:
        try:
            async with sm() as session:
                cache[user_id] = await load_deep_scope(session, user_id)
        except Exception as exc:  # noqa: BLE001 — fail-safe skip, never break the worker
            logger.warn(
                f"[MemoryConsolidation] deep-memory gate lookup failed for user_id={user_id}: "
                f"{type(exc).__name__}"
            )
            return False
    return DeepScope(*cache[user_id]).allows(project)
