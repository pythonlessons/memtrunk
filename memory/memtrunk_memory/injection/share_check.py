"""The pool check of shared memory at the moment of its use.

Recall reads the pool of a project when it searches. A saved block, a hop and a block that is about
to go out read it again here, from fresh rows. A check that cannot run fails. A saved block or a
new block that fails is dropped as a whole, and a hop then shows the rows of the caller only.

A saved block is also dropped when recall is now off for the project of one of its rows. A block
that stays keeps no id of a found row whose project is off.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from ..shared import knob_store, settings_store
from ..shared.knob_defaults import all_knob_defaults
from ..shared.linked_sets import excluded_projects
from ..shared.platform.engine import get_memory_sessionmaker
from ..shared.platform.logs import logger
from ..shared.project_scope import ProjectInjectScope
from ..shared.request_state import RequestStateCarrier
from ..shared.runtime_config import bool_setting, get_settings
from . import erase_marks
from .ledger import LedgerEntry, SessionLedger, reset_ledger
from .ledger_erase import ShareRecord, block_rows, row_users
from .share_scope import _expand_share_scope

if TYPE_CHECKING:
    from .recall_injection import _LedgerContext, _RecallScope, _RenderedSelection

_SWITCH = "memoryProjectSharingEnabled"
_CROSS_PROJECT = "memoryCrossProject"


def shares_of(
    caller: str,
    pool_project: str | None,
    rows: Iterable[tuple[Mapping[str, Any], Iterable[str]]],
) -> set[ShareRecord]:
    """The records of the rows of other people. *rows* pairs each row with the users that it counts
    for. A user who is not the owner of a row, because no one can name the source of its text, must
    still share the project of the pool."""
    return {
        ShareRecord(
            user, pool_project, row.get("project") if user == row.get("userId") else pool_project
        )
        for row, users in rows
        for user in users
        if user != caller
    }


def item_sharing(
    row: Mapping[str, Any], scope_user_id: str | list[str], caller: str, project: str | None
) -> dict[str, Any]:
    """The ``shared`` field of one ``memory_recall`` item. A shared item names no session, because
    that session is of another person. Its project is *project*, the one of the request."""
    if row_users(row, scope_user_id) == [caller]:
        return {"shared": False}
    return {"shared": True, "sessionId": None, "project": project}


async def _pooling_on() -> bool:
    """Whether a new recall pools now: the switch is on and cross-project recall is off. Both count
    as stored now too, because another process can change them before the settings cache of this
    process."""
    if not bool_setting(_SWITCH) or bool_setting(_CROSS_PROJECT):
        return False
    async with get_memory_sessionmaker()() as db:
        stored = await settings_store.get_many(db, (_SWITCH, _CROSS_PROJECT))
    defaults = all_knob_defaults()
    now = {key: stored.get(key, defaults[key]) for key in (_SWITCH, _CROSS_PROJECT)}
    if now[_SWITCH] is True and now[_CROSS_PROJECT] is not True:
        return True
    # Without this, the next search would still pool, and its block would be refused again.
    await knob_store.reload()
    return False


async def _members_now(
    caller: str, pool_project: str | None, request: RequestStateCarrier | None = None
) -> dict[str, frozenset[str]]:
    """The keys of each member of the caller's pool of *pool_project*. *request* shares its one
    read with the recall scope."""
    members: dict[str, frozenset[str]] = {}
    carrier = request or SimpleNamespace(state=SimpleNamespace())
    await _expand_share_scope(carrier, caller, pool_project, members)
    return members


async def shares_hold(
    caller: str, shares: Collection[ShareRecord], request: RequestStateCarrier | None = None
) -> bool:
    """Whether each record still holds: recall pools now, the member is in the caller's pool and
    the member authorizes the project of the row. No records need no read."""
    if not shares:
        return True
    try:
        if not await _pooling_on():
            return False
        pools = {
            project: await _members_now(caller, project, request)
            for project in {share.pool_project for share in shares}
        }
        return all(
            share.row_project in pools[share.pool_project].get(share.member, ()) for share in shares
        )
    except Exception as exc:  # noqa: BLE001 — fail-closed: an unknown pool shares nothing
        logger.warn(f"[memory] pool check failed for user_id={caller}: {type(exc).__name__}")
        return False


def _accounted(user_id: str, ledger: SessionLedger, own_rows_only: bool) -> bool:
    """False when *ledger* is closed to a request with this *own_rows_only*, or when it can hold a
    row of another person that no record covers. Without auth there is one user, so unknown owners
    are that user."""
    if own_rows_only in ledger.closed_to:
        return False
    if ledger.unknown_owners and get_settings().auth_enabled:
        return False
    return ledger.owners - {user_id} <= {share.member for share in ledger.shares}


def _unmarked(user_id: str, ledger: SessionLedger, now: erase_marks.Marks | None) -> bool:
    """Whether no erase mark of a user of *ledger* differs in *now*."""
    users = None if ledger.unknown_owners else (user_id, *ledger.owners)
    return erase_marks.unchanged(ledger.marks, now, users)


def _switched_on(ledger: SessionLedger, scope: ProjectInjectScope) -> bool:
    """Whether recall is on for each project of *ledger*: of its rows, and of each pool that its
    searches asked. With unknown projects, no project may be off."""
    if not scope.explicit_off:
        return True
    if ledger.unknown_projects:
        return False
    return not excluded_projects(scope, ledger.projects)


def _forget_off_ids(ledger: SessionLedger, scope: ProjectInjectScope) -> None:
    """Remove the ids of the found rows whose project is off. The ledger takes a new set, because a
    request in flight holds the old one with its earlier switches. Without an id, its hop could show
    a row that it skipped before. An id that its hop adds reaches the new set too."""
    found = ledger.seen_ids
    if scope.explicit_off and (off := excluded_projects(scope, set(found.project_of.values()))):
        ledger.seen_ids = found.without(off)


def covered(ctx: _LedgerContext, ledger: SessionLedger, *, scope: ProjectInjectScope) -> bool:
    """Whether the checks of this request cover all that *ledger* holds now. Another request can
    save into it while this one waits."""
    if not _accounted(ctx.user_id, ledger, ctx.own_rows_only):
        return False
    if not _unmarked(ctx.user_id, ledger, ctx.marks):
        return False
    return ledger.shares <= ctx.checked and _switched_on(ledger, scope)


async def checked_entries(
    user_id: str, ledger: SessionLedger, *, own_rows_only: bool, scope: ProjectInjectScope
) -> tuple[LedgerEntry, ...]:
    """The entries of *ledger* that may go out now: all of them or none. Writes nothing."""
    now = await erase_marks.read()
    # Taken after the read, so that an erase of this process during the read empties them.
    entries, shares = tuple(ledger.entries), set(ledger.shares)
    if not (
        _accounted(user_id, ledger, own_rows_only)
        and _unmarked(user_id, ledger, now)
        and _switched_on(ledger, scope)
    ):
        return ()
    return entries if await shares_hold(user_id, shares) else ()


def _dropped(ctx: _LedgerContext) -> _LedgerContext:
    reset_ledger(user_id=ctx.user_id, pin_key=ctx.pin_key)
    return replace(ctx, ledger=None, seeded=False)


async def checked_context(
    request: RequestStateCarrier,
    ctx: _LedgerContext | None,
    *,
    own_rows_only: bool,
    scope: ProjectInjectScope,
) -> _LedgerContext | None:
    """*ctx* with the erase marks of the request and its saved block checked. A block that fails
    is dropped, so the request runs its own recall. None when the marks cannot be read, so that
    the request saves no block. Call it before the first read of memory rows."""
    if ctx is None:
        return None
    ctx = replace(ctx, marks=await erase_marks.read(), own_rows_only=own_rows_only)
    if ctx.marks == erase_marks.FAILED:
        _dropped(ctx)
        return None
    if (ledger := ctx.ledger) is None:
        return ctx
    shares = set(ledger.shares)
    if (
        _accounted(ctx.user_id, ledger, ctx.own_rows_only)
        and _unmarked(ctx.user_id, ledger, ctx.marks)
        and _switched_on(ledger, scope)
        and await shares_hold(ctx.user_id, shares, request)
    ):
        ctx.checked.update(shares)
        _forget_off_ids(ledger, scope)
        return ctx
    return _dropped(ctx)


async def check_before_send(
    caller: str, shares: set[ShareRecord], ctx: _LedgerContext | None
) -> tuple[bool, _LedgerContext | None]:
    """The check just before a new block goes out, together with the saved block that goes with
    it. Returns whether the new block may go out, and *ctx* without a saved block that failed."""
    held = set(ctx.ledger.shares) if ctx is not None and ctx.ledger is not None else set()
    if await shares_hold(caller, shares | held):
        if ctx is not None:
            ctx.checked.update(shares | held)
        return True, ctx
    if ctx is not None and held:
        ctx = _dropped(ctx)
    return not shares, ctx


async def check_recalled_block(
    caller: str,
    scope: _RecallScope,
    *,
    selection: _RenderedSelection,
    read: Mapping[Any, tuple[Any, Any]],
    ctx: _LedgerContext | None,
) -> tuple[set[ShareRecord], bool, _LedgerContext | None]:
    """``check_before_send`` for the block of one recall. Returns the records to save with the
    block, too. The rows that the in-block drop removed are checked, because its hook can keep
    them."""

    def records(rows: Iterable[tuple[Mapping[str, Any], Iterable[str]]]) -> set[ShareRecord]:
        return shares_of(caller, scope.effective_project, rows)

    shares = records(
        block_rows(
            delivered=selection.delivery_rows,
            read=read,
            rendered_ids=selection.rendered_ids,
            scope_user_id=scope.scoped_user_id,
        )
    )
    dropped = records(
        (drop.row, row_users(drop.row, scope.scoped_user_id)) for drop in selection.inblock.drops
    )
    holds, ctx = await check_before_send(caller, shares | dropped, ctx)
    return shares, holds, ctx


@dataclass(frozen=True, slots=True)
class HopPool:
    """The scope of one hop, limited to the members who share with the caller now."""

    users: str | list[str]
    authorized: Mapping[str, Collection[str]] | None
    pool_project: str | None

    async def admit(
        self, rows: list[dict[str, Any]], seen_ids: set[Any]
    ) -> tuple[list[dict[str, Any]], set[ShareRecord]]:
        """The unseen rows that the hop may show, and the records of those of other people. When
        one record fails, the hop shows the rows of the caller only."""
        caller = self.users if isinstance(self.users, str) else self.users[0]
        unseen = [row for row in rows if row["id"] not in seen_ids]
        # A row without an owner gets no pool, so in a pooled scope it fails the check.
        shares = {
            ShareRecord(owner, self.pool_project if row.get("userId") else None, row.get("project"))
            for row in unseen
            for owner in row_users(row, self.users)
            if owner != caller
        }
        if await shares_hold(caller, shares):
            return unseen, shares
        return [row for row in unseen if row.get("userId") == caller], set()


async def current_hop_pool(
    user_id: str | list[str],
    pool_project: str | None,
    authorized: Mapping[str, Collection[str]] | None,
) -> HopPool:
    """The owners and keys that the caller of a hop named, limited to the pool of *pool_project*
    as it is now. It only shortens both. A scope with one user needs no read."""
    if isinstance(user_id, str) or len(user_id) < 2:
        return HopPool(user_id, authorized, pool_project)
    caller = user_id[0]
    pool: dict[str, frozenset[str]] = {}
    try:
        if await _pooling_on():
            pool = await _members_now(caller, pool_project)
    except Exception as exc:  # noqa: BLE001 — fail-closed: an unknown pool shares nothing
        logger.warn(f"[memory] hop pool read failed for user_id={caller}: {type(exc).__name__}")
    members = [member for member in user_id[1:] if member in pool]
    if authorized is not None:
        current = {m: frozenset(authorized.get(m, ())) & pool[m] for m in members}
        if caller in authorized:
            current[caller] = frozenset(authorized[caller])
        authorized = current
    return HopPool([caller, *members], authorized, pool_project)
