"""The record of erases and the clear of the ledgers that an erase reaches.

A ledger keeps rendered blocks in process memory. One block can hold rows of more than one user,
so each ledger records whose rows it holds. An erase of a user drops each ledger that names the
user. Each erase also gets a number when it ends, so that a recall that is still running at that
time saves nothing of the user.

The store and the numbers are of one process. ``erase_marks`` carries an erase to the other
processes of one PostgreSQL database.
"""

from __future__ import annotations

import contextlib
import functools
import threading
import time
from collections import OrderedDict
from collections.abc import (
    AsyncIterator,
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, SessionTransaction

# Absolute on purpose: relatively importing the top-level metrics module from inside a
# memory/ subpackage can silently resolve to a memory-local `metrics`.
from ..shared.ledger_gate import memory_ledger_enabled
from ..shared.platform import metrics
from ..shared.platform.logs import logger
from . import erase_marks

if TYPE_CHECKING:
    from .ledger import SessionLedger

P = ParamSpec("P")
R = TypeVar("R")

# (user_id, pin_key) -> ledger. ledger.py owns the writes and the LRU order.
STORE: OrderedDict[tuple[str, str], SessionLedger] = OrderedDict()
# Guards a check together with its write, and an erase number together with its drop. A host can
# call the public ledger functions from more than one thread.
LOCK = threading.RLock()

_MAX_ERASED_USERS = 1024
_UNNUMBERED_REFUSAL_SECONDS = 600.0
_PENDING_KEY = "memtrunk_erased_users"
_COMMITTING_KEY = "memtrunk_erase_committing"

_number = 0
_erased: OrderedDict[str, int] = OrderedDict()  # user id -> number of its latest erase
_floor = 0  # the highest number among the records that the bound removed
_erased_at: float | None = None


class FoundIds(set[Any]):
    """The ids of the rows that a session found, with the project of each row.

    A saved block records the projects of the rows that it shows only. This record lets a check
    remove the other ids when recall goes off for their project."""

    # The set that replaced this one. A request in flight can still add ids here.
    replaced_by: FoundIds | None = None

    def __init__(self, ids: Iterable[Any] = ()) -> None:
        super().__init__()
        self.project_of: dict[Any, str | None] = {}
        self.update(ids)

    @classmethod
    def of(cls, rows: Sequence[Mapping[str, Any]]) -> FoundIds:
        """The ids of *rows*, with their projects."""
        found = cls(row["id"] for row in rows)
        found.project_of = {row["id"]: row.get("project") for row in rows}
        return found

    def update(self, *others: Iterable[Any]) -> None:
        for other in others:
            # Two sets read it, so a generator must become a tuple first.
            ids = other if isinstance(other, Collection) else tuple(other)
            if isinstance(ids, FoundIds):
                self.project_of.update(ids.project_of)
            super().update(ids)
            if self.replaced_by is not None:
                self.replaced_by.update(ids)

    def clear(self) -> None:
        super().clear()
        self.project_of.clear()

    def copy(self) -> FoundIds:
        return FoundIds(self)

    def only(self, ids: Iterable[Any]) -> FoundIds:
        """A new set of *ids*, with the projects that this set records for them."""
        part = FoundIds(ids)
        part.project_of = {i: self.project_of[i] for i in part if i in self.project_of}
        return part

    def without(self, projects: Collection[str]) -> FoundIds:
        """A new set without the ids of the rows of *projects*. It replaces this set, so an id that
        ``update`` adds here later reaches it too."""
        self.replaced_by = self.only(i for i in self if self.project_of.get(i) not in projects)
        return self.replaced_by


@dataclass(frozen=True, slots=True)
class ShareRecord:
    """One row of another person in a block: its owner, the project of the pool that gave it and
    the project of the row."""

    member: str
    pool_project: str | None
    row_project: str | None


@dataclass(slots=True)
class RowSources:
    """Whose rows a block holds, and the erase number from before the first read of those rows.

    ``owners`` None means that the owners are unknown. ``since`` None means that the writer took
    no number. ``agent_starts`` holds the consent start of each agent report in the block.
    ``shares`` holds a record for each row of another person. ``marks`` holds the erase marks from
    before the first read, and None means no read. ``saves`` False means that no block is saved.
    ``projects`` holds the project of each row that has one. None means unknown.
    ``closed_to`` holds the ``own_rows_only`` values of the requests that must not use the block. A
    writer that does not say is counted as a search over the pool."""

    owners: Collection[str] | None = None
    since: int | None = None
    agent_starts: Collection[str | None] = ()
    shares: Collection[ShareRecord] = ()
    marks: erase_marks.Marks | None = None
    saves: bool = True
    projects: Collection[str] | None = None
    closed_to: Collection[bool] = (True,)


def closed_by(scope_user_id: str | list[str], *, own_rows_only: bool = False) -> tuple[bool, ...]:
    """The ``closed_to`` of a search over *scope_user_id*. A request without ``own_rows_only`` must
    not take the smaller block of a request with it, and the other way round after a pool."""
    if own_rows_only:
        return (False,)
    return () if isinstance(scope_user_id, str) else (True,)


def locked(func: Callable[P, R]) -> Callable[P, R]:
    """Run *func* under ``LOCK``."""

    @functools.wraps(func)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        with LOCK:
            return func(*args, **kwargs)

    return run


def erase_number() -> int:
    """The number of the latest erase. Take it before the first database read."""
    return _number


async def hop_start(sources: RowSources | None) -> int:
    """The erase number before the first read of a hop. Also take the marks for its save."""
    since = erase_number()
    if sources is not None and sources.saves and memory_ledger_enabled():
        sources.marks = await erase_marks.read()
    return since


def is_stale(user_id: str, sources: RowSources) -> bool:
    """Whether a write of *sources* into a ledger of *user_id* must be refused.

    Without a number, the write is refused when any erase ran in the last 10 minutes. A write
    whose mark read failed is always refused."""
    if sources.marks == erase_marks.FAILED:
        return True
    if sources.since is None:
        if _erased_at is None:
            return False
        return time.monotonic() - _erased_at < _UNNUMBERED_REFUSAL_SECONDS
    if sources.owners is None:
        return _number > sources.since
    return any(_erased.get(owner, _floor) > sources.since for owner in (user_id, *sources.owners))


def _scope_users(scope_user_id: str | list[str]) -> list[str]:
    return [scope_user_id] if isinstance(scope_user_id, str) else scope_user_id


def read_keys(rows: Sequence[dict[str, Any]]) -> dict[Any, tuple[Any, Any]]:
    """The owner and content of each recalled row. Take them before a selection provider runs,
    because a provider can edit a row in place."""
    return {row.get("id"): (row.get("userId"), row.get("content")) for row in rows}


def row_users(row: Mapping[str, Any], scope_user_id: str | list[str]) -> list[str]:
    """The users that *row* counts for. A row with no owner counts for every user of the recall
    scope."""
    return [row["userId"]] if row.get("userId") else _scope_users(scope_user_id)


def row_owners(rows: Sequence[dict[str, Any]], scope_user_id: str | list[str]) -> set[str]:
    """The owners of *rows*, as ``row_users`` counts them."""
    return {owner for row in rows for owner in row_users(row, scope_user_id)}


def pool_projects(scope_user_id: str | list[str], pool_project: str | None) -> tuple[str, ...]:
    """The project of the pool of a search over several users. The search keeps ids of rows of
    other members, also of rows that no block shows."""
    if isinstance(scope_user_id, str) or pool_project is None:
        return ()
    return (pool_project,)


def row_projects(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    """The projects of *rows*. A row with no project needs no record, because no switch turns it
    off."""
    return {project for row in rows if (project := row.get("project")) is not None}


def no_rows() -> RowSources:
    """The sources of an entry that holds no rows, such as a directive alone."""
    return RowSources((), erase_number(), projects=(), closed_to=())


def block_rows(
    *,
    delivered: Sequence[dict[str, Any]],
    read: Mapping[Any, tuple[Any, Any]],
    rendered_ids: Collection[Any],
    scope_user_id: str | list[str],
) -> Iterator[tuple[dict[str, Any], set[str]]]:
    """Each row that one recalled block shows, with the users that it counts for.

    A delivered row with no owner, or one that differs from what *read* holds for its id, counts
    for every user of the recall scope."""
    for row in delivered:
        row_id, owner = row.get("id"), row.get("userId")
        if row_id is not None and row_id not in rendered_ids:
            continue
        users = {owner} if owner else set()
        if not owner or read.get(row_id) != (owner, row.get("content")):
            users.update(_scope_users(scope_user_id))
        yield row, users


def block_sources(
    *,
    delivered: Sequence[dict[str, Any]],
    read: Mapping[Any, tuple[Any, Any]],
    rendered_ids: Collection[Any],
    scope_user_id: str | list[str],
) -> tuple[set[str], set[str]]:
    """The owners and the projects of the rows in one recalled block, as ``block_rows`` counts
    them."""
    shown = list(
        block_rows(
            delivered=delivered, read=read, rendered_ids=rendered_ids, scope_user_id=scope_user_id
        )
    )
    return {owner for _, users in shown for owner in users}, row_projects(row for row, _ in shown)


def admit_hop(
    rows: Sequence[dict[str, Any]],
    scope_user_id: str | list[str],
    *,
    since: int,
    sources: RowSources | None,
    shares: Collection[ShareRecord] = (),
) -> bool:
    """False when an erase of the caller or of an owner of *rows* ran after *since*. Else fill
    *sources* for the save of the hop."""
    owners = row_owners(rows, scope_user_id)
    if is_stale(_scope_users(scope_user_id)[0], RowSources(owners, since)):
        return False
    if sources is not None:
        sources.owners, sources.since, sources.shares = owners, since, shares
        sources.closed_to = closed_by(scope_user_id)
    return True


def current(held: SessionLedger | None, key: tuple[str, str], since: int) -> SessionLedger | None:
    """*held* while it is the stored ledger of *key*, or while no erase ran after *since*.

    A later erase cannot empty a ledger that already left the store."""
    return held if held is None or _number == since or STORE.get(key) is held else None


def _next_number() -> int:
    global _number, _erased_at
    _number += 1
    _erased_at = time.monotonic()
    return _number


def _empty(ledger: SessionLedger) -> None:
    """In place, because a request in flight can hold a reference to *ledger*."""
    ledger.entries.clear()
    ledger.seen_ids.clear()
    ledger.agent_starts.clear()
    ledger.eager_recall_done = False


def drop_owners(user_ids: Collection[str]) -> None:
    """Record an erase of *user_ids*. Drop each ledger that names one of them or has unknown
    owners."""
    global _floor
    users = set(user_ids)
    with LOCK:
        number = _next_number()
        for user_id in users:
            _erased[user_id] = number
            _erased.move_to_end(user_id)
        while len(_erased) > _MAX_ERASED_USERS:
            _floor = max(_floor, _erased.popitem(last=False)[1])
        for key, ledger in list(STORE.items()):
            if ledger.unknown_owners or key[0] in users or not users.isdisjoint(ledger.owners):
                del STORE[key]
                _empty(ledger)
                metrics.record_memory_ledger_outcome("reset")


def drop_all() -> None:
    """Drop every ledger and refuse every numbered write that started before now."""
    global _floor
    with LOCK:
        _floor = _next_number()
        _erased.clear()
        ledgers = list(STORE.values())
        STORE.clear()
        for ledger in ledgers:
            _empty(ledger)


def clear_erased(user_ids: Collection[str]) -> None:
    """The clear of one erase. It never raises, so that no erase result changes."""
    if not user_ids:
        return
    try:
        drop_owners(user_ids)
    except Exception as exc:  # noqa: BLE001 - the erase already ran, so drop more and not less
        logger.error(f"[memory] ledger clear failed, dropping all ledgers: {type(exc).__name__}")
        drop_all()


@contextlib.asynccontextmanager
async def erasing(
    *user_ids: str, unchanged: type[Exception] | tuple[()] = ()
) -> AsyncIterator[None]:
    """Clear the ledgers of *user_ids* when the block ends, also when it fails or is cancelled.
    Each commit of a memory session in the block also stores their erase marks.

    Enter it before the erase transaction, so that it ends after the commit. An *unchanged*
    error means a certain rollback, so it clears nothing."""
    clear = True
    try:
        with erase_marks.holding(user_ids):
            yield
    except unchanged:
        clear = False
        raise
    finally:
        if clear:
            clear_erased(user_ids)


def clear_on_commit(session: AsyncSession) -> set[str]:
    """For an erase that the caller of *session* commits. Add the erased user ids to the
    returned set. The outer commit stores their erase marks, and their ledgers clear after it."""
    sync_session = session.sync_session
    # A second call on one session is safe: the first listener that runs takes the pending ids.
    event.listen(sync_session, "before_commit", _before_commit)
    event.listen(sync_session, "after_commit", _after_commit)
    event.listen(sync_session, "after_transaction_end", _after_transaction_end)
    pending: set[str] = sync_session.info.setdefault(_PENDING_KEY, set())
    return pending


def _before_commit(session: Session) -> None:
    if not session.in_nested_transaction():
        session.info[_COMMITTING_KEY] = True
        erase_marks.write(session, session.info.get(_PENDING_KEY, ()))


def _after_commit(session: Session) -> None:
    # SQLAlchemy also reports the release of a savepoint here.
    if not session.in_nested_transaction():
        session.info.pop(_COMMITTING_KEY, None)
        clear_erased(session.info.pop(_PENDING_KEY, set()))


def _after_transaction_end(session: Session, transaction: SessionTransaction) -> None:
    if transaction.parent is not None:
        return
    pending = session.info.pop(_PENDING_KEY, set())
    # A commit that started and did not report its end has an unknown result.
    if session.info.pop(_COMMITTING_KEY, False):
        clear_erased(pending)


def reset_for_testing() -> None:
    global _number, _floor, _erased_at
    STORE.clear()
    _erased.clear()
    _number, _floor, _erased_at = 0, 0, None


__all__ = [
    "LOCK",
    "STORE",
    "FoundIds",
    "RowSources",
    "ShareRecord",
    "admit_hop",
    "block_rows",
    "block_sources",
    "clear_erased",
    "clear_on_commit",
    "current",
    "drop_all",
    "drop_owners",
    "erase_number",
    "erasing",
    "hop_start",
    "is_stale",
    "locked",
    "no_rows",
    "pool_projects",
    "read_keys",
    "reset_for_testing",
    "row_owners",
    "row_projects",
    "row_users",
]
