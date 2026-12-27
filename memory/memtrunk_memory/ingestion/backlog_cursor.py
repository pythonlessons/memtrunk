"""Where the backlog search of the enrichment worker starts, and what it leaves out.

A turn that never becomes a memory stays in the capture inbox, so a search of the whole inbox
reads it again on each tick. With ``memoryEnrichmentRescanMinutes`` above 0 the worker keeps a
cursor, a turn id in the memory of the process. No turn up to the cursor is enrichable, so the
search starts above it.

The cursor moves to the turn before the first enrichable one. It never passes a highest turn id
that the process saw at least ``SETTLE_SECONDS`` ago, because a transaction can commit a lower id
late. A turn that commits more than five minutes late can be behind the cursor. It then waits for
the next full search.

The cursor returns to 0 when the rescan time ends, when the rules of eligibility change and when a
selection query fails. A query that only moves the cursor can also fail. The cursor then stays. The
rules are the content floor, the inject rows of ``memory_principal_project``, the version of each
``memory_principal`` and ``memory_principal_org`` row, the records of a data copy, which can add
lower ids, and the retention settings that decide which old turns are skipped
(``repositories/retention_skip.py``). The versions show a switch that goes off and on again inside
one tick. The exclusion pairs follow from the inject rows, so the rules hold the rows and not the
pairs.

The pair scan cannot name the pair of a turn that commits after it. So each tick checks the switches
of the selected turns again, with the cursor on or off.

The cursor cannot see a turn that becomes enrichable again because its memory row or its archive
row was deleted, or because the ``retention_hold_turns`` of an extension starts to cover it. The
next rescan finds that turn.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Hashable
from dataclasses import dataclass
from typing import Any, Final

from sqlalchemy import ColumnElement
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.enrichment_backlog import (
    data_copy_records,
    first_enrichable_turn_id,
    highest_turn_id,
    org_versions,
    principal_versions,
)
from ..repositories.principals import get_inject_scopes_by_user
from ..repositories.retention_skip import deleted_by_retention
from ..shared.platform.logs import logger
from ..shared.project_scope import inject_state_for_project
from ..shared.runtime_config import get_settings, optional_int_setting, server_settings

SETTLE_SECONDS: Final = 300
_clock = time.monotonic


@dataclass(slots=True)
class _State:
    after_id: int = 0
    rules: Hashable = None
    searched_at: float = 0.0
    settled_id: int = 0
    seen_id: int = 0
    seen_at: float | None = None


_state = _State()


@dataclass(frozen=True, slots=True)
class Search:
    """The cursor of one tick: its start, the highest id that it may reach, the rules and the
    turns that retention skips."""

    after_id: int = 0
    upto_id: int = 0
    rules: Hashable = None
    min_content_chars: int = 0
    skip: ColumnElement[bool] | None = None


def effective_rescan_minutes() -> int:
    """Minutes between full searches of the inbox. 0 keeps no cursor."""
    return optional_int_setting(
        "memoryEnrichmentRescanMinutes",
        env_default=get_settings().memory_enrichment_rescan_minutes,
        lo=0,
        hi=1_440,
    )


def reset() -> None:
    """Forget everything, as the start of a process does."""
    global _state
    _state = _State()


def clear() -> None:
    """Make the next tick search the whole inbox."""
    _state.after_id, _state.rules = 0, None


async def _read_rules(sm: async_sessionmaker[AsyncSession], min_content_chars: int) -> Hashable:
    """Everything that can make an older turn enrichable, except a deleted memory or archive row."""
    async with sm() as session:
        scopes = await get_inject_scopes_by_user(session)
        copies = await data_copy_records(session)
        versions = await principal_versions(session), await org_versions(session)
    rows = frozenset((user, frozenset(on), frozenset(off)) for user, (on, off) in scopes.items())
    server = server_settings()
    names = ("memoryRetentionDays", "memoryRetentionMode", "memoryConsolidationEnabled")
    retention = tuple(server.get(name) for name in names)
    return min_content_chars, rows, copies, versions, retention


async def begin_search(sm: async_sessionmaker[AsyncSession], *, min_content_chars: int) -> Search:
    """The cursor for this tick. With the cursor off it reads no cursor rules and starts at 0."""
    skip = await deleted_by_retention(sm)
    if not (rescan_minutes := effective_rescan_minutes()):
        reset()
        return Search(skip=skip)
    rules = await _read_rules(sm, min_content_chars)
    async with sm() as session:
        top = await highest_turn_id(session)
    now = _clock()
    if _state.seen_at is None:
        _state.seen_id, _state.seen_at = top, now
    elif now - _state.seen_at >= SETTLE_SECONDS:
        _state.settled_id, _state.seen_id, _state.seen_at = _state.seen_id, top, now
    if rules != _state.rules or now - _state.searched_at >= rescan_minutes * 60:
        _state.after_id, _state.rules = 0, rules
    if not _state.after_id:
        _state.searched_at = now
    return Search(_state.after_id, _state.settled_id, rules, min_content_chars, skip)


async def advance(
    sm: async_sessionmaker[AsyncSession],
    search: Search,
    exclude_pairs: Collection[tuple[str, str]],
) -> int:
    """Move the cursor and return the turn id above which this tick searches.

    A change of the rules during the search keeps the start of this tick, because the exclusion
    pairs cover only the turns above it. A query that fails keeps the start too, and the cursor
    stays.
    """
    if search.upto_id <= search.after_id:
        return search.after_id
    try:
        first = await first_enrichable_turn_id(
            sm,
            after_id=search.after_id,
            upto_id=search.upto_id,
            exclude_pairs=exclude_pairs,
            min_content_chars=search.min_content_chars,
            skip=search.skip,
        )
        rules = await _read_rules(sm, search.min_content_chars)
    except Exception as exc:  # noqa: BLE001 — the tick does not need the new cursor
        cause = getattr(exc, "orig", None) or exc
        logger.warn(f"[MemoryEnrichment] cursor query failed: {type(cause).__name__}: {cause}")
        return search.after_id
    if rules != search.rules:
        clear()
        return search.after_id
    after_id = search.upto_id if first is None else first - 1
    if _state.rules == search.rules:
        _state.after_id = after_id
    return after_id


async def drop_switched_off(
    sm: async_sessionmaker[AsyncSession], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """*rows* without the turns of a project that is off now.

    A turn can commit after the pair scan. The scan did not name its pair when the pair has no
    other waiting turn, or when those turns are behind the cursor. An error propagates, and the
    caller then selects nothing.
    """
    if not rows:
        return rows
    async with sm() as session:
        scopes = await get_inject_scopes_by_user(session)
    return [
        row
        for row in rows
        if row["project"] is None
        or inject_state_for_project(row["project"], *scopes.get(row["userId"], (set(), set())))
    ]


async def _cascade_disabled_pairs(
    sm: async_sessionmaker[AsyncSession],
    *,
    min_content_chars: int = 0,
    after_id: int = 0,
    captured_since: str | None = None,
) -> set[tuple[str, str]]:
    """The (userId, project) pairs in the unenriched backlog whose inject state resolves OFF
    through the ancestor cascade — the enrichment exclusions ``get_unenriched``'s
    exact-key anti-join cannot see, because a descendant of a disabled root has no row of
    its own.

    Resolved HERE rather than in the repository because the repository
    cannot express the cascade. One query per tick at most, and none at all in the common case:
    with no explicit-OFF key anywhere, nothing can resolve off (the root default is ON), so the
    backlog scan is skipped entirely. With one, the scan reads only the backlog of the users
    that own an explicit-OFF key, and only turns of at least *min_content_chars* (the floor the
    selection applies, so a turn it cannot select needs no exclusion). With a backlog cursor
    (*after_id* above 0) the scan reads the turns above it and the turns from *captured_since* on,
    which are all the turns that the tick can select.

    Fails CLOSED: an error propagates. A dropped exclusion would enrich the turns of a project the
    user switched off. The caller holds back the enrichment of the tick instead. A failure that
    repeats shows as a selection stall.
    """
    from ..repositories.session_memory import get_unenriched_project_pairs  # noqa: PLC0415

    async with sm() as session:
        scopes = await get_inject_scopes_by_user(session)
    if not (off_users := {user_id for user_id, (_on, off) in scopes.items() if off}):
        return set()
    return {
        (user_id, project)
        for user_id, project in await get_unenriched_project_pairs(
            sm,
            user_ids=off_users,
            min_content_chars=min_content_chars,
            after_id=after_id,
            captured_since=captured_since,
        )
        if not inject_state_for_project(project, *scopes[user_id])
    }
