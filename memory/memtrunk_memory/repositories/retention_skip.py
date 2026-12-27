"""The captured turns that enrichment leaves with no memory row, because the retention sweep
deletes such a row again.

A captured turn can outlive its memory row, because it has its own retention window. Enrichment
then finds a turn with no row. The rule here follows the sweep (``ingestion/enrichment.py``), and
both selection legs, the backlog cursor and the backlog counts apply it.

A turn is skipped when it is old. With consolidation on, the sweep deletes a turn only after a
digest covers it. So an old turn is then skipped only when no digest reads it, or when a digest of
its user, session and project is as new as the turn. A digest does not read the text of a client
program (``content_filters.is_harness_user_turn``). The rule here matches the start of the text
and does not remove injected blocks first.

A retention hold (``MemoryExtension.retention_hold``) keeps rows that exist, and the rule reads only
turns with no row. So the rule runs with a registered hold. An extension whose hold can keep the new
row of a turn names that turn in ``retention_hold_turns``, and the rule does not skip it.

The rule skips nothing when it cannot be sure: with a window or a mode that the sweep refuses and
after a failure to build the rule. It also skips nothing inside ``no_sweep``.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from itertools import batched
from typing import Final

from sqlalchemy import ColumnElement, and_, case, func, or_, select, true
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased

from ..shared import extensions
from ..shared.access_mode import access_grace_cutoffs
from ..shared.models import (
    MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES,
    MEMORY_NON_PROMOTABLE_SESSION_KINDS,
    MemoryCaptureTurn,
    SessionMemory,
)
from ..shared.platform.logs import logger
from ..shared.request_literals import _HARNESS_TURN_LITERALS, _SIDE_REQUEST_LITERALS
from ..shared.runtime_config import MEMORY_RETENTION_DAYS_MAX, server_settings
from .enrichment_backlog import _ARCHIVED_TURN
from .session_memory import _SWEEPABLE
from .stored_places import in_scope, scope_of

# The read of the active days groups each row of a user.
_CACHE_SECONDS = 600
# Each scope takes bound parameters, and a statement has a limit of them. The turns of the scopes
# past this number stay enrichable.
_MAX_SCOPES = 5_000
_USERS_PER_STATEMENT: Final = 500
# No captured turn is older. A window that reaches back further skips none and needs no statement.
_EARLIEST_TURN: Final = datetime(1970, 1, 1, tzinfo=UTC)
_WHITE_SPACE: Final = " \t\n\r\x0b\x0c"
# The longest client text is far shorter. The bound keeps a long turn cheap to test.
_HEAD_CHARS: Final = 1024

_NO_SWEEP: ContextVar[bool] = ContextVar("memory_no_retention_sweep", default=False)

# (userId, window in days) -> (time of the read, project -> start of the oldest day of the window)
_scope_starts: dict[tuple[str, int], tuple[float, dict[str | None, str]]] = {}


def forget() -> None:
    """Drop the cached active days. A retention sweep changes what they are."""
    _scope_starts.clear()


@contextmanager
def no_sweep() -> Iterator[None]:
    """The work inside runs on a database that no retention sweep reads, so it skips no turn."""
    token = _NO_SWEEP.set(True)
    try:
        yield
    finally:
        _NO_SWEEP.reset(token)


async def deleted_by_retention(
    sm: async_sessionmaker[AsyncSession],
) -> ColumnElement[bool] | None:
    """The condition over ``MemoryCaptureTurn`` for a turn whose memory row the retention sweep
    deletes again, or None when no turn is one."""
    if _NO_SWEEP.get():
        return None
    try:
        return await _condition(sm)
    except Exception as exc:  # noqa: BLE001 - enrichment goes on with no rule
        kind = type(exc).__name__
        logger.warn(f"[MemoryEnrichment] retention rule not built, no turn skipped: {kind}")
        return None


async def _condition(sm: async_sessionmaker[AsyncSession]) -> ColumnElement[bool] | None:
    server = server_settings()
    days = server.get("memoryRetentionDays")
    if type(days) is not int or not 1 <= days <= MEMORY_RETENTION_DAYS_MAX:
        return None
    if datetime.now(UTC) - timedelta(days=days - 1) < _EARLIEST_TURN:
        return None
    if (mode := server.get("memoryRetentionMode")) is None:
        mode = "active-days"
    if mode not in ("active-days", "calendar-days"):
        return None
    if mode == "calendar-days":
        old: ColumnElement[bool] = MemoryCaptureTurn.ts < access_grace_cutoffs(days)[0]
    elif (before_window := await _before_active_days(sm, days)) is not None:
        old = before_window
    else:
        return None
    conditions = [
        MemoryCaptureTurn.role.in_(("user", "assistant")),
        MemoryCaptureTurn.retentionExempt.is_(False),
        old,
    ]
    if server.get("memoryConsolidationEnabled") is True:
        conditions.append(_no_digest_left())
    if (held_turns := extensions.get_retention_hold_turns()) is not None:
        # A NULL keeps the turn. The parentheses of coalesce keep a predicate that starts with NOT
        # whole, because SQL binds IS before NOT.
        conditions.append(func.coalesce(held_turns(), true()).is_(False))
    return and_(*conditions)


def _no_digest_left() -> ColumnElement[bool]:
    turn = MemoryCaptureTurn
    digest = aliased(SessionMemory)
    covered = (
        select(digest.id)
        .where(
            digest.userId == turn.userId,
            digest.sessionId == turn.sessionId,
            digest.role == "summary",
            digest.ts >= turn.ts,
            or_(turn.project.is_(None), digest.project == turn.project),
        )
        .exists()
    )
    return or_(
        turn.sessionId.is_(None),
        func.coalesce(turn.originClass, "").in_(MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES),
        func.coalesce(turn.sessionKind, "").in_(MEMORY_NON_PROMOTABLE_SESSION_KINDS),
        _client_text(),
        covered,
    )


def _client_text() -> ColumnElement[bool]:
    """A user turn that starts with the text of a client program. It equals a literal too when the
    literal ends in white space that the digest strips."""
    head = func.substr(MemoryCaptureTurn.content, 1, _HEAD_CHARS)
    text = func.rtrim(func.ltrim(head, _WHITE_SPACE), _WHITE_SPACE)
    literals = (*_SIDE_REQUEST_LITERALS, *_HARNESS_TURN_LITERALS)
    return and_(
        MemoryCaptureTurn.role == "user",
        or_(
            *(func.substr(text, 1, len(literal)) == literal for literal in literals),
            text.in_([literal.rstrip() for literal in literals]),
        ),
    )


async def _before_active_days(
    sm: async_sessionmaker[AsyncSession], days: int
) -> ColumnElement[bool] | None:
    """The condition for a turn that is older than the *days* newest active days of its scope. A
    turn of the last *days* calendar days is never one, so a read on ``ts`` comes first."""
    turn = MemoryCaptureTurn
    latest = datetime.now(UTC) - timedelta(days=days - 1)
    with_no_row = ~(
        select(SessionMemory.id).where(SessionMemory.sessionContentId == turn.id).exists()
    )
    statement = select(turn.userId).where(
        turn.ts < latest.strftime("%Y-%m-%dT00:00:00.000Z"),
        turn.retentionExempt.is_(False),
        with_no_row,
        ~_ARCHIVED_TURN,
    )
    async with sm() as session:
        user_ids = list(await session.scalars(statement.distinct()))
    now = time.monotonic()
    # A local copy, because a sweep can clear the cache during the read below.
    known = {
        user_id: cached[1]
        for user_id in user_ids
        if (cached := _scope_starts.get((user_id, days))) and now - cached[0] < _CACHE_SECONDS
    }
    if missing := [user_id for user_id in user_ids if user_id not in known]:
        for user_id, starts in (await _read_scope_starts(sm, missing, days)).items():
            _scope_starts[user_id, days] = now, starts
            known[user_id] = starts
    scopes = [
        (user_id, project, start)
        for user_id in user_ids
        for project, start in known[user_id].items()
    ]
    by_user: dict[str, list[tuple[ColumnElement[bool], str]]] = defaultdict(list)
    for user_id, project, start in scopes[:_MAX_SCOPES]:
        same = in_scope(turn, project)
        by_user[user_id].append((same, start))
    if not by_user:
        return None
    starts_of = [
        (turn.userId == user_id, case(*projects, else_="")) for user_id, projects in by_user.items()
    ]
    return turn.ts < case(*starts_of, else_="")


async def _read_scope_starts(
    sm: async_sessionmaker[AsyncSession], user_ids: Sequence[str], days: int
) -> dict[str, dict[str | None, str]]:
    """For each user, the start of the *days*-th newest active day of each project that has so many
    days. The days are those of ``activity_cutoffs``. A scope with exactly *days* of them counts,
    because the row of an older turn adds one more, and the sweep then deletes it."""
    day = func.substr(SessionMemory.ts, 1, 10)
    active: dict[tuple[str, str | None], list[str]] = defaultdict(list)
    async with sm() as session:
        for chunk in batched(user_ids, _USERS_PER_STATEMENT):
            scope = scope_of(SessionMemory)
            statement = (
                select(SessionMemory.userId, scope, day)
                .where(_SWEEPABLE, SessionMemory.userId.in_(chunk))
                .group_by(SessionMemory.userId, scope, day)
            )
            for user_id, project, used in await session.execute(statement):
                active[user_id, project].append(used)
    starts: dict[str, dict[str | None, str]] = {user_id: {} for user_id in user_ids}
    for (user_id, project), used_days in active.items():
        if len(used_days) >= days:
            oldest = sorted(used_days, reverse=True)[days - 1]
            starts[user_id][project] = oldest + "T00:00:00.000Z"
    return starts
