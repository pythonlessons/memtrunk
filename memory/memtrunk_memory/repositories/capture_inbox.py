"""Memory's capture inbox: every captured conversation turn memory reads, and its deletions.

``insert_turns`` is idempotent on ``(userId, captureKey)``, so a retried push, a re-import, or a
second replica pushing the same turn is a no-op and never an error. ``delete_old`` is the inbox's
own age retention, independent of the gateway's ``session_content`` window; it never removes a
``retentionExempt`` turn.

``drop_cross_path_twins`` keeps one turn from being stored twice when two live paths capture it.
The proxy path keys a turn ``rt:<hash>`` and the hook path keys it ``imp:<id>``, so the unique key
cannot see that both rows hold one turn. A turn is a twin of a stored row of the other path when
the user, the session and the role match, the content matches after whitespace folding, and the
timestamps are at most ``CROSS_PATH_WINDOW_SECONDS`` apart. The first arrival stays and the second
is dropped before the insert. No stored row is ever changed. A missed match leaves a duplicate,
and a failed check stores the turn as before. The check does not run inside ``insert_turns``, so
an import and a backfill keep their keys as they are. The read loads the content of up to 200 rows per user, session and role. Accepted trade-off: when one path missed the
second copy, one user who says the same sentence twice in one session within 120 seconds can lose
that second copy.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, cast

from sqlalchemy import CursorResult, Row, and_, delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.capture import CaptureTurn
from ..shared.models import MemoryCaptureTurn
from ..shared.platform.logs import logger
from .erased_turns import keep_places
from .stored_places import has_read_row, taken_with

LIVE_KEY_PREFIX = "rt:"
CROSS_PATH_WINDOW_SECONDS = 120
CANDIDATE_ROWS = 200
_WHITESPACE = re.compile(r"\s+")


def _row(turn: CaptureTurn) -> dict[str, Any]:
    return {
        "captureKey": turn.capture_key,
        "ts": turn.ts,
        "userId": turn.user_id,
        "project": turn.project,
        "sessionId": turn.session_id,
        "agentId": turn.agent_id,
        "role": turn.role,
        "content": turn.content,
        "toolUses": turn.tool_uses,
        "sessionKind": turn.session_kind,
        "originClass": turn.origin_class,
        "correlationId": turn.correlation_id,
        "retentionExempt": turn.retention_exempt,
    }


async def insert_turns(session: AsyncSession, turns: Sequence[CaptureTurn]) -> int:
    """Append the turns whose ``(userId, captureKey)`` the inbox does not hold; return how many
    were inserted. Caller commits."""
    if not turns:
        return 0
    insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
    statement = (
        insert(MemoryCaptureTurn)
        .values([_row(turn) for turn in turns])
        .on_conflict_do_nothing(index_elements=["userId", "captureKey"])
    )
    return cast(CursorResult[Any], await session.execute(statement)).rowcount or 0


def _folded(content: str) -> str:
    return _WHITESPACE.sub(" ", content.strip())


def _moment(ts: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


async def _recent_rows(
    session: AsyncSession, user_id: str, session_id: str, role: str
) -> Sequence[Row[tuple[str, str, str]]]:
    """The newest ``CANDIDATE_ROWS`` rows of one role in one session, as ``(captureKey, ts, content)``."""
    statement = (
        select(MemoryCaptureTurn.captureKey, MemoryCaptureTurn.ts, MemoryCaptureTurn.content)
        .where(
            MemoryCaptureTurn.userId == user_id,
            MemoryCaptureTurn.sessionId == session_id,
            MemoryCaptureTurn.role == role,
        )
        .order_by(MemoryCaptureTurn.ts.desc())
        .limit(CANDIDATE_ROWS)
    )
    return (await session.execute(statement)).all()


async def _twin_positions(
    session: AsyncSession,
    groups: dict[tuple[str, str, str], list[int]],
    turns: Sequence[CaptureTurn],
    *,
    live: bool,
    window_seconds: float,
) -> set[int]:
    if session.bind.dialect.name == "postgresql":
        for user_id, session_id in sorted({(user, sid) for user, sid, _ in groups}):
            await session.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
                {"key": f"{user_id}:{session_id}"},
            )
    twins: set[int] = set()
    for (user_id, session_id, role), positions in groups.items():
        held = [
            (stamp, _folded(content))
            for key, ts, content in await _recent_rows(session, user_id, session_id, role)
            if key.startswith(LIVE_KEY_PREFIX) != live and (stamp := _moment(ts)) is not None
        ]
        for position in positions:
            if (moment := _moment(turns[position].ts)) is None:
                continue
            folded = _folded(turns[position].content)
            if any(
                held_content == folded and abs((moment - stamp).total_seconds()) <= window_seconds
                for stamp, held_content in held
            ):
                twins.add(position)
    return twins


async def drop_cross_path_twins(
    session: AsyncSession,
    turns: Sequence[CaptureTurn],
    *,
    live: bool,
    window_seconds: float = CROSS_PATH_WINDOW_SECONDS,
) -> list[CaptureTurn]:
    """*turns* without those already held by the other live path; the caller inserts the rest.

    ``live=True`` checks the ``rt:`` turns of *turns* against stored rows of any other key family.
    ``live=False`` checks every other turn against stored ``rt:`` rows. A turn without a session
    id, or with a timestamp that does not parse, is never a twin. On PostgreSQL an advisory lock on
    the session serializes two writers until the caller's transaction ends. A failed check logs a
    warning and returns every turn, so a missed match costs a duplicate and never a turn.
    """
    groups: dict[tuple[str, str, str], list[int]] = {}
    for position, turn in enumerate(turns):
        if turn.capture_key.startswith(LIVE_KEY_PREFIX) == live and turn.session_id:
            groups.setdefault((turn.user_id, turn.session_id, turn.role), []).append(position)
    if not groups:
        return list(turns)
    try:
        async with session.begin_nested():
            twins = await _twin_positions(
                session, groups, turns, live=live, window_seconds=window_seconds
            )
    except Exception as exc:  # noqa: BLE001 - fail-open: a missed match is a duplicate, never a lost turn
        logger.warn(f"[Capture] cross-path twin check failed: {type(exc).__name__}")
        return list(turns)
    if twins:
        users = ",".join(sorted({turns[position].user_id for position in twins}))
        sessions = ",".join(sorted({str(turns[position].session_id) for position in twins}))
        logger.info(
            f"[Capture] dropped {len(twins)} cross-path twin turns user_id={users} session_id={sessions}"
        )
    return [turn for position, turn in enumerate(turns) if position not in twins]


async def recently_active_sessions(
    sm: async_sessionmaker[AsyncSession], *, cutoff_iso: str
) -> list[str]:
    """Distinct session ids with a captured turn at or after *cutoff_iso*: the jobs process's only
    cross-process view of who is talking right now (``ts >= :cutoff`` rides ``ix_memory_capture_turn_ts``).
    NULL session ids name no session and are dropped."""
    stmt = (
        select(MemoryCaptureTurn.sessionId)
        .where(MemoryCaptureTurn.ts >= cutoff_iso, MemoryCaptureTurn.sessionId.is_not(None))
        .distinct()
    )
    async with sm() as session:
        return cast(list[str], list((await session.scalars(stmt)).all()))


async def delete_old(session: AsyncSession, cutoff_iso: str, *, limit: int) -> int:
    """Delete up to *limit* turns captured before *cutoff_iso*, never a ``retentionExempt`` one;
    return the rowcount. Caller commits.

    Before the delete, it stores the place of each waiting turn that a doomed turn places
    (``erased_turns.keep_places``). The turns of a user whose erase runs stay. A failed statement
    raises, and the caller then commits nothing."""
    clause = and_(MemoryCaptureTurn.ts < cutoff_iso, MemoryCaptureTurn.retentionExempt.is_(False))
    ids, clause = await keep_places(session, clause, limit, model=MemoryCaptureTurn)
    if not ids:
        return 0
    result = await session.execute(
        delete(MemoryCaptureTurn).where(MemoryCaptureTurn.id.in_(ids), clause)
    )
    return cast(CursorResult[Any], result).rowcount or 0


async def delete_by_project(session: AsyncSession, *, user_id: str, project: str) -> int:
    """Hard-delete this user's own inbox turns for one project; return the rowcount. Caller commits.
    A waiting turn whose stored place is the project goes too."""
    taken = taken_with(MemoryCaptureTurn, project, ~has_read_row())
    result = await session.execute(
        delete(MemoryCaptureTurn).where(MemoryCaptureTurn.userId == user_id, taken)
    )
    return cast(CursorResult[Any], result).rowcount or 0


async def delete_null_project(session: AsyncSession, *, user_id: str) -> int:
    """Hard-delete this user's own inbox turns that have NO project; return the rowcount. Caller commits."""
    result = await session.execute(
        delete(MemoryCaptureTurn).where(
            MemoryCaptureTurn.userId == user_id, MemoryCaptureTurn.project.is_(None)
        )
    )
    return cast(CursorResult[Any], result).rowcount or 0
