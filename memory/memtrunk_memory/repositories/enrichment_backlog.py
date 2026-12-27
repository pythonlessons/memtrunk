"""Which captured turns the enrichment worker can still enrich, and the queries that select them.

``session_memory`` re-exports these names, so callers and tests import them from there.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any, cast

from sqlalchemy import ColumnElement, SQLColumnExpression, and_, case, func, literal, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import aliased, defer
from sqlalchemy.sql.expression import FunctionElement
from sqlalchemy.types import Integer

from ..shared.models import (
    MemoryCaptureTurn,
    MemoryDataMigration,
    MemoryPrincipal,
    MemoryPrincipalOrg,
    MemoryPrincipalProject,
    SessionMemory,
    SessionMemoryArchive,
)
from ..shared.runtime_config import get_settings
from .principals import hard_off_exists


class _ByteLength(FunctionElement[int]):
    """The byte length of a text value. PostgreSQL ``octet_length`` reads the stored size without
    detoasting. SQLite lacks ``octet_length`` before 3.43, so it measures the BLOB cast."""

    type = Integer()
    inherit_cache = True


@compiles(_ByteLength)
def _compile_byte_length(element: _ByteLength, compiler: Any, **kw: Any) -> str:
    return f"octet_length({compiler.process(element.clauses, **kw)})"


@compiles(_ByteLength, "sqlite")
def _compile_byte_length_sqlite(element: _ByteLength, compiler: Any, **kw: Any) -> str:
    return f"length(CAST({compiler.process(element.clauses, **kw)} AS BLOB))"


def _content_floor(min_content_chars: int) -> ColumnElement[bool]:
    """``length(content) >= min_content_chars`` for a capture turn, without detoasting a long one.

    PostgreSQL ``length()`` detoasts the whole value, and ``octet_length()`` does not. UTF-8 takes
    at most 4 bytes for a character, so a value of ``4 * N`` bytes or more holds N characters or
    more. Only a shorter value needs ``length()``. One CASE keeps the row estimate of a plain
    filter, which an OR would not.
    """
    content = MemoryCaptureTurn.content
    long_by_bytes = _ByteLength(content) >= 4 * min_content_chars
    return case((long_by_bytes, min_content_chars), else_=func.length(content)) >= min_content_chars


def _id_above(after_id: int) -> ColumnElement[bool]:
    """``id > after_id`` with the id in the SQL text.

    PostgreSQL can reuse a generic plan for a statement. That plan guesses that a third of the
    inbox is above an unknown id, and it can then read the whole memory table for one new turn. A
    literal stops that.
    """
    return MemoryCaptureTurn.id > literal(after_id, literal_execute=True)


async def highest_turn_id(session: AsyncSession) -> int:
    """The highest turn id that a reader can see now, or 0 for an empty inbox."""
    return await session.scalar(select(func.max(MemoryCaptureTurn.id))) or 0


async def data_copy_records(session: AsyncSession) -> tuple[tuple[str, str], ...]:
    """``(source, verifiedAt)`` of each data copy into this database. A copy keeps the ids of its
    source, so it can add turns below the highest id."""
    stmt = select(MemoryDataMigration.sourceFingerprint, MemoryDataMigration.verifiedAt).order_by(
        MemoryDataMigration.sourceFingerprint
    )
    return tuple((row[0], row[1]) for row in (await session.execute(stmt)).all())


async def principal_versions(session: AsyncSession) -> tuple[tuple[str, int], ...]:
    """``(userId, version)`` of each mirrored user. The version rises with each change of the
    mirror, so a switch that goes off and on again still shows."""
    stmt = select(MemoryPrincipal.userId, MemoryPrincipal.version).order_by(MemoryPrincipal.userId)
    return tuple((row[0], row[1]) for row in (await session.execute(stmt)).all())


async def org_versions(session: AsyncSession) -> tuple[tuple[str, int], ...]:
    """``(orgId, version)`` of each mirrored org. An org switch changes only the org row, so
    ``principal_versions`` does not show it."""
    stmt = select(MemoryPrincipalOrg.orgId, MemoryPrincipalOrg.version).order_by(
        MemoryPrincipalOrg.orgId
    )
    return tuple((row[0], row[1]) for row in (await session.execute(stmt)).all())


def owner_memory_conditions(user_id: SQLColumnExpression[str]) -> list[ColumnElement[bool]]:
    """The conditions that leave out a row when the memory of its user *user_id* is off, by the
    terms of ``hard_off_exists``. A Deep memory forbid does not count. With auth off the list is
    empty, as for the decay scan."""
    return [~hard_off_exists(user_id)] if get_settings().auth_enabled else []


async def off_user_ids(session: AsyncSession, user_ids: Collection[str]) -> set[str]:
    """Which of *user_ids* have memory off now, by the terms of ``hard_off_exists``. It does not
    read the auth setting, so the caller skips it with auth off."""
    user = aliased(MemoryPrincipal)  # The subquery reads this table, so the outer one needs a name.
    stmt = select(user.userId).where(user.userId.in_(user_ids), hard_off_exists(user.userId))
    return set(await session.scalars(stmt))


async def first_enrichable_turn_id(
    sm: async_sessionmaker[AsyncSession],
    *,
    after_id: int,
    upto_id: int,
    exclude_pairs: Collection[tuple[str, str]] | None = None,
    min_content_chars: int = 0,
    skip: ColumnElement[bool] | None = None,
) -> int | None:
    """The lowest id in ``(after_id, upto_id]`` that :func:`get_unenriched` can select.

    The id order lets the primary key stop at the first hit.
    """
    stmt = (
        select(MemoryCaptureTurn.id)
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(
            _id_above(after_id),
            MemoryCaptureTurn.id <= literal(upto_id, literal_execute=True),
            *_unenriched_conditions(exclude_pairs, min_content_chars, skip),
        )
        .order_by(MemoryCaptureTurn.id.asc())
        .limit(1)
    )
    async with sm() as session:
        return await session.scalar(stmt)


async def get_unenriched_project_pairs(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_ids: Collection[str] | None = None,
    min_content_chars: int = 0,
    after_id: int = 0,
    captured_since: str | None = None,
) -> list[tuple[str, str]]:
    """Distinct (userId, project) pairs present in the unenriched backlog.

    Exists for a caller that must resolve a per-project policy this layer cannot express —
    the inject tri-state's nearest-explicit-ancestor cascade, whose owner is outside
    this repository layer and which this layer may never import. The caller resolves these
    keys and hands the effectively-off ones back to ``get_unenriched`` as *exclude_pairs*.
    NULL projects are dropped: a global row belongs to no project and is never disable-able.

    *user_ids* restricts the scan to those owners (None: every owner). The caller passes the
    owners that can resolve a project OFF at all, so the scan does not read the backlog of the
    others. *min_content_chars* applies the length floor of :func:`_unenriched_conditions`
    (0 = disabled). A turn under it can never enrich, so a pair that holds only such turns needs
    no exclusion, and reading those turns is what makes the scan slow on a session with many
    short turns. Both narrowings keep the scan complete for the pairs the selection can reach.
    With *after_id* at 0 the scan has no capture-time cutoff. With a backlog cursor it reads the
    turns above *after_id*, which the backlog leg selects from, and the turns from
    *captured_since* on, which the priority lane selects from. So the scan always covers a
    superset of the rows of both legs, and that superset makes the exclusions complete.
    """
    if user_ids is not None and not user_ids:
        return []
    stmt = (
        select(MemoryCaptureTurn.userId, MemoryCaptureTurn.project)
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(SessionMemory.id.is_(None), ~_ARCHIVED_TURN, MemoryCaptureTurn.project.is_not(None))
        .distinct()
    )
    if user_ids is not None:
        stmt = stmt.where(MemoryCaptureTurn.userId.in_(user_ids))
    if min_content_chars > 0:
        stmt = stmt.where(_content_floor(min_content_chars))
    if after_id:
        reach = _id_above(after_id)
        if captured_since is not None:
            since = literal(captured_since, literal_execute=True)
            reach = or_(reach, MemoryCaptureTurn.ts >= since)
        stmt = stmt.where(reach)
    async with sm() as session:
        return [(row[0], cast(str, row[1])) for row in (await session.execute(stmt)).all()]


# A capture turn whose memory the retention sweep archived. The turn outlives the memory (the
# capture window is its own), and enrichment asks only "is there a live memory row for this turn".
# Without this clause the turn would enrich into a second live row, and the next sweep would
# archive and delete that row again, once per capture window.
_ARCHIVED_TURN = (
    select(SessionMemoryArchive.id)
    .where(SessionMemoryArchive.sessionContentId == MemoryCaptureTurn.id)
    .exists()
)


def _unenriched_conditions(
    exclude_pairs: Collection[tuple[str, str]] | None,
    min_content_chars: int = 0,
    skip: ColumnElement[bool] | None = None,
) -> list[ColumnElement[bool]]:
    """The enrichment-eligibility predicate shared by both selection legs.

    It is the anti-join on "has no ``SessionMemory`` row yet", which the caller's ``FROM`` must
    supply, plus every rule of :func:`_enrichable_turn_conditions`.
    """
    return [
        SessionMemory.id.is_(None),
        *_enrichable_turn_conditions(exclude_pairs, min_content_chars, skip),
    ]


def _enrichable_turn_conditions(
    exclude_pairs: Collection[tuple[str, str]] | None,
    min_content_chars: int = 0,
    skip: ColumnElement[bool] | None = None,
) -> list[ColumnElement[bool]]:
    """The eligibility rules of a capture turn, without the "has no memory row yet" rule.

    A caller that only counts turns states that rule itself, as a ``NOT EXISTS`` over the turn id.
    A turn of a user whose memory is off is not enrichable (``owner_memory_conditions``).

    Extracted so the priority lane cannot drift from the FIFO backlog on WHICH rows are
    enrichable: a lane that skipped either opt-out filter would enrich exactly the rows a
    user disabled memory for, and would do it on the fast path. The two legs differ only in
    ORDERING and in the live-session restriction — never in eligibility. Callers keep their
    own FROM/join, so the emitted SQL of ``get_unenriched`` is unchanged by the extraction.

    *min_content_chars* (0 = disabled) drops turns too short to ever become
    a usable memory. It is a PARAMETER rather than a constant read here because the floor is
    memory-domain policy and this repository layer may import only ``shared`` — same
    arrangement as *exclude_pairs*, which the caller likewise resolves and hands down.
    *skip* is the condition of ``retention_skip.deleted_by_retention``, and a turn that meets it
    is not enrichable.
    Filtering in the QUERY is load-bearing, not a style choice: eligibility is an anti-join
    on "has no SessionMemory row yet", so a worker-side skip would leave every short row unenriched
    forever, re-selected on every tick and permanently occupying the batch limit — the same
    starvation the per-project opt-out is query-level to avoid.
    """
    disabled_project = (
        select(MemoryPrincipalProject.userId)
        .where(
            MemoryPrincipalProject.userId == MemoryCaptureTurn.userId,
            MemoryPrincipalProject.project == MemoryCaptureTurn.project,
            MemoryPrincipalProject.injectDisabled.is_(True),
        )
        .exists()
    )
    conditions: list[ColumnElement[bool]] = [~_ARCHIVED_TURN, ~disabled_project]
    conditions += owner_memory_conditions(MemoryCaptureTurn.userId)
    if skip is not None:
        conditions.append(~skip)
    if min_content_chars > 0:
        conditions.append(_content_floor(min_content_chars))
    if exclude_pairs:
        conditions.append(
            or_(
                MemoryCaptureTurn.project.is_(None),
                ~or_(
                    *(
                        and_(MemoryCaptureTurn.userId == user, MemoryCaptureTurn.project == project)
                        for user, project in exclude_pairs
                    )
                ),
            )
        )
    return conditions


async def get_unenriched(
    sm: async_sessionmaker[AsyncSession],
    *,
    limit: int = 100,
    exclude_pairs: Collection[tuple[str, str]] | None = None,
    min_content_chars: int = 0,
    after_id: int = 0,
    skip: ColumnElement[bool] | None = None,
) -> list[dict[str, Any]]:
    """Oldest-first page of MemoryCaptureTurn rows with no matching SessionMemory yet,
    excluding rows whose (userId, project) the user has disabled memory for,
    rows of a user whose memory is off and rows shorter than *min_content_chars* (0 = disabled).

    Anti-join via LEFT OUTER JOIN ... WHERE NULL for the enrichment cursor, plus two
    per-project opt-out filters (see :func:`_unenriched_conditions`) — all portable across
    sqlite/postgresql. Excluding at the query level (not a per-row skip in the worker) keeps
    disabled rows from permanently occupying the batch limit and starving newer rows.

    This is the enrichment worker's BACKLOG leg, and its plan is load-bearing: a plain
    ordered anti-join whose ``LIMIT`` short-circuits on ``ts``. The priority lane
    is a SEPARATE query (:func:`get_unenriched_for_sessions`) unioned in Python for
    exactly that reason — folding liveness in as a computed-boolean ``ORDER BY`` term would
    give the sort an unindexable leading key, materialise the whole candidate set, and run
    the memory pool's statement_timeout out on a path whose failure handler returns 0.

    *after_id* above 0 is the backlog cursor. No turn up to it is enrichable.

    Returns id, ts, userId, sessionId, role, content, project, originClass, sessionKind, agentId —
    everything the enrichment pipeline needs to embed + concept-tag, plus the capture-time
    provenance pair and the agent id it copies onto the memory row.
    """
    stmt = (
        select(MemoryCaptureTurn)
        # ``stored_places.carry_places`` reads the place after the insert.
        .options(defer(MemoryCaptureTurn.placedProject))
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(*_unenriched_conditions(exclude_pairs, min_content_chars, skip))
        .order_by(MemoryCaptureTurn.ts.asc(), MemoryCaptureTurn.id.asc())
        .limit(limit)
    )
    if after_id:
        stmt = stmt.where(_id_above(after_id))
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    return [
        {
            "id": r.id,
            "ts": r.ts,
            "userId": r.userId,
            "sessionId": r.sessionId,
            "role": r.role,
            "content": r.content,
            "project": r.project,
            "originClass": r.originClass,
            "sessionKind": r.sessionKind,
            "agentId": r.agentId,
        }
        for r in rows
    ]


async def get_unenriched_for_sessions(
    sm: async_sessionmaker[AsyncSession],
    *,
    session_ids: Sequence[str],
    limit: int,
    exclude_pairs: Collection[tuple[str, str]] | None = None,
    min_content_chars: int = 0,
    captured_since: str | None = None,
    skip: ColumnElement[bool] | None = None,
) -> list[dict[str, Any]]:
    """The enrichment worker's PRIORITY lane: up to *limit* unenriched rows
    belonging to the currently-live *session_ids*, interleaved round-robin across them.

    Same eligibility predicate as :func:`get_unenriched` (shared, see
    :func:`_unenriched_conditions`) plus ``sessionId IN :session_ids``, which is what makes
    this cheap — the restriction is served by ``ix_memory_capture_turn_sessionId`` over a
    handful of ids, instead of ranking the whole unenriched backlog.

    FAIRNESS is expressed entirely in the RANKING key, never as a skip predicate — the
    lesson carried over from consolidation_jobs._CANDIDATE_CTE (whose shape this
    mirrors: ``ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...)``, then ``ORDER BY rn``,
    then ``LIMIT``, with no ``rn <=`` filter). Round 1 takes every live session's oldest
    pending row before any session's second row, so one hot session cannot monopolise the
    lane, and a session with less work simply leaves its slots to the others rather than
    holding a reserved share. There is deliberately NO cross-tick "served last tick" state:
    that is the WHERE-clause skip that lesson removed, and here it would be worse still —
    enrichment consumes its rows permanently, so a skipped session's rows would sit out a
    tick for nothing.

    *captured_since* (an ISO ``ts`` string, None = unbounded) adds ``ts >= captured_since``.
    A live session keeps old turns that never enrich, and without the bound each tick would
    read them again. They stay reachable through the backlog leg. The cascade pair scan needs
    no matching bound, because it reads the whole backlog of every user with an OFF key.

    Returns the same ten fields as :func:`get_unenriched`, so the two legs union directly.
    """
    if not session_ids or limit <= 0:
        return []
    session_conditions: list[ColumnElement[bool]] = [MemoryCaptureTurn.sessionId.in_(session_ids)]
    if captured_since is not None:
        session_conditions.append(MemoryCaptureTurn.ts >= captured_since)
    ranked = (
        select(
            MemoryCaptureTurn.id,
            MemoryCaptureTurn.ts,
            MemoryCaptureTurn.userId,
            MemoryCaptureTurn.sessionId,
            MemoryCaptureTurn.role,
            MemoryCaptureTurn.content,
            MemoryCaptureTurn.project,
            MemoryCaptureTurn.originClass,
            MemoryCaptureTurn.sessionKind,
            MemoryCaptureTurn.agentId,
            func.row_number()
            .over(
                partition_by=MemoryCaptureTurn.sessionId,
                order_by=(MemoryCaptureTurn.ts.asc(), MemoryCaptureTurn.id.asc()),
            )
            .label("rn"),
        )
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(*session_conditions, *_unenriched_conditions(exclude_pairs, min_content_chars, skip))
        .subquery()
    )
    stmt = (
        select(*(column for column in ranked.c if column.key != "rn"))
        .order_by(ranked.c.rn.asc(), ranked.c.ts.asc(), ranked.c.id.asc())
        .limit(limit)
    )
    async with sm() as session:
        return [dict(row) for row in (await session.execute(stmt)).mappings()]
