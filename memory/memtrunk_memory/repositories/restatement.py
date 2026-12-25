"""Restatements: what another session said about a stored fact.

A session is the unit (userId, project, sessionId), because an erase is exact to the project. A
stored fact takes a source of its own session only. A claim of another session that restates it
becomes a row of its own in the tier ``restated``, closed behind the fact. No search, sweep or
decay reads that tier.

Each delete of a fact calls ``hand_over`` first, in the same transaction, so a restatement takes
the place of the fact. A SQLite file with no table rebuild yet (shared/platform/sqlite_ids.py) can
give a deleted id to a new row, and an erase can commit during a model call. So a writer checks the identity of each row that it folded into or retired before it
commits (``require_targets``). It stores nothing when one is gone. The model calls run before the
write transaction. So a fold reads its row again, and a retirement closes a latest row only
(``retire_latest``).

Lock order: a transaction that writes restatements and facts writes the restatements first. A fold
writes its restatement before its fact, and a sweep moves the restatements of its losers before it
writes a fact. A batch with several folds takes its pairs one by one, so two pairs can still meet
in the other order, as two folds of two facts can.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from itertools import batched
from typing import Any, Final

from sqlalchemy import (
    JSON,
    BigInteger,
    Select,
    String,
    case,
    cast,
    delete,
    func,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased

from ..shared.models import (
    MEMORY_RESTATED_TIER,
    MemoryConcept,
    SessionMemory,
    SessionMemoryChunk,
)
from ..shared.platform.clock import now_iso
from .erase_guard import _IDENTITY, SourceErasedError, require_sources
from .session_memory import (
    _project_exact,
    insert_memories,
    not_subagent_hidden,
    reinforce_fact,
)

_TARGETS: Final = "fold_targets"
_ID_CHUNK: Final = 500  # asyncpg limits the bind parameters of one statement
_ID_END: Final = 2**31  # the id column holds 32 bits
_SESSION_FACTS: Final = 500  # the newest facts of one session that a prompt can choose from

Unit = tuple[str | None, str]


async def stored_rows(
    session: AsyncSession, user_id: str, ids: Collection[int], *, with_hidden: bool = False
) -> dict[int, dict[str, Any]]:
    """The identity, the sources, the confidence and the importance of each row of *ids* that
    *user_id* owns, by id. A row with the hidden subagent marker is left out unless
    *with_hidden*. A retirement can give a fact that marker, and that does not remove it."""
    names = (*_IDENTITY, "sourceIds", "confidence", "importance")
    columns = [getattr(SessionMemory, name) for name in names]
    found: dict[int, dict[str, Any]] = {}
    for chunk in batched(ids, _ID_CHUNK):
        statement = select(SessionMemory.id, *columns).where(
            SessionMemory.userId == user_id, SessionMemory.id.in_(chunk)
        )
        if not with_hidden:
            statement = statement.where(not_subagent_hidden(user_id))
        found.update({row.id: dict(row._mapping) for row in await session.execute(statement)})
    return found


def _source_ids(row: Mapping[str, Any]) -> list[int | None]:
    """The sources of *row*. None stands for a value that cannot name a row."""
    match row["sourceIds"]:
        case None:
            return []
        case list(values):
            return [v if type(v) is int and 0 < v < _ID_END else None for v in values]
        case _:
            return [None]


def _unit(row: Mapping[str, Any] | None) -> Unit | None:
    return (row["project"], row["sessionId"]) if row and row["sessionId"] else None


async def _units(
    session: AsyncSession, user_id: str, rows: Sequence[Mapping[str, Any]]
) -> list[Unit | None]:
    """The one session that each of *rows* comes from. None when a row has no known session or
    more than one. A source that is missing, or that has no session, is an unknown one."""
    wanted = {source for row in rows for source in _source_ids(row) if source is not None}
    sources = await stored_rows(session, user_id, wanted)
    units = []
    for row in rows:
        found = {None if i is None else _unit(sources.get(i)) for i in _source_ids(row)}
        if row["sessionId"]:
            found.add(_unit(row))
        units.append(found.pop() if len(found) == 1 else None)
    return units


async def facts_of_session(
    session: AsyncSession, user_id: str, project: str | None, session_id: str
) -> list[int]:
    """The ids of the latest facts and procedures of *user_id* that come from the session
    (*project*, *session_id*) alone. Each source of such a fact is in that session. A fact with no
    source counts by its own session."""
    member = aliased(SessionMemory)
    of_session = (member.userId == user_id, member.sessionId == session_id)
    sources: Any = SessionMemory.sourceIds
    if session.get_bind().dialect.name == "postgresql":
        array = case((func.json_typeof(sources) == "array", sources), else_=cast([], JSON))
        elements = func.json_array_elements(array).table_valued("value")
        written = cast(elements.c.value, String)
        # Integers are compared, so the primary key stays in the plan. A cast of member.id to text
        # costs one comparison for each fact and each row of the session. Any other value of the
        # array becomes NULL, so the cast cannot fail.
        number = case((written.regexp_match("^[0-9]{1,10}$"), cast(written, BigInteger)))
        cited = number.in_(select(member.id).where(*of_session))
    else:
        # SQLite reads the list one time into an index of its own.
        elements = func.json_each(sources).table_valued("value")
        cited = cast(elements.c.value, String).in_(
            select(cast(member.id, String)).where(*of_session)
        )
    # A wider set than the answer: a row here can have a source of another session too.
    statement = (
        select(
            SessionMemory.id,
            SessionMemory.project,
            SessionMemory.sessionId,
            SessionMemory.sourceIds,
        )
        .where(
            SessionMemory.userId == user_id,
            _project_exact(project),
            SessionMemory.tier.in_(("semantic", "procedural")),
            SessionMemory.isLatest.is_(True),
            or_(
                SessionMemory.sessionId == session_id,
                select(1).select_from(elements).where(cited).exists(),
            ),
        )
        .order_by(SessionMemory.id.desc())
        .limit(_SESSION_FACTS)
    )
    rows = [dict(row._mapping) for row in await session.execute(statement)]
    units = await _units(session, user_id, rows)
    unit = (project, session_id)
    return [row["id"] for row, found in zip(rows, units, strict=True) if found == unit]


@asynccontextmanager
async def fold_session(
    sm: async_sessionmaker[AsyncSession], session: AsyncSession | None, user_id: str
) -> AsyncIterator[AsyncSession]:
    """*session*, whose owner commits and calls ``require_targets``, or else a transaction of its
    own for one fold."""
    if session is not None:
        yield session
        return
    async with sm() as owned:
        yield owned
        await require_targets(owned, user_id)
        await owned.commit()


def expect_target(session: AsyncSession, row_id: int, seen: Mapping[str, Any] | None) -> None:
    """Note that this transaction writes to the row *row_id*. *seen* is that row as read before
    the adjudicator call, or None when it was gone or had other text at that read. For a row that
    this transaction inserted, it is the row as read after the insert.

    Another row under an id that is already noted means that SQLite gave the id of an erased row
    to a new one. The id is then noted as gone, so the first note is never lost."""
    targets = session.info.setdefault(_TARGETS, {})
    if row_id in targets and (
        (first := targets[row_id]) is None
        or seen is None
        or any(first[name] != seen[name] for name in _IDENTITY)
    ):
        seen = None
    targets[row_id] = seen


async def retire_latest(
    session: AsyncSession,
    *,
    memory_id: int,
    user_id: str,
    new_id: int,
    tvalid_end: str,
) -> bool:
    """Close the row *memory_id* for its successor *new_id*, as ``supersede_memory`` does, but
    only while it is latest. False when another writer closed it first. That successor then
    stays. The update checks the state itself, so no close can slip in between."""
    statement = (
        update(SessionMemory)
        .where(
            SessionMemory.id == memory_id,
            SessionMemory.userId == user_id,
            SessionMemory.isLatest.is_(True),
        )
        .values(isLatest=False, supersededBy=new_id, tvalidEnd=tvalid_end)
        .returning(SessionMemory.id)
    )
    return (await session.execute(statement)).first() is not None


async def place_claim(
    session: AsyncSession,
    *,
    fact_id: int,
    seen: Mapping[str, Any] | None,
    claim: Mapping[str, Any],
    current_model: str | None,
    strengthen: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> bool:
    """Decide where *claim* goes when it restates the fact *fact_id*, read as *seen*.

    True when the fact and the claim come from one session. The claim then joins the sources of
    the fact and nothing is written here. Otherwise the claim is stored as the restatement of its
    session, or folds into the one that the session has, and the result is False.
    """
    expect_target(session, fact_id, seen)
    user_id = claim["userId"]
    current = (await stored_rows(session, user_id, [fact_id], with_hidden=True)).get(fact_id)
    claim_unit, *fact_units = await _units(
        session, user_id, [claim, *([current] if current else [])]
    )
    if claim_unit and fact_units == [claim_unit]:
        return True
    if own := await _restatement_of(session, user_id, fact_id, claim_unit):
        await reinforce_fact(
            session,
            fact_id=own.id,
            source_ids=sorted(set(own.sourceIds or ()) | set(claim["sourceIds"])),
            touch_iso=now_iso(),
            **strengthen({"confidence": own.confidence, "importance": own.importance}),
        )
    else:
        row = {
            **claim,
            "isLatest": False,
            "supersededBy": fact_id,
            "tvalidEnd": claim["ts"],
            "tier": MEMORY_RESTATED_TIER,
        }
        await insert_memories(session, [row], current_model=current_model)
    return False


async def _restatement_of(
    session: AsyncSession, user_id: str, fact_id: int, unit: Unit | None
) -> Any:
    """The restatement of *fact_id* that the session *unit* already has, or None."""
    if unit is None:
        return None
    statement = (
        select(
            SessionMemory.id,
            SessionMemory.project,
            SessionMemory.sessionId,
            SessionMemory.sourceIds,
            SessionMemory.confidence,
            SessionMemory.importance,
        )
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.tier == MEMORY_RESTATED_TIER,
            SessionMemory.supersededBy == fact_id,
        )
        .order_by(SessionMemory.id)
    )
    rows = (await session.execute(statement)).all()
    units = await _units(session, user_id, [dict(row._mapping) for row in rows])
    return next((row for row, found in zip(rows, units, strict=True) if found == unit), None)


async def require_targets(session: AsyncSession, user_id: str) -> None:
    """Raise ``SourceErasedError`` when a row that this transaction folded a claim into, or
    retired, is gone or is not the row that the adjudicator saw. Call it before the commit. A row
    that a correction or a sweep closed meanwhile still exists."""
    if not (targets := session.info.pop(_TARGETS, None)):
        return
    if None in targets.values():
        raise SourceErasedError
    await require_sources(session, user_id, [], shown=list(targets.values()))


async def hand_over(session: AsyncSession, user_id: str, doomed: Select[tuple[int]]) -> None:
    """Put a restatement in the place of each fact of *doomed*, the ids of the rows of *user_id*
    that this transaction deletes next. The oldest restatement of each project takes the place,
    so no row changes its project. The restatements of a doomed restatement move to its target.

    The rows are read and written in bulk, so the number of statements grows with the number of
    chunks of ids, not with the number of facts.
    """
    columns = (
        SessionMemory.id,
        SessionMemory.project,
        SessionMemory.ts,
        SessionMemory.role,
        SessionMemory.concepts,
        SessionMemory.supersededBy,
        SessionMemory.reinforcements,
    )
    # An anti join. PostgreSQL reads the doomed set of a NOT IN again for each row when the set
    # does not fit in work_mem.
    gone = doomed.subquery()
    statement = (
        select(*columns)
        .outerjoin(gone, gone.c.id == SessionMemory.id)
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.tier == MEMORY_RESTATED_TIER,
            SessionMemory.supersededBy.in_(doomed),
            gone.c.id.is_(None),
        )
    )
    if not (heirs := (await session.execute(statement)).all()):
        return
    states = await _doomed_states(session, {heir.supersededBy for heir in heirs}, doomed)
    moved: list[dict[str, Any]] = []
    groups: dict[tuple[int, str | None], list[Any]] = {}
    for heir in heirs:
        fact = states[heir.supersededBy]
        seen: set[int] = set()
        # A doomed restatement leads on to its own target. A cycle ends the walk.
        while fact.tier == MEMORY_RESTATED_TIER and fact.id not in seen:
            seen.add(fact.id)
            if (further := states.get(fact.supersededBy)) is None:
                moved.append({"id": heir.id, "supersededBy": fact.supersededBy})
                break
            fact = further
        else:
            groups.setdefault((fact.id, heir.project), []).append(heir)
    stamp = now_iso()
    promoted: list[dict[str, Any]] = []
    concepts: list[dict[str, Any]] = []
    for (fact_id, _), group in groups.items():
        first, *others = sorted(group, key=lambda row: (row.ts, row.id))
        fact = states[fact_id]
        # A closed fact stays closed, with its successor. The decay clock starts now, and the
        # retro sweep has not judged this wording. Each other restatement counts as one more
        # repetition. It is not always one more session, because a sweep can leave two rows of
        # one session, and a row can have no known session.
        promoted.append(
            {
                "id": first.id,
                "isLatest": fact.isLatest,
                "supersededBy": fact.supersededBy,
                "tvalidEnd": fact.tvalidEnd,
                "tier": "procedural" if first.role == "procedure" else "semantic",
                "lastDecayedAt": stamp,
                "dedupCheckedAt": None,
                "reinforcements": first.reinforcements + len(others),
            }
        )
        moved += [{"id": other.id, "supersededBy": first.id} for other in others]
        concepts += [
            {"memoryId": first.id, "userId": user_id, "concept": concept}
            for concept in first.concepts or ()
        ]
    for rows in (moved, promoted):
        if rows:
            await session.execute(update(SessionMemory), rows)
    # A loser of the sweep still has the concept rows of the time before it was restated.
    for chunk in batched([row["id"] for row in promoted], _ID_CHUNK):
        await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId.in_(chunk)))
    # A bulk insert. The unit of work sends one statement for each row on SQLite.
    if concepts:
        await session.execute(insert(MemoryConcept), concepts)
    await session.flush()


async def _doomed_states(
    session: AsyncSession, ids: set[int], doomed: Select[tuple[int]]
) -> dict[int, Any]:
    """The state of each row that the running delete removes and that a chain from *ids*
    reaches, by id."""
    states: dict[int, Any] = {}
    asked: set[int] = set()
    while ids:
        asked |= ids
        for chunk in batched(ids, _ID_CHUNK):
            statement = select(
                SessionMemory.id,
                SessionMemory.tier,
                SessionMemory.isLatest,
                SessionMemory.supersededBy,
                SessionMemory.tvalidEnd,
            ).where(SessionMemory.id.in_(chunk), SessionMemory.id.in_(doomed))
            states.update({row.id: row for row in await session.execute(statement)})
        ids = {row.supersededBy for row in states.values() if row.tier == MEMORY_RESTATED_TIER}
        ids -= asked
    return states


async def sharing_session(
    session: AsyncSession, user_id: str, survivor_id: int, loser_ids: Sequence[int]
) -> set[int]:
    """The ids of *loser_ids* that come from the one session of the survivor of a sweep merge."""
    rows = await stored_rows(session, user_id, [survivor_id, *loser_ids])
    units = dict(zip(rows, await _units(session, user_id, list(rows.values())), strict=True))
    if (unit := units.get(survivor_id)) is None:
        return set()
    return {loser for loser in loser_ids if units.get(loser) == unit}


async def adopt(
    session: AsyncSession, user_id: str, survivor_id: int, loser_ids: Sequence[int]
) -> None:
    """Point the restatements of the losers of a sweep merge to the survivor. Call it before the
    merge writes a fact, because a writer locks a restatement before its fact."""
    await session.execute(
        update(SessionMemory)
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.tier == MEMORY_RESTATED_TIER,
            SessionMemory.supersededBy.in_(loser_ids),
        )
        .values(supersededBy=survivor_id)
    )


async def demote(session: AsyncSession, user_id: str, foreign: Collection[int]) -> None:
    """Make each of *foreign*, the losers of a sweep merge from another session, a restatement.
    Their chunks go, so no chunk search finds them. The backfill makes new ones after a
    handover."""
    await session.execute(
        update(SessionMemory)
        .where(SessionMemory.userId == user_id, SessionMemory.id.in_(foreign))
        .values(tier=MEMORY_RESTATED_TIER)
    )
    await session.execute(
        delete(SessionMemoryChunk).where(
            SessionMemoryChunk.userId == user_id, SessionMemoryChunk.memoryId.in_(foreign)
        )
    )
