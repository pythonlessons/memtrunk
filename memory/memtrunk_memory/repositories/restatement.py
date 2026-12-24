"""Restatements: what another session said about a stored fact.

A session is the unit (userId, project, sessionId), because an erase is exact to the project. A
stored fact takes a source of its own session only. A claim of another session that restates it
becomes a row of its own in the tier ``restated``, closed behind the fact. No search, sweep or
decay reads that tier.

Each delete of a fact calls ``hand_over`` first, in the same transaction, so a restatement takes
the place of the fact. SQLite gives a deleted id to a new row, and an erase can commit during a
model call. So a writer checks the identity of each target before it commits (``keep_targets``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from itertools import batched
from typing import Any, Final, Literal

from sqlalchemy import (
    JSON,
    ColumnElement,
    Select,
    String,
    case,
    cast,
    delete,
    func,
    or_,
    select,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased, defer

from ..shared.models import MEMORY_RESTATED_TIER, MemoryConcept, SessionMemory
from ..shared.platform.clock import now_iso
from .erase_guard import _IDENTITY, require_no_erase, surviving
from .session_memory import (
    _project_exact,
    insert_memories,
    not_subagent_hidden,
    reinforce_fact,
)

_WRITTEN: Final = "restatements"
_ID_CHUNK: Final = 500  # asyncpg limits the bind parameters of one statement
_SESSION_FACTS: Final = 500  # the newest facts of one session that a prompt can choose from

Unit = tuple[str | None, str]
Placement = Literal["joins", "restated", "gone"]


async def stored_rows(
    session: AsyncSession, user_id: str, ids: Collection[int]
) -> dict[int, dict[str, Any]]:
    """The identity and the sources of each row of *ids* that *user_id* owns, by id."""
    columns = [getattr(SessionMemory, name) for name in (*_IDENTITY, "sourceIds")]
    found: dict[int, dict[str, Any]] = {}
    for chunk in batched(ids, _ID_CHUNK):
        statement = select(SessionMemory.id, *columns).where(
            SessionMemory.userId == user_id,
            SessionMemory.id.in_(chunk),
            not_subagent_hidden(user_id),
        )
        found.update({row.id: dict(row._mapping) for row in await session.execute(statement)})
    return found


def _unit(row: Mapping[str, Any] | None) -> Unit | None:
    return (row["project"], row["sessionId"]) if row and row["sessionId"] else None


async def _units(
    session: AsyncSession, user_id: str, rows: Sequence[Mapping[str, Any]]
) -> list[Unit | None]:
    """The one session that each of *rows* comes from. None when a row has no known session or
    more than one. A source that is missing, or that has no session, is an unknown one."""
    wanted = {source for row in rows for source in row["sourceIds"] or ()}
    sources = await stored_rows(session, user_id, wanted)
    units = []
    for row in rows:
        found = {_unit(sources.get(source)) for source in row["sourceIds"] or ()}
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
    members = select(cast(member.id, String)).where(
        member.userId == user_id, member.sessionId == session_id
    )
    sources: Any = SessionMemory.sourceIds
    if session.get_bind().dialect.name == "postgresql":
        array = case((func.json_typeof(sources) == "array", sources), else_=cast([], JSON))
        elements = func.json_array_elements(array).table_valued("value")
    else:
        elements = func.json_each(sources).table_valued("value")
    cited = cast(elements.c.value, String).in_(members)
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
    """*session*, whose owner commits and calls ``keep_targets``, or else a transaction of its
    own for one fold."""
    if session is not None:
        yield session
        return
    async with sm() as owned:
        yield owned
        await keep_targets(owned, user_id)
        await owned.commit()


async def place_claim(
    session: AsyncSession,
    *,
    fact_id: int,
    seen: Mapping[str, Any] | None,
    claim: Mapping[str, Any],
    current_model: str | None,
    strengthen: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> Placement:
    """Decide where *claim* goes when it restates the fact *fact_id*.

    ``joins``: the fact and the claim come from one session, so the claim joins the sources of
    the fact and nothing is written here. ``restated``: the claim is stored as the restatement of
    its session, or folds into the one that the session has. ``gone``: the same, but the row
    *fact_id* is no longer the row that was read (*seen*), so the caller must not write to it.
    """
    user_id = claim["userId"]
    current = (await stored_rows(session, user_id, [fact_id])).get(fact_id)
    if current and not (seen and all(current[name] == seen[name] for name in _IDENTITY)):
        current = None
    claim_unit, *fact_units = await _units(
        session, user_id, [claim, *([current] if current else [])]
    )
    if claim_unit and fact_units == [claim_unit]:
        return "joins"
    # A row that took the id of the fact can have restatements, so a gone fact has none here.
    if current and (own := await _restatement_of(session, user_id, fact_id, claim_unit)):
        own_id = own.id
        await reinforce_fact(
            session,
            fact_id=own_id,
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
        (own_id,) = await insert_memories(session, [row], current_model=current_model)
    session.info.setdefault(_WRITTEN, {})[own_id] = (fact_id, seen)
    return "restated" if current else "gone"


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


async def keep_targets(session: AsyncSession, user_id: str) -> None:
    """Make each restatement that this transaction wrote a fact of its own when its target is
    gone. Call it before the commit. Raises ``SourceErasedError`` while an erase runs."""
    if not (written := session.info.pop(_WRITTEN, None)):
        return
    await require_no_erase(session, user_id)
    seen = [row for _, row in written.values() if row]
    alive = await surviving(session, user_id, seen, with_hidden=True)
    lost = {own_id: target for own_id, (target, _) in written.items() if target not in alive}
    groups: dict[tuple[int, str | None], list[SessionMemory]] = {}
    for row in await _restated(
        session, SessionMemory.userId == user_id, SessionMemory.id.in_(lost)
    ):
        # An erase that committed in between can have handed this row over already.
        if row.supersededBy == lost[row.id]:
            groups.setdefault((lost[row.id], row.project), []).append(row)
    for group in groups.values():
        await _succeed(session, group, None)
    await session.flush()


async def hand_over(session: AsyncSession, user_id: str, doomed: Select[tuple[int]]) -> None:
    """Put a restatement in the place of each fact of *doomed*, the ids of the rows of *user_id*
    that this transaction deletes next. The oldest restatement of each project takes the place,
    so no row changes its project. The restatements of a doomed restatement move to its target."""
    heirs = await _restated(
        session,
        SessionMemory.userId == user_id,
        SessionMemory.supersededBy.in_(doomed),
        SessionMemory.id.not_in(doomed),
    )
    states: dict[int, Any] = {}  # many restatements share a target, so each is read once
    facts: dict[int, Any] = {}
    groups: dict[tuple[int, str | None], list[SessionMemory]] = {}
    for heir in heirs:
        if fact := await _place_of(session, heir, doomed, states):
            facts[fact.id] = fact
            groups.setdefault((fact.id, heir.project), []).append(heir)
    for (fact_id, _), group in groups.items():
        await _succeed(session, group, facts[fact_id])
    await session.flush()


async def _place_of(
    session: AsyncSession,
    heir: SessionMemory,
    doomed: Select[tuple[int]],
    states: dict[int, Any],
) -> Any:
    """The doomed fact whose place *heir* must take. A doomed restatement leads on to its own
    target. When that target stays, *heir* points to it and the result is None."""
    fact = await _doomed_row(session, heir.supersededBy, doomed, states)
    seen: set[int] = set()
    while fact.tier == MEMORY_RESTATED_TIER and fact.id not in seen:
        seen.add(fact.id)
        if (further := await _doomed_row(session, fact.supersededBy, doomed, states)) is None:
            heir.supersededBy = fact.supersededBy
            return None
        fact = further
    return fact


async def _doomed_row(
    session: AsyncSession, row_id: Any, doomed: Select[tuple[int]], states: dict[int, Any]
) -> Any:
    """The state of the row *row_id* when the running delete removes it, or None."""
    if row_id in states:
        return states[row_id]
    statement = select(
        SessionMemory.id,
        SessionMemory.tier,
        SessionMemory.isLatest,
        SessionMemory.supersededBy,
        SessionMemory.tvalidEnd,
    ).where(SessionMemory.id == row_id, SessionMemory.id.in_(doomed))
    state = states[row_id] = (await session.execute(statement)).first()
    return state


async def _restated(session: AsyncSession, *predicates: ColumnElement[bool]) -> list[SessionMemory]:
    statement = (
        select(SessionMemory)
        .options(defer(SessionMemory.embedding))
        .where(SessionMemory.tier == MEMORY_RESTATED_TIER, *predicates)
    )
    return list(await session.scalars(statement))


async def _succeed(session: AsyncSession, heirs: Sequence[SessionMemory], fact: Any) -> None:
    """The oldest of *heirs* takes the place of *fact*, or becomes a latest fact when *fact* is
    None. The other heirs point to it. A closed fact stays closed, with its successor."""
    first, *others = sorted(heirs, key=lambda row: (row.ts, row.id))
    first.isLatest = fact is None or fact.isLatest
    first.supersededBy = None if fact is None else fact.supersededBy
    first.tvalidEnd = None if fact is None else fact.tvalidEnd
    first.tier = "procedural" if first.role == "procedure" else "semantic"
    # The decay clock starts now, and the retro sweep has not judged this wording.
    first.lastDecayedAt = now_iso()
    first.dedupCheckedAt = None
    for other in others:
        other.supersededBy = first.id
    # A loser of the sweep still has the concept rows of the time before it was restated.
    await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId == first.id))
    session.add_all(
        MemoryConcept(memoryId=first.id, userId=first.userId, concept=concept)
        for concept in first.concepts or ()
    )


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
    session: AsyncSession,
    user_id: str,
    survivor_id: int,
    loser_ids: Sequence[int],
    *,
    merged: set[int],
) -> None:
    """Point the restatements of the losers of a sweep merge to the survivor. Each loser outside
    *merged* comes from another session and becomes a restatement itself."""
    owned = SessionMemory.userId == user_id
    await session.execute(
        update(SessionMemory)
        .where(
            owned,
            SessionMemory.tier == MEMORY_RESTATED_TIER,
            SessionMemory.supersededBy.in_(loser_ids),
        )
        .values(supersededBy=survivor_id)
    )
    if foreign := set(loser_ids) - merged:
        await session.execute(
            update(SessionMemory)
            .where(owned, SessionMemory.id.in_(foreign))
            .values(tier=MEMORY_RESTATED_TIER)
        )
