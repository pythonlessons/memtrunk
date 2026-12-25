"""Rows and scenarios of the session erase limits, for SQLite and PostgreSQL.

Each scenario uses fresh owner ids, so that tests can share one database.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from itertools import count
from typing import Any

import pytest
from sqlalchemy import func, insert, select

from memtrunk_memory.admin.envelope import MemoryActor
from memtrunk_memory.repositories import graph, session_erasure
from memtrunk_memory.repositories.session_erasure import SessionErasureConflict
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryEntity,
    MemoryEntityMention,
    MemoryInjectionQuery,
    MemoryLabelStat,
    MemoryRelation,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

PROJECT = "/work/project-a"
OTHER_PROJECT = "/work/project-b"
MISSING = 1_000_000_000  # no seeded row has an id this high
_IDS = count(1_000)


def new_user() -> str:
    return f"test-erase-{uuid.uuid4().hex}"


def stamp(day: int, hour: int = 0) -> str:
    return f"2026-01-{day:02d}T{hour:02d}:00:00Z"


def memory(user: str, session_id: str | None = "s1", **change: Any) -> dict[str, Any]:
    return {
        "id": next(_IDS),
        "userId": user,
        "project": PROJECT,
        "sessionId": session_id,
        "ts": stamp(1),
        "enrichedAt": stamp(1, 12),
        "role": "user",
        "tier": "working",
        "content": "text",
        **change,
    }


def derived(user: str, sources: Any, session_id: str | None = None, **change: Any) -> Any:
    """A derived row. With no session id, only the lineage reaches it."""
    return memory(user, session_id, role="fact", tier="semantic", sourceIds=sources, **change)


def relation(user: str, sources: Any, **change: Any) -> dict[str, Any]:
    return {
        "userId": user,
        "sourceEntityId": 1,
        "targetEntityId": 2,
        "relationType": "uses",
        "createdAt": stamp(20),
        "tvalid": stamp(20),
        "weight": 0.9,
        "sourceMemoryIds": sources,
        **change,
    }


def actor(user: str) -> MemoryActor:
    return MemoryActor(
        user_id=user,
        role="user",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


def label(user: str, row_id: int) -> MemoryLabelStat:
    return MemoryLabelStat(
        scopeKind="memory",
        scopeKey=str(row_id),
        userId=user,
        label="neutral",
        count=1,
        lastSeenAt=stamp(1),
    )


def recall_query(user: str) -> MemoryInjectionQuery:
    return MemoryInjectionQuery(
        eventId=next(_IDS),
        userId=user,
        sessionId="s1",
        project=PROJECT,
        createdAt=stamp(1),
        text="q",
        chars=1,
        rawChars=1,
        capChars=100,
        truncated=False,
        sha256="0",
        version=1,
        path="recall",
        multiHop=False,
        timeWindow=False,
    )


async def add(*rows: dict[str, Any]) -> list[int]:
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(insert(SessionMemory), list(rows))
    return [row["id"] for row in rows]


async def add_relations(*rows: dict[str, Any]) -> list[int]:
    async with get_memory_sessionmaker()() as session, session.begin():
        made = [MemoryRelation(**row) for row in rows]
        session.add_all(made)
        await session.flush()
        return [row.id for row in made]


async def erase(user: str, *session_ids: str) -> dict[str, int]:
    async with get_memory_sessionmaker()() as session, session.begin():
        return await session_erasure.remove(
            session, user_id=user, project=PROJECT, session_ids=list(session_ids or ("s1",))
        )


async def memory_ids(user: str) -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(
            await session.scalars(select(SessionMemory.id).where(SessionMemory.userId == user))
        )


async def relations(user: str) -> dict[int, MemoryRelation]:
    async with get_memory_sessionmaker()() as session:
        statement = select(MemoryRelation).where(MemoryRelation.userId == user)
        return {row.id: row for row in await session.scalars(statement)}


async def total(model: Any, user: str) -> int:
    async with get_memory_sessionmaker()() as session:
        return await session.scalar(select(func.count()).where(model.userId == user)) or 0


async def refused(user: str, *, conflicts: int = 1) -> None:
    """The erase of s1 refuses, and no memory row and no relation of *user* changes. The caller
    commits after the refusal, so a write before the last check would stay."""
    before = await memory_ids(user), await _relation_states(user)
    async with get_memory_sessionmaker()() as session:
        with pytest.raises(SessionErasureConflict) as error:
            await session_erasure.remove(session, user_id=user, project=PROJECT, session_ids=["s1"])
        await session.commit()
    assert error.value.count == conflicts
    assert (await memory_ids(user), await _relation_states(user)) == before


async def _relation_states(user: str) -> dict[int, tuple[Any, ...]]:
    return {
        key: (row.sourceMemoryIds, row.weight, row.tvalid, row.createdAt)
        for key, row in (await relations(user)).items()
    }


@dataclass(frozen=True)
class Large:
    user: str
    other: str
    doomed: int
    doomed_relations: int
    kept: set[int]
    other_kept: set[int]


async def large(turns: int, *, mixed: bool = False) -> Large:
    """A session of *turns* rows, a digest with over 20000 source ids, most of them missing, a row
    that only the lineage reaches and more than 5000 relations. With *mixed*, one more row joins the
    session and another one."""
    user, other = new_user(), new_user()
    own = [memory(user) for _ in range(turns)]
    own_ids = [row["id"] for row in own]
    digest = memory(user, role="summary", tier="episodic")
    digest["sourceIds"] = [*own_ids, *range(MISSING, MISSING + 20_001)]
    reached = derived(user, [digest["id"]])
    kept = [
        memory(user, "s2"),
        memory(user, "s3", project=OTHER_PROJECT),
        derived(user, [MISSING], "s2"),
    ]
    foreign = [memory(other), derived(other, [own_ids[0]])]
    extra = [derived(user, [own_ids[-1], kept[0]["id"]])] if mixed else []
    await add(*own, digest, reached, *kept, *foreign, *extra)
    named = own_ids[:5_001]
    await add_relations(
        *(relation(user, [row_id]) for row_id in named),
        relation(user, [kept[0]["id"]]),
        relation(other, named[:2]),
    )
    async with get_memory_sessionmaker()() as session, session.begin():
        for row_id, owner in ((own_ids[0], user), (own_ids[-1], user), (kept[0]["id"], user)):
            session.add(MemoryConcept(memoryId=row_id, userId=owner, concept="c"))
            session.add(MemoryEntityMention(entityId=row_id, memoryId=row_id, userId=owner))
    return Large(
        user=user,
        other=other,
        doomed=turns + 2,
        doomed_relations=len(named),
        kept={row["id"] for row in (*kept, *extra)},
        other_kept={row["id"] for row in foreign},
    )


async def large_session_erases(turns: int) -> None:
    seeded = await large(turns)
    counts = await erase(seeded.user)
    assert counts["session_memory"] == seeded.doomed
    assert counts["memory_relation"] == seeded.doomed_relations
    assert counts["memory_concept"] == counts["memory_entity_mention"] == 2
    assert await memory_ids(seeded.user) == seeded.kept
    assert await memory_ids(seeded.other) == seeded.other_kept
    assert await total(MemoryRelation, seeded.user) == 1
    assert await total(MemoryRelation, seeded.other) == 1
    assert await total(MemoryConcept, seeded.user) == 1
    assert await total(MemoryEntityMention, seeded.user) == 1


async def large_session_with_mixed_lineage_refuses(turns: int) -> None:
    seeded = await large(turns, mixed=True)
    await refused(seeded.user)
    assert await total(MemoryConcept, seeded.user) == 3


async def chain_with_a_missing_parent(level: int) -> None:
    """Two derived levels above a turn. The row of *level* also names a missing parent."""
    user = new_user()
    (turn,) = await add(memory(user))
    missing = {level: [MISSING]}
    first = derived(user, [turn, *missing.get(1, [])])
    await add(first, derived(user, [first["id"], *missing.get(2, [])]))
    await refused(user)


async def _shared_relation(user: str, first: int, second: int) -> int:
    """One relation that two sessions state, written as the digest writes it."""
    async with get_memory_sessionmaker()() as session, session.begin():
        names = await graph.upsert_entities(
            session, user_id=user, names=["alpha", "beta"], ts_iso=stamp(20)
        )
        for row_id, weight in ((first, 1.0), (second, 0.7)):
            made = await graph.upsert_relation(
                session,
                user_id=user,
                source_entity_id=names["alpha"],
                target_entity_id=names["beta"],
                relation_type="uses",
                weight=weight,
                source_memory_ids=[row_id],
                ts_iso=stamp(20),
                tvalid=stamp(20),
            )
    return made


async def shared_relation_goes_with_its_last_session(order: tuple[str, str]) -> None:
    user = new_user()
    rows = {
        "s1": memory(user, "s1", ts=stamp(2), enrichedAt=stamp(2, 12)),
        "s2": memory(user, "s2", ts=stamp(3), enrichedAt=stamp(3, 12)),
    }
    await add(*rows.values())
    made = await _shared_relation(user, rows["s1"]["id"], rows["s2"]["id"])
    first, last = order

    assert (await erase(user, first))["memory_relation"] == 0

    (kept,) = (await relations(user)).values()
    assert kept.id == made and kept.isLatest
    assert kept.sourceMemoryIds == [rows[last]["id"]]
    assert kept.weight == 0.5
    assert (kept.tvalid, kept.createdAt) == (rows[last]["ts"], rows[last]["enrichedAt"])
    assert await total(MemoryEntity, user) == 2

    assert (await erase(user, last))["memory_relation"] == 1

    assert await relations(user) == {}
    assert await total(MemoryEntity, user) == 0


async def both_sessions_in_one_erase() -> None:
    user = new_user()
    first, second = await add(memory(user, "s1"), memory(user, "s2"))
    await _shared_relation(user, first, second)
    assert (await erase(user, "s1", "s2"))["memory_relation"] == 1
    assert await relations(user) == {}
    assert await total(MemoryEntity, user) == 0


async def each_relation_keeps_its_remaining_sources() -> None:
    user, other = new_user(), new_user()
    erased, late, early, elsewhere = await add(
        memory(user, "s1"),
        memory(user, "s2", ts=stamp(5), enrichedAt=stamp(6)),
        memory(user, "s2", ts=stamp(3), enrichedAt=stamp(9)),
        memory(user, "s4", project=OTHER_PROJECT, ts=stamp(4), enrichedAt=stamp(4, 12)),
    )
    (foreign,) = await add(memory(other, "s2"))
    closed = {"isLatest": False, "tvalidEnd": stamp(22), "supersededBy": 77}
    mixed, other_project, other_user, missing, old, undated, untouched = await add_relations(
        relation(user, [erased, late, early, MISSING]),
        relation(user, [erased, elsewhere]),
        relation(user, [erased, foreign]),
        relation(user, [erased, MISSING]),
        relation(user, [erased, late], **closed),
        relation(user, [erased, late], tvalid=None),
        relation(user, [late, MISSING]),
    )
    # The other user names the erased row and also a row of *user* that stays.
    (theirs,) = await add_relations(relation(other, [erased, foreign, late]))

    assert (await erase(user))["memory_relation"] == 2

    left = await relations(user)
    assert set(left) == {mixed, other_project, old, undated, untouched}
    assert not {other_user, missing} & set(left)
    assert left[mixed].sourceMemoryIds == sorted([late, early])
    assert (left[mixed].tvalid, left[mixed].createdAt) == (stamp(3), stamp(6))
    assert left[other_project].sourceMemoryIds == [elsewhere]
    assert (left[old].sourceMemoryIds, left[old].weight) == ([late], 0.5)
    assert (left[old].isLatest, left[old].tvalidEnd, left[old].supersededBy) == (
        False,
        stamp(22),
        77,
    )
    assert (left[undated].tvalid, left[undated].createdAt) == (None, stamp(6))
    assert (left[untouched].weight, left[untouched].sourceMemoryIds) == (0.9, [late, MISSING])
    stays = (await relations(other))[theirs]
    assert (stays.sourceMemoryIds, stays.weight) == ([erased, foreign, late], 0.9)
    assert (stays.tvalid, stays.createdAt) == (stamp(20), stamp(20))
    assert await memory_ids(other) == {foreign}
