"""Stored notes with their entities and relations, and the PostgreSQL plan of the entity reads under
a recall switch.

BOB owns each note, unless a call names another user.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import event, insert, text

from memtrunk_memory.repositories.graph import link_mentions, upsert_entities, upsert_relation
from memtrunk_memory.repositories.recall_entities import recall_entities, recall_subgraph
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.shared.models import MemoryEntity, MemoryEntityMention, SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from tests.project_pool_support import BOB
from tests.test_recall_loop_scope import PROJECT, _row

TS = "2026-01-01T10:00:00.000Z"
OTHER = "/apps/apart"


async def note(
    project: str | None,
    *names: str,
    relations: Sequence[tuple[str, str]] = (),
    user_id: str = BOB,
    day: int = 1,
) -> int:
    """One memory row of *project* that mentions *names* and states *relations* between them."""
    async with get_memory_sessionmaker()() as session, session.begin():
        row = _row("note", user_id=user_id, project=project)
        row["ts"] = f"2026-01-{day:02d}T10:00:00.000Z"
        # An enrichment runs after its turn.
        row["enrichedAt"] = f"2026-02-{day:02d}T10:00:00.000Z"
        (memory_id,) = await insert_memories(session, [row])
        ids = await upsert_entities(session, user_id=user_id, names=names, ts_iso=row["ts"])
        await link_mentions(
            session, user_id=user_id, entity_ids=list(ids.values()), memory_id=memory_id
        )
        for source, target in relations:
            await upsert_relation(
                session,
                user_id=user_id,
                source_entity_id=ids[source.casefold()],
                target_entity_id=ids[target.casefold()],
                relation_type="uses",
                weight=1.0,
                source_memory_ids=[memory_id],
                ts_iso=TS,
            )
    return memory_id


async def seed_many_projects() -> None:
    """One note of BOB in each of 500 projects, and two entities of open notes."""
    rows = [_row("note", user_id=BOB, project=f"/apps/p{number}") for number in range(500)]
    async with get_memory_sessionmaker()() as session, session.begin():
        await insert_memories(session, rows)
    await note("/apps/p1", "hub", "gone", relations=[("hub", "gone")])
    await note(OTHER, "hub", "kept", relations=[("hub", "kept")])


async def read_with_many_off() -> None:
    """Both entity reads, with 200 of the projects off."""
    scope = ProjectInjectScope(frozenset(), frozenset(f"/apps/p{n}" for n in range(200)))
    sm = get_memory_sessionmaker()
    rows = await recall_entities(
        sm,
        scope=scope,
        user_id=BOB,
        entity_type=None,
        q=None,
        limit=50,
        project=None,
    )
    assert {row["name"] for row in rows} == {"hub", "kept"}
    graph = await recall_subgraph(
        sm, scope=scope, user_id=BOB, entity_name="hub", limit=60, project=None
    )
    assert {node["name"] for node in graph["nodes"]} == {"hub", "kept"}


MENTIONS = 20_000
_ENTITIES = 400


async def _seed_many() -> None:
    """MENTIONS mentions of BOB: 400 entities, each in 50 notes. Half of the notes are of
    PROJECT."""
    rows = [
        _row("note", user_id=BOB, project=PROJECT if number % 2 else OTHER)
        for number in range(MENTIONS // 4)
    ]
    async with get_memory_sessionmaker()() as session, session.begin():
        memory_ids = []
        for start in range(0, len(rows), 500):
            memory_ids += await insert_memories(session, rows[start : start + 500])
        names = [f"entity{number}" for number in range(_ENTITIES)]
        ids = list((await upsert_entities(session, user_id=BOB, names=names, ts_iso=TS)).values())
        mentions = [
            {"entityId": ids[(number + step) % _ENTITIES], "memoryId": memory_id, "userId": BOB}
            for number, memory_id in enumerate(memory_ids)
            for step in range(4)
        ]
        await session.execute(insert(MemoryEntityMention), mentions)
        for target in ids[1:51]:
            await upsert_relation(
                session,
                user_id=BOB,
                source_entity_id=ids[0],
                target_entity_id=target,
                relation_type="uses",
                weight=1.0,
                source_memory_ids=memory_ids[:200],
                ts_iso=TS,
            )
    async with get_memory_sessionmaker()() as session, session.begin():
        for model in (SessionMemory, MemoryEntity, MemoryEntityMention):
            await session.execute(text(f"ANALYZE {model.__tablename__}"))


def _rows_touched(node: dict[str, Any]) -> list[int]:
    """The rows that each node of a plan gave or removed, over all its loops."""
    removed = sum(value for key, value in node.items() if key.startswith("Rows Removed by"))
    own = int((node["Actual Rows"] + removed) * node["Actual Loops"])
    return [own, *(rows for child in node.get("Plans", ()) for rows in _rows_touched(child))]


async def the_entity_reads_stay_linear() -> None:
    """Each node of each plan touches at most two times the mentions of the user."""
    await _seed_many()
    seen: list[tuple[str, Any]] = []

    def record(conn: Any, cursor: Any, statement: str, parameters: Any, *args: Any) -> None:
        seen.append((statement, parameters))

    scope = ProjectInjectScope(frozenset(), frozenset({PROJECT}))
    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_cursor_execute", record)
    try:
        sm = get_memory_sessionmaker()
        page = await recall_entities(
            sm,
            scope=scope,
            user_id=BOB,
            entity_type=None,
            q=None,
            limit=50,
            project=None,
        )
        graph = await recall_subgraph(
            sm, scope=scope, user_id=BOB, entity_name="entity0", limit=60, project=None
        )
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert len(page) == 50 and graph["edges"]
    # Each entity is in 24 to 26 notes of each project, and the page starts with the most.
    assert {row["mentionCount"] for row in page} == {26}

    # The id sets of the graph read need a plan with their values.
    assert any("plan_cache_mode" in sql for sql, _ in seen)
    reads = [(sql, parameters) for sql, parameters in seen if sql.startswith("SELECT")]
    assert reads
    async with get_memory_engine().connect() as connection:
        for statement, parameters in reads:
            explain = f"EXPLAIN (ANALYZE, FORMAT JSON) {statement}"
            (plan,) = (await connection.exec_driver_sql(explain, parameters)).scalar_one()
            touched = _rows_touched(plan["Plan"])
            assert max(touched) <= 2 * MENTIONS, (statement, touched)
