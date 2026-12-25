"""``memory_entities`` and ``memory_graph`` leave out what only projects with recall off gave."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import event, select, update

from memtrunk_memory.repositories import recall_entities as entity_reads
from memtrunk_memory.repositories import stats
from memtrunk_memory.repositories.entity_values import set_entity_values
from memtrunk_memory.repositories.recall_entities import recall_entities, recall_subgraph
from memtrunk_memory.shared import linked_sets, project_scope
from memtrunk_memory.shared.models import MemoryEntity, MemoryRelation
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from tests.linked_recall_scenarios import SUB, _tool, switches
from tests.project_pool_support import ANN, BOB, GIT, setup
from tests.recall_entity_scenarios import OTHER, note, read_with_many_off, seed_many_projects
from tests.settings_support import reset_settings_caches
from tests.test_recall_loop_scope import PROJECT, providers  # noqa: F401
from tests.test_saved_block_switch import _statements

_NOTHING = ProjectInjectScope(frozenset(), frozenset())
_OFF = ProjectInjectScope(frozenset(), frozenset({PROJECT}))


@pytest.fixture
async def pool(db_session, monkeypatch: pytest.MonkeyPatch, auth: str):
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await setup(db_session, rows=False)


ON_AUTH = pytest.mark.parametrize("auth", ["true"], ids=["auth_on"])
BOTH_AUTH = pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])


async def _listed(project: str | None, **arguments: Any) -> dict[str, int]:
    """The entities of ``memory_entities`` with their counts."""
    call = {"project": project, "entity_type": None, "query": None, "limit": 50} | arguments
    return {
        row["name"]: row["mentionCount"] for row in (await _tool("entities", **call))["entities"]
    }


async def _around(entity: str, project: str | None = None, limit: int = 60) -> tuple[Any, Any]:
    """The node names with their counts, and the named ends of each edge of ``memory_graph``."""
    graph = await _tool("graph", project=project, entity=entity, center=None, limit=limit)
    names = {node["id"]: node["name"] for node in graph["nodes"]}
    edges = sorted((names[edge["source"]], names[edge["target"]]) for edge in graph["edges"])
    return {node["name"]: node["mentionCount"] for node in graph["nodes"]}, edges


async def _graph_of_two_projects() -> None:
    await note(PROJECT, "hub", "hidden", relations=[("hub", "hidden")])
    await note(PROJECT, "hub", "mixed")
    await note(OTHER, "hub", "mixed", "shown", relations=[("hub", "shown")])
    await note(None, "loose")


@BOTH_AUTH
@pytest.mark.parametrize("project", [None, OTHER], ids=["none", "other"])
async def test_only_what_an_open_project_gave_is_listed(pool, project: str | None) -> None:
    await _graph_of_two_projects()
    await switches(BOB, links={})
    before = await _listed(project)
    assert before["mixed"] == 2 and before["hub"] == 3

    await switches(BOB, off=(PROJECT,), links={})

    wanted = {"hub": 1, "mixed": 1, "shown": 1}
    assert await _listed(project) == (wanted if project else wanted | {"loose": 1})
    nodes, edges = await _around("hub", project)
    assert edges == [("hub", "shown")]
    assert nodes == {"hub": 1, "shown": 1}
    assert await _around("hidden", project) == ({}, [])


@BOTH_AUTH
async def test_the_project_that_is_off_is_blocked(pool) -> None:
    await _graph_of_two_projects()

    await switches(BOB, off=(PROJECT,), links={})

    listed = await _tool("entities", project=PROJECT, entity_type=None, query=None, limit=5)
    graph = await _tool("graph", project=PROJECT, entity="hub", center=None, limit=5)
    assert listed["scopeBlocked"] and graph["scopeBlocked"]


@BOTH_AUTH
async def test_a_linked_key_that_is_off_hides_its_directory(pool) -> None:
    await note(PROJECT, "hub", "plain", relations=[("hub", "plain")])
    await note(SUB, "hub", "below", relations=[("hub", "below")])
    await note(GIT, "hub", "keyed", relations=[("hub", "keyed")])
    await note(OTHER, "hub", "apart", relations=[("hub", "apart")])

    await switches(BOB, off=(GIT,), links={PROJECT: GIT})

    assert await _listed(None) == {"hub": 1, "apart": 1}
    assert await _around("hub") == ({"hub": 1, "apart": 1}, [("hub", "apart")])


@ON_AUTH
async def test_a_nearer_setting_that_is_on_shows_the_project(pool) -> None:
    await note(PROJECT, "near")
    await note("/work/beta", "far")

    await switches(BOB, off=("/work",), on=(PROJECT,), links={})

    assert await _listed(None) == {"near": 1}


@ON_AUTH
async def test_the_page_counts_after_the_filter(pool) -> None:
    projects = (OTHER, PROJECT, OTHER, PROJECT, OTHER)
    for name, project in zip("abcde", projects, strict=True):
        await note(project, name)
    for _ in range(3):
        await note(PROJECT, "b", "d")

    await switches(BOB, off=(PROJECT,), links={})

    assert await _listed(None, limit=2) == {"e": 1, "c": 1}


@ON_AUTH
async def test_the_open_count_orders_the_page(pool) -> None:
    await note(OTHER, "rare", "often")
    await note(OTHER, "often")
    await note(OTHER, "rare-too")
    for _ in range(5):
        await note(PROJECT, "rare-too")

    await switches(BOB, off=(PROJECT,), links={})

    assert list(await _listed(None, limit=1)) == ["often"]


@ON_AUTH
async def test_the_relation_page_counts_after_the_filter(pool) -> None:
    await note(PROJECT, "hub", "x1", relations=[("hub", "x1")])
    await note(OTHER, "hub", "y1", relations=[("hub", "y1")])
    await note(PROJECT, "hub", "x2", relations=[("hub", "x2")])
    await note(OTHER, "hub", "y2", relations=[("hub", "y2")])
    await note(OTHER, "hub", "y3", relations=[("hub", "y3")])

    await switches(BOB, off=(PROJECT,), links={})

    _, edges = await _around("hub", limit=2)
    assert edges == [("hub", "y1"), ("hub", "y2")]


@ON_AUTH
async def test_a_relation_needs_an_open_note_of_its_own(pool) -> None:
    """Both ends are open, but only a note of a project that is off states the relation."""
    await note(PROJECT, "hub", "tool", relations=[("hub", "tool")])
    await note(OTHER, "hub")
    await note(OTHER, "tool")
    await note(PROJECT, "hub", "both", relations=[("hub", "both")])
    await note(OTHER, "hub", "both", relations=[("hub", "both")])

    await switches(BOB, off=(PROJECT,), links={})

    assert await _around("hub") == ({"hub": 2, "both": 1}, [("hub", "both")])


@ON_AUTH
@pytest.mark.parametrize(
    "sources",
    [None, [], [999_999], ["1"], "anns"],
    ids=["none", "empty", "deleted", "text", "row_of_another_user"],
)
async def test_a_relation_without_an_open_source_is_left_out(pool, sources: Any) -> None:
    await note(OTHER, "hub", "tool", relations=[("hub", "tool")])
    other = await note(OTHER, "theirs", user_id=ANN)
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            update(MemoryRelation).values(sourceMemoryIds=[other] if sources == "anns" else sources)
        )

    await switches(BOB, off=(PROJECT,), links={})

    assert await _around("hub") == ({"hub": 1}, [])


@ON_AUTH
async def test_both_ends_of_a_relation_need_an_open_mention(pool) -> None:
    """The note that states the relation is open. The mentions of one end are of a project that
    is off."""
    source = await note(OTHER, "hub")
    await note(PROJECT, "gone")
    async with get_memory_sessionmaker()() as session, session.begin():
        ids = dict(
            (await session.execute(select(MemoryEntity.normalizedName, MemoryEntity.id))).all()
        )
        for ends in (("hub", "gone"), ("gone", "hub")):
            session.add(
                MemoryRelation(
                    userId=BOB,
                    sourceEntityId=ids[ends[0]],
                    targetEntityId=ids[ends[1]],
                    relationType="uses",
                    weight=1.0,
                    sourceMemoryIds=[source],
                    isLatest=True,
                    createdAt="2026-01-01T10:00:00.000Z",
                )
            )

    await switches(BOB, off=(PROJECT,), links={})

    assert await _around("hub") == ({"hub": 1}, [])
    assert await _around("gone") == ({}, [])


@ON_AUTH
async def test_an_entity_without_a_mention_shows_only_with_nothing_off(pool) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(
            MemoryEntity(
                userId=BOB,
                name="bare",
                normalizedName="bare",
                entityType="concept",
                mentionCount=0,
                firstSeenTs="2026-01-01T10:00:00.000Z",
                lastSeenTs="2026-01-01T10:00:00.000Z",
            )
        )
    await switches(BOB, links={})
    assert await _listed(None) == {"bare": 0}

    await switches(BOB, off=(PROJECT,), links={})

    assert await _listed(None) == {}
    assert await _around("bare") == ({}, [])


@ON_AUTH
async def test_a_mention_of_a_row_of_another_user_does_not_count(pool) -> None:
    other = await note(OTHER, "theirs", user_id=ANN)
    await note(PROJECT, "mine")
    async with get_memory_sessionmaker()() as session, session.begin():
        ids = dict(
            (await session.execute(select(MemoryEntity.normalizedName, MemoryEntity.id))).all()
        )
        from memtrunk_memory.repositories.graph import link_mentions

        await link_mentions(session, user_id=BOB, entity_ids=[ids["mine"]], memory_id=other)

    await switches(BOB, off=(PROJECT,), links={})

    assert await _listed(None) == {}


@ON_AUTH
async def test_the_times_of_an_entity_are_those_of_the_open_notes(pool) -> None:
    await note(PROJECT, "mixed", day=1)
    await note(OTHER, "mixed", day=5)
    await note(OTHER, "mixed", day=7)
    await note(PROJECT, "mixed", day=9)

    await switches(BOB, off=(PROJECT,), links={})

    call = {"project": None, "entity_type": None, "query": None, "limit": 5}
    (row,) = (await _tool("entities", **call))["entities"]
    assert (row["firstSeenTs"], row["lastSeenTs"]) == (
        "2026-01-05T10:00:00.000Z",
        "2026-01-07T10:00:00.000Z",
    )


@ON_AUTH
async def test_an_unrelated_switch_changes_no_row_count_or_time(pool) -> None:
    for project, day in ((OTHER, 3), (None, 5), (OTHER, 7)):
        await note(project, "hub", day=day)
    await note("/apps/third", "far", day=2)
    async with get_memory_sessionmaker()() as session, session.begin():
        ids = (await session.scalars(select(MemoryEntity.id))).all()
        await set_entity_values(session, BOB, ids)
    await switches(BOB, links={})
    call = {"project": None, "entity_type": None, "query": None, "limit": 5}
    wanted = (await _tool("entities", **call))["entities"]

    await switches(BOB, off=(PROJECT,), links={})

    assert (await _tool("entities", **call))["entities"] == wanted


@ON_AUTH
async def test_the_filters_of_the_call_still_apply(pool) -> None:
    await note(OTHER, "alpha", "beta")
    await note("/apps/third", "gamma")
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            update(MemoryEntity).where(MemoryEntity.name == "beta").values(entityType="tool")
        )

    await switches(BOB, off=(PROJECT,), links={})

    assert set(await _listed(None, entity_type="tool")) == {"beta"}
    assert set(await _listed(None, query="ALPH")) == {"alpha"}
    assert set(await _listed("/apps/third")) == {"gamma"}
    assert await _around("alpha", "/apps/third") == ({}, [])


@ON_AUTH
async def test_a_project_limits_both_ends_of_a_relation(pool) -> None:
    await note(OTHER, "hub", "near", relations=[("hub", "near")])
    await note("/apps/third", "hub", "far", relations=[("hub", "far")])
    await note(OTHER, "hub")
    await note("/apps/third", "near")
    await note("/apps/third", "back", "hub", relations=[("back", "hub")])

    await switches(BOB, off=(PROJECT,), links={})

    nodes, edges = await _around("hub", OTHER)
    assert edges == [("hub", "near")] and set(nodes) == {"hub", "near"}
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            update(MemoryRelation).values(isLatest=False).where(MemoryRelation.weight > 0)
        )
    assert (await _around("hub", OTHER))[1] == []


@ON_AUTH
async def test_an_open_entity_of_the_same_name_is_the_center(pool) -> None:
    await note(PROJECT, "redis")
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(update(MemoryEntity).values(entityType="tool"))
        session.add(
            MemoryEntity(
                userId=BOB,
                name="redis",
                normalizedName="redis",
                entityType="concept",
                mentionCount=1,
                firstSeenTs="2026-01-01T10:00:00.000Z",
                lastSeenTs="2026-01-01T10:00:00.000Z",
            )
        )
    async with get_memory_sessionmaker()() as session, session.begin():
        concept = await session.scalar(
            select(MemoryEntity.id).where(MemoryEntity.entityType == "concept")
        )
        from memtrunk_memory.repositories.graph import link_mentions

        memory_id = await note(OTHER, "other")
        await link_mentions(session, user_id=BOB, entity_ids=[concept], memory_id=memory_id)

    await switches(BOB, off=(PROJECT,), links={})

    assert await _around("redis") == ({"redis": 1}, [])


@ON_AUTH
async def test_with_nothing_off_the_reads_are_those_of_the_console(pool) -> None:
    await _graph_of_two_projects()
    sm = get_memory_sessionmaker()
    page = {"entity_type": None, "q": None, "limit": 50, "project": None}
    with _statements() as console:
        rows = (await stats.browse_entities(sm, user_id=BOB, **page))["rows"]
        graph = await stats.entity_subgraph(sm, user_id=BOB, entity_name="hub", limit=60)

    with _statements() as tools:
        assert await recall_entities(sm, scope=_NOTHING, user_id=BOB, **page) == rows
        assert (
            await recall_subgraph(
                sm, scope=_NOTHING, user_id=BOB, entity_name="hub", limit=60, project=None
            )
            == graph
        )

    assert tools == console


@ON_AUTH
async def test_the_console_reads_ignore_the_switches(pool) -> None:
    await _graph_of_two_projects()
    await switches(BOB, off=(PROJECT,), links={})

    rows = (await stats.browse_entities(get_memory_sessionmaker(), user_id=BOB))["rows"]

    assert {row["name"] for row in rows} == {"hub", "hidden", "mixed", "shown", "loose"}
    assert await recall_entities(
        get_memory_sessionmaker(),
        scope=_OFF,
        user_id=BOB,
        entity_type=None,
        q=None,
        limit=500,
        project=None,
    )


@ON_AUTH
async def test_the_relations_are_read_in_pages(pool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first page holds no open relation. The answer keeps the order of the ids."""
    monkeypatch.setattr(entity_reads, "_EDGE_PAGE", 2)
    projects = (PROJECT, PROJECT, PROJECT, OTHER, PROJECT, OTHER, OTHER)
    for number, project in enumerate(projects):
        await note(project, "hub", f"n{number}", relations=[("hub", f"n{number}")])

    await switches(BOB, off=(PROJECT,), links={})

    assert (await _around("hub", limit=2))[1] == [("hub", "n3"), ("hub", "n5")]
    assert (await _around("hub"))[1] == [("hub", "n3"), ("hub", "n5"), ("hub", "n6")]


@ON_AUTH
async def test_the_relations_come_in_the_order_of_their_ids(pool) -> None:
    await note(OTHER, "hub", "into", relations=[("into", "hub")])
    await note(OTHER, "hub", "from", relations=[("hub", "from")])

    await switches(BOB, off=(PROJECT,), links={})

    assert (await _around("hub", limit=1))[1] == [("into", "hub")]


@ON_AUTH
async def test_a_full_limit_stops_the_relation_reads(pool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entity_reads, "_EDGE_PAGE", 2)
    for number in range(8):
        await note(OTHER, "hub", f"n{number}", relations=[("hub", f"n{number}")])
    await switches(BOB, off=(PROJECT,), links={})
    loaded: list[int] = []

    def record(relation: MemoryRelation, _context: Any) -> None:
        loaded.append(relation.id)

    event.listen(MemoryRelation, "load", record)
    try:
        _, edges = await _around("hub", limit=3)
    finally:
        event.remove(MemoryRelation, "load", record)

    assert edges == [("hub", "n0"), ("hub", "n1"), ("hub", "n2")]
    assert len(loaded) == 4


@pytest.fixture
async def many_projects(db_engine) -> None:
    await seed_many_projects()


async def test_the_closed_projects_cost_each_setting_and_each_project_one_time(
    many_projects, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[str] = []
    split = project_scope.path_segments

    def counted(path: str) -> list[str]:
        read.append(path)
        return split(path)

    monkeypatch.setattr(project_scope, "path_segments", counted)
    monkeypatch.setattr(linked_sets, "path_segments", counted)

    await read_with_many_off()

    # Two reads, each with 200 settings and the 501 projects of the rows.
    assert len(read) == 2 * (200 + 501)


async def test_the_closed_projects_are_one_bind_parameter(many_projects) -> None:
    bound: list[int] = []

    def record(conn: Any, cursor: Any, statement: str, parameters: Any, *args: Any) -> None:
        bound.append(len(parameters))

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_cursor_execute", record)
    try:
        await read_with_many_off()
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert bound and max(bound) < 20


@ON_AUTH
@pytest.mark.parametrize(("off", "reads"), [((), 0), ((PROJECT,), 1)], ids=["nothing_off", "off"])
async def test_the_links_are_read_only_with_a_project_off(pool, off, reads: int) -> None:
    await note(OTHER, "hub")
    await switches(BOB, off=off, links={PROJECT: GIT})

    with _statements() as seen:
        assert await _listed(None) == {"hub": 1}

    assert sum("memory_principal.links" in statement for statement in seen) == reads
    assert sum("memory_principal_project" in statement for statement in seen) == 1
