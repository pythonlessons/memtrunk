"""Live-PostgreSQL proof that the counts leave out hidden rows and still use their indexes.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set. A
migrated database holds 20,000 rows of 20 users after ANALYZE, and one user owns hidden rows, rows
that a supersession closed and ordinary closed rows. Two properties are pinned for each count:

- The numbers equal a reference that tests the hidden marker row by row.
- The planner serves the total read of the count and the read of the hidden rows with an index
  scan, and neither plan reads the whole table of the user. The test leaves ``enable_seqscan`` at
  its default.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable, Coroutine, Iterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import create_async_engine

from memtrunk_memory import hooks_cli
from memtrunk_memory.repositories import export, stats
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_migration_revisions_pg import _execute, _fetch, _migrate, _url

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

OWNER = "u1"
HIDDEN_INDEX = "ix_session_memory_userId_subagent_hidden"
_SEED = """
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, project, "knowledgeType")
SELECT 'u' || (g % 20), '2026-01-01T00:00:00Z', 'user', 'row ' || g, '2026-01-01T00:00:00Z',
       (ARRAY['working', 'episodic', 'semantic', 'procedural'])[1 + g % 4],
       CASE WHEN g % 3 = 0 THEN NULL ELSE '/p' || (g % 5) END,
       CASE WHEN g % 4 = 2 THEN 'fact' END
FROM generate_series(1, 20000) g;
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, project, "knowledgeType",
                            "isLatest", "originClass", "sessionKind", "supersededBy")
SELECT 'u1', '2026-01-01T00:00:00Z', 'fact', 'hidden ' || g, '2026-01-01T00:00:00Z', 'semantic',
       CASE WHEN g % 2 = 0 THEN '/hidden-only' ELSE '/p1' END, 'fact',
       false, 'agent', 'subagent', NULL
FROM generate_series(1, 40) g;
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, project, "knowledgeType",
                            "isLatest", "originClass", "sessionKind", "supersededBy")
SELECT 'u1', '2026-01-01T00:00:00Z', 'fact', 'superseded ' || g, '2026-01-01T00:00:00Z', 'semantic',
       '/p1', 'fact', false, 'agent', 'subagent', 1
FROM generate_series(1, 30) g;
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, project, "knowledgeType",
                            "isLatest", "originClass", "sessionKind", "supersededBy")
SELECT 'u1', '2026-01-01T00:00:00Z', 'fact', 'closed ' || g, '2026-01-01T00:00:00Z', 'semantic',
       '/p1', 'fact', false, 'user', NULL, NULL
FROM generate_series(1, 30) g;
"""
_REFERENCE = """
SELECT {columns}, count(*) FROM session_memory
WHERE "userId" = 'u1' AND NOT coalesce(
    "isLatest" IS FALSE AND "originClass" = 'agent' AND "sessionKind" = 'subagent'
    AND "supersededBy" IS NULL AND tier IN ('semantic', 'procedural'), false)
{extra} GROUP BY {columns}
"""


@pytest.fixture(scope="module")
def seeded_url() -> Iterator[str]:
    name = f"mthiddencounts_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        _execute(_url(name), _SEED)
        _execute(_url(name), "VACUUM ANALYZE session_memory")
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def pg_sessionmaker(monkeypatch, seeded_url):
    monkeypatch.setenv("MEMORY_DATABASE_URL", seeded_url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", seeded_url)
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    yield db_engine.get_memory_sessionmaker()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    get_memory_settings.cache_clear()


def _reference(url: str, columns: str, extra: str = "") -> dict[Any, int]:
    rows = _fetch(url, _REFERENCE.format(columns=columns, extra=extra))
    return {row[0]: row[-1] for row in rows}


async def test_the_tier_count_equals_the_row_by_row_reference(pg_sessionmaker, seeded_url):
    counts = await stats.tier_counts(pg_sessionmaker, user_id=OWNER)
    assert counts == _reference(seeded_url, "tier")
    assert sum(counts.values()) == 1_000 + 30 + 30


async def test_the_knowledge_type_count_equals_the_row_by_row_reference(
    pg_sessionmaker, seeded_url
):
    counts = await stats.knowledge_type_counts(pg_sessionmaker, user_id=OWNER)
    assert counts == _reference(seeded_url, '"knowledgeType"', 'AND "knowledgeType" IS NOT NULL')


async def test_the_project_count_equals_the_reference_and_drops_a_hidden_only_project(
    pg_sessionmaker, seeded_url
):
    counts = await stats.project_counts(pg_sessionmaker, user_id=OWNER)
    reference = {
        (key or "(none)"): count for key, count in _reference(seeded_url, "project").items()
    }
    assert counts == reference
    assert "/hidden-only" not in counts


async def test_the_embedding_count_equals_the_reference(pg_sessionmaker, seeded_url):
    counts = await stats.embedding_counts(pg_sessionmaker, user_id=OWNER)
    expected = _fetch(
        seeded_url,
        "SELECT count(*) FROM session_memory WHERE \"userId\" = 'u1' AND embedding IS NULL "
        'AND length(content) > 0 AND NOT coalesce("isLatest" IS FALSE AND "originClass" = '
        "'agent' AND \"sessionKind\" = 'subagent' AND \"supersededBy\" IS NULL "
        "AND tier IN ('semantic', 'procedural'), false)",
    )[0][0]
    assert counts == {"embedded": 0, "unembedded": expected}


async def test_the_hook_status_count_equals_the_reference(pg_sessionmaker, seeded_url):
    status = await hooks_cli.store_rows(OWNER)
    assert status["byTier"] == dict(sorted(_reference(seeded_url, "tier").items()))
    assert sum(status["byRole"].values()) == sum(status["byTier"].values())


async def test_the_owner_export_leaves_out_the_hidden_rows_only(pg_sessionmaker, seeded_url):
    async with pg_sessionmaker() as session:
        count, high_water = await export.owned_extent(session, OWNER)
    assert count == 1_000 + 30 + 30


async def test_a_row_that_a_supersession_closed_stays_in_every_count(pg_sessionmaker, seeded_url):
    superseded = _fetch(
        seeded_url,
        "SELECT count(*) FROM session_memory WHERE content LIKE 'superseded %'",
    )[0][0]
    assert superseded == 30
    assert (await stats.project_counts(pg_sessionmaker, user_id=OWNER))["/p1"] >= 30


# --- plans ----------------------------------------------------------------------------------------


def _node_types(plan: Any) -> list[tuple[str, str | None]]:
    """``(node type, index name)`` of every node of an EXPLAIN (FORMAT JSON) plan."""
    nodes = [plan]
    found: list[tuple[str, str | None]] = []
    while nodes:
        node = nodes.pop()
        found.append((node["Node Type"], node.get("Index Name") or node.get("Relation Name")))
        nodes.extend(node.get("Plans", []))
    return found


async def _statements(read: Callable[[], Coroutine[Any, Any, Any]], sm: Any) -> list[str]:
    """The PostgreSQL text of each statement that *read* sends, with the values rendered in."""
    seen: list[Any] = []
    engine = sm.kw["bind"].sync_engine

    def _on(_conn, clauseelement, _multiparams, _params, _execution_options) -> None:  # noqa: ANN001
        seen.append(clauseelement)

    event.listen(engine, "before_execute", _on)
    try:
        await read()
    finally:
        event.remove(engine, "before_execute", _on)
    statements = [
        str(item.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
        for item in seen
    ]
    return [statement for statement in statements if "SAVEPOINT" not in statement]


async def _plans(url: str, statements: list[str]) -> list[Any]:
    engine = create_async_engine(url)
    try:
        async with engine.connect() as connection:
            raw = await connection.exec_driver_sql("SHOW enable_seqscan")
            assert raw.scalar() == "on"
            plans = []
            for statement in statements:
                result = await connection.exec_driver_sql(f"EXPLAIN (FORMAT JSON) {statement}")
                value = result.scalar()
                plans.append((json.loads(value) if isinstance(value, str) else value)[0]["Plan"])
            return plans
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    "name",
    ["tier", "knowledge_type", "project", "embedding"],
)
async def test_each_count_reads_the_user_through_an_index_and_the_hidden_rows_through_the_partial_one(
    pg_sessionmaker, seeded_url, name
):
    reads: dict[str, Callable[[], Coroutine[Any, Any, Any]]] = {
        "tier": lambda: stats.tier_counts(pg_sessionmaker, user_id=OWNER),
        "knowledge_type": lambda: stats.knowledge_type_counts(pg_sessionmaker, user_id=OWNER),
        "project": lambda: stats.project_counts(pg_sessionmaker, user_id=OWNER),
        "embedding": lambda: stats.embedding_counts(pg_sessionmaker, user_id=OWNER),
    }
    statements = await _statements(reads[name], pg_sessionmaker)
    plans = await _plans(seeded_url, statements)

    for plan in plans:
        kinds = _node_types(plan)
        assert not [kind for kind, relation in kinds if kind == "Seq Scan"], (name, kinds)
        assert any("Index" in kind or "Bitmap" in kind for kind, _ in kinds), (name, kinds)
    if name != "embedding":
        # The third statement counts the restatements, which the count also leaves out. The project
        # count then reads if a turn with no project waits.
        total, hidden, restated, *waiting = (_node_types(plan) for plan in plans)
        assert len(waiting) == (name == "project")
        assert "Index Only Scan" in {kind for kind, _ in total}, (name, total)
        assert HIDDEN_INDEX in {relation for _, relation in hidden}, (name, hidden)
        assert HIDDEN_INDEX not in {relation for _, relation in [*total, *restated]}
