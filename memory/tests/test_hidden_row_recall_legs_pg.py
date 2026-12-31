"""Live-PostgreSQL proof that the recall legs skip hidden rows and keep their index plans.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set. A
migrated database holds 20,000 live rows with random vectors and 300 hidden rows that equal the
query vector, so every hidden row is nearer than every live row. Each live row has its own random
vector, because the subquery of the seed reads the outer row. The hidden rows repeat the search
term, so they also rank above every live row in the lexical leg. After ANALYZE the tests prove
these things:

- The live rows hold distinct vectors, so the HNSW graph is not degenerate.

- The dense and lexical legs return live rows only, and fill their limit with live rows.
- The planner still orders the dense leg with the half-precision HNSW index, as before.
- The extra predicate changes nothing else in the plan.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import text

from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_migration_revisions_pg import _execute, _fetch, _migrate, _url

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

OWNER = "u1"
MODEL = "test-model"
HIDDEN_ROWS = 300
HNSW_INDEX = "ix_session_memory_embedding_hnsw_half"
QUERY_VECTOR = [1.0] + [0.0] * 383
_SEED = f"""
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, project,
                            embedding, "embeddingModel", "isLatest")
SELECT 'u1', '2026-01-01T00:00:00Z', 'fact', 'live fact number ' || g || ' about the zorbnix service',
       '2026-01-01T00:00:00Z', 'semantic', '/p',
       (SELECT array_agg((random() - 0.5)::real + (k * 0 + g * 0)::real) FROM generate_series(1, 384) k)::vector(384),
       '{MODEL}', true
FROM generate_series(1, 20000) g;
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, project,
                            embedding, "embeddingModel", "isLatest", "originClass", "sessionKind")
SELECT 'u1', '2026-01-01T00:00:00Z', 'fact', 'hidden fact number ' || g || ' about the zorbnix service ' || repeat('zorbnix ', 20),
       '2026-01-01T00:00:00Z', 'semantic', '/p',
       ('[1' || repeat(',0', 383) || ']')::vector(384),
       '{MODEL}', false, 'agent', 'subagent'
FROM generate_series(1, {HIDDEN_ROWS}) g
"""


@pytest.fixture(scope="module")
def seeded_url() -> Iterator[str]:
    name = f"mthiddenlegs_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        # No leg here can use the fact index, and its upkeep would slow the large seed.
        _execute(_url(name), "DROP INDEX ix_session_memory_facts_hnsw_half")
        # Build this index after the seed, from the same definition. An update of the graph on each
        # of the 20,300 inserts is much slower.
        definition = "SELECT pg_get_indexdef($1::text::regclass)"
        [(ddl,)] = _fetch(_url(name), definition, HNSW_INDEX)
        _execute(_url(name), f"DROP INDEX {HNSW_INDEX}")
        _execute(_url(name), _SEED)
        _execute(_url(name), ddl)
        assert _fetch(_url(name), definition, HNSW_INDEX) == [(ddl,)]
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
    repo.reset_hnsw_capability_for_testing()
    yield db_engine.get_memory_sessionmaker()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    repo.reset_hnsw_capability_for_testing()
    get_memory_settings.cache_clear()


async def _hidden_ids(sm: Any) -> set[int]:
    async with sm() as session:
        rows = await session.execute(
            text("SELECT id FROM session_memory WHERE content LIKE 'hidden%'")
        )
        return {row[0] for row in rows}


async def test_the_seed_gives_each_live_row_its_own_vector(pg_sessionmaker):
    async with pg_sessionmaker() as session:
        distinct = (
            await session.execute(
                text(
                    "SELECT count(DISTINCT embedding) FROM session_memory WHERE content LIKE 'live%'"
                )
            )
        ).scalar()
    assert distinct >= 19_900


async def test_the_dense_leg_returns_live_rows_only_and_fills_its_limit(pg_sessionmaker):
    hidden = await _hidden_ids(pg_sessionmaker)
    assert len(hidden) == HIDDEN_ROWS
    hits = await repo.dense_search(
        pg_sessionmaker,
        user_id=OWNER,
        query_vector=QUERY_VECTOR,
        embedding_model=MODEL,
        limit=50,
    )
    assert len(hits) == 50
    assert not hidden & {memory_id for memory_id, _score in hits}


async def test_the_lexical_leg_returns_live_rows_only(pg_sessionmaker):
    hidden = await _hidden_ids(pg_sessionmaker)
    hits = await repo.lexical_search(pg_sessionmaker, user_id=OWNER, query="zorbnix", limit=50)
    assert len(hits) == 50
    assert not hidden & {memory_id for memory_id, _score in hits}


def _plan_nodes(plan: dict[str, Any]) -> list[tuple[str, str | None]]:
    nodes, found = [plan], []
    while nodes:
        node = nodes.pop()
        found.append((node["Node Type"], node.get("Index Name")))
        nodes.extend(node.get("Plans", []))
    return found


async def _explain(
    sm: Any, sql: str, params: dict[str, Any]
) -> tuple[list[tuple[str, str | None]], float]:
    """The plan nodes and the run time of *sql* under the scan settings of the dense leg."""
    async with sm() as session:
        await repo._apply_hnsw_scan_gucs(session)
        result = await session.execute(text(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"), params)
        value = result.scalar()
        plan = (json.loads(value) if isinstance(value, str) else value)[0]
        return _plan_nodes(plan["Plan"]), plan["Execution Time"]


async def test_the_exclusion_keeps_the_hnsw_index_scan_of_the_dense_leg(
    pg_sessionmaker, seeded_url
):
    with_exclusion = repo._build_dense_search_sql(384, None, None, user_id=OWNER)
    without = with_exclusion.replace(repo._and_not_hidden_sql(), "")
    assert without != with_exclusion
    params = {
        "qvec": repo._pgvector_literal(QUERY_VECTOR),
        "emb_model": MODEL,
        "limit": 50,
        "user_id": OWNER,
    }
    new_plan, new_ms = await _explain(pg_sessionmaker, with_exclusion, params)
    old_plan, old_ms = await _explain(pg_sessionmaker, without, params)
    print(f"\nDENSE old {old_ms:.1f} ms {old_plan}\nDENSE new {new_ms:.1f} ms {new_plan}")
    assert (HNSW_INDEX in {name for _kind, name in old_plan}) is True
    assert HNSW_INDEX in {name for _kind, name in new_plan}
    assert [kind for kind, _ in new_plan] == [kind for kind, _ in old_plan]


async def test_the_exclusion_keeps_the_plan_of_the_lexical_leg(pg_sessionmaker, seeded_url):
    sql = (
        "SELECT id, ts_rank_cd(content_tsv, websearch_to_tsquery('english', :q)) AS rank "
        'FROM session_memory WHERE "userId" = :user_id '
        "AND content_tsv @@ websearch_to_tsquery('english', :q)"
        f"{repo._and_not_hidden_sql()} ORDER BY rank DESC LIMIT :limit"
    )
    without = sql.replace(repo._and_not_hidden_sql(), "")
    params = {"q": "zorbnix", "limit": 50, "user_id": OWNER}
    new_plan, new_ms = await _explain(pg_sessionmaker, sql, params)
    old_plan, old_ms = await _explain(pg_sessionmaker, without, params)
    print(f"\nLEXICAL old {old_ms:.1f} ms {old_plan}\nLEXICAL new {new_ms:.1f} ms {new_plan}")
    assert [kind for kind, _ in new_plan] == [kind for kind, _ in old_plan]
