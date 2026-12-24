"""Tier-2 integration proof of the three half-precision parent builders on live PostgreSQL.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The module migrates its own scratch database to head,
so the half-precision index of revision 0011_halfvec_parent_hnsw exists. The SQL-text tests in
test_dense_search_sql.py cannot show these facts:

* the rows that ``nearest_semantic_facts`` and ``dense_search`` return equal a brute-force cosine
  reference, with the full-precision similarity;
* ``top_known_facts`` ranks the facts of one session only, so a closer fact of another session or
  with sources of two sessions is not in the known-facts block;
* the index scan stops at LIMIT instead of running to ``hnsw.max_scan_tuples`` when few rows
  clear the floor, because the floor does not sit in the scan;
* above the cap of the exact scan, the dense builder plans on
  ``ix_session_memory_embedding_hnsw_half``, the fact search plans on the partial index
  ``ix_session_memory_facts_hnsw_half``, and the chunk builder uses neither;
* revision 0025_facts_hnsw_index goes up and down, replaces an invalid leftover and lets writes
  go on while it builds;
* a real cancelled statement reaches ``is_statement_timeout`` through asyncpg and SQLAlchemy, so
  the lexical and the concept leg return empty and never raise;
* the capped postings statement of the concept leg (UNION ALL of limited counts) runs on
  PostgreSQL and marks the same hubs as on SQLite;
* ``memoryLexicalMaxRows`` ranks the newest matching rows, after each row filter;
* a cancel and ``memoryRecallMaxMs`` end the statement of the lexical leg on the server too.

Every test seeds its own rows under a fresh random ``userId`` and deletes them afterwards.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import uuid
from collections.abc import Iterator
from typing import Any

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import delete, event, text

from memtrunk_memory.repositories import restatement
from memtrunk_memory.repositories import session_memory as sm_repo
from memtrunk_memory.repositories.dense_scope import prefer_exact_scan
from memtrunk_memory.repositories.lexical_query import lexical_statement
from memtrunk_memory.repositories.session_memory import (
    _apply_hnsw_scan_gucs,
    _build_dense_search_chunks_sql,
    _build_dense_search_sql,
    _build_nearest_semantic_facts_sql,
    _pgvector_literal,
    _project_sql_params,
    _tier_list,
    concept_search,
    dense_search,
    insert_concepts,
    insert_memories,
    lexical_search,
    nearest_semantic_facts,
    reset_hnsw_capability_for_testing,
    top_known_facts,
)
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.platform.vector_type import VECTOR_DIM
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_migration_revisions_pg import (
    _dsn,
    _execute,
    _fetch,
    _migrate,
    _url,
    _version,
    _wait_until,
)

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

_MODEL = "test-nearest-semantic-facts-model"
_FLOOR = 0.78
_HNSW_INDEX = "ix_session_memory_embedding_hnsw_half"
_FACT_INDEX = "ix_session_memory_facts_hnsw_half"
_DEFAULT_TIERS = ("semantic", "procedural")
# Each batch is one transaction, so HNSW inserts stay under the memory pool's statement timeout.
_SEED_BATCH = 100


@pytest.fixture(scope="module")
def migrated_url() -> Iterator[str]:
    name = f"mthalf_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def pg_sessionmaker(monkeypatch, migrated_url):
    """Point settings at the migrated scratch database and yield the memory sessionmaker."""
    monkeypatch.setenv("MEMORY_DATABASE_URL", migrated_url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", migrated_url)
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    reset_hnsw_capability_for_testing()

    yield db_engine.get_memory_sessionmaker()

    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    reset_hnsw_capability_for_testing()
    get_memory_settings.cache_clear()


@pytest_asyncio.fixture
async def user_id(pg_sessionmaker):
    """A fresh owner id whose rows are deleted on teardown, also when the test fails."""
    owner = f"test-nsf-{uuid.uuid4().hex}"
    yield owner
    async with pg_sessionmaker() as session:
        await session.execute(delete(SessionMemory).where(SessionMemory.userId == owner))
        await session.commit()


def _unit(rng: random.Random) -> list[float]:
    vec = [rng.gauss(0, 1) for _ in range(VECTOR_DIM)]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


def _at_similarity(query: list[float], similarity: float, rng: random.Random) -> list[float]:
    """A unit vector whose cosine with the unit *query* is *similarity*."""
    other = _unit(rng)
    dot = sum(a * b for a, b in zip(other, query, strict=True))
    ortho = [a - dot * b for a, b in zip(other, query, strict=True)]
    norm = math.sqrt(sum(x * x for x in ortho))
    side = math.sqrt(1 - similarity**2)
    return [similarity * b + side * a / norm for a, b in zip(ortho, query, strict=True)]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# For the setup of a test only. A slow host can need more than the limit of the memory pool.
_NO_TIME_LIMIT = text("SET LOCAL statement_timeout = 0")


async def _seed(sm, owner: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Insert *rows* (keys: vec, tier, project, latest, model, session, sources) and return them
    with ids."""
    orm_rows = [
        SessionMemory(
            userId=owner,
            ts="2026-01-01T00:00:00Z",
            role="assistant",
            content=f"fact {i}",
            enrichedAt="2026-01-01T00:00:00Z",
            tier=row["tier"],
            project=row["project"],
            embedding=row["vec"],
            embeddingModel=row.get("model", _MODEL),
            isLatest=row.get("latest", True),
            sessionId=row.get("session"),
            sourceIds=row.get("sources"),
        )
        for i, row in enumerate(rows)
    ]
    ids: list[int] = []
    for start in range(0, len(orm_rows), _SEED_BATCH):
        batch = orm_rows[start : start + _SEED_BATCH]
        async with sm() as session:
            await session.execute(_NO_TIME_LIMIT)
            session.add_all(batch)
            await session.flush()
            ids += [orm.id for orm in batch]
            await session.commit()
    return [
        {**row, "id": row_id, "content": f"fact {i}"}
        for i, (row, row_id) in enumerate(zip(rows, ids, strict=True))
    ]


def _reference(
    rows: list[dict[str, Any]],
    query: list[float],
    *,
    project: str,
    tiers: tuple[str, ...] | None,
    limit: int,
    floor: float | None = _FLOOR,
    latest_only: bool = True,
) -> list[tuple[int, float]]:
    """Brute-force top-*limit* (id, cosine), at or above *floor* when one is given."""
    scored = [
        (row["id"], _cosine(row["vec"], query))
        for row in rows
        if (row.get("latest", True) or not latest_only)
        and row.get("model", _MODEL) == _MODEL
        and row["project"] == project
        and (tiers is None or row["tier"] in tiers)
    ]
    return sorted((s for s in scored if floor is None or s[1] >= floor), key=lambda s: -s[1])[
        :limit
    ]


def _pool(rng: random.Random, query: list[float], query_few: list[float]) -> list[dict[str, Any]]:
    """Rows around *query* (eight above the floor) and *query_few* (two above it).

    Similarities sit at least 0.02 away from the floor and 0.01 from each other, so float4 and
    half-precision rounding in pgvector cannot reorder or flip a row against the Python
    reference."""
    rows = [
        {"vec": _at_similarity(query, sim, rng), "tier": tier, "project": "pA"}
        for sim, tier in [
            (0.99, "semantic"),
            (0.96, "procedural"),
            (0.93, "semantic"),
            (0.90, "semantic"),
            (0.87, "procedural"),
            (0.84, "semantic"),
            (0.82, "semantic"),
            (0.80, "procedural"),
            (0.75, "semantic"),
            (0.70, "semantic"),
            (0.60, "procedural"),
        ]
    ]
    rows += [
        {"vec": _at_similarity(query_few, sim, rng), "tier": "semantic", "project": "pA"}
        for sim in (0.91, 0.83)
    ]
    rows += [
        {"vec": _at_similarity(query, 0.97, rng), "tier": "episodic", "project": "pA"},
        {"vec": _at_similarity(query, 0.985, rng), "tier": "semantic", "project": "pB"},
        {
            "vec": _at_similarity(query, 0.999, rng),
            "tier": "semantic",
            "project": "pA",
            "latest": False,
        },
        {
            "vec": _at_similarity(query, 0.998, rng),
            "tier": "semantic",
            "project": "pA",
            "model": "other",
        },
    ]
    return rows


@pytest.mark.parametrize(
    ("which", "project", "tiers", "limit"),
    [
        ("main", "pA", _DEFAULT_TIERS, 5),
        ("main", "pA", _DEFAULT_TIERS, 6),
        ("main", "pA", _DEFAULT_TIERS, 20),
        ("few", "pA", _DEFAULT_TIERS, 5),
        ("main", "pA", ("episodic",), 5),
        ("main", "pA", None, 5),
        ("main", "pB", _DEFAULT_TIERS, 5),
    ],
    ids=[
        "above-limit5",
        "above-limit6",
        "all-above-floor",
        "fewer-than-limit",
        "tier-filter",
        "no-tier-filter",
        "project-filter",
    ],
)
@pytest.mark.parametrize("cap", ["0", "8000"], ids=["index", "exact"])
async def test_nearest_semantic_facts_returns_the_exact_reference_rows(
    pg_sessionmaker, user_id, monkeypatch, cap, which, project, tiers, limit
) -> None:
    monkeypatch.setenv("MEMORY_DENSE_EXACT_MAX_ROWS", cap)
    get_memory_settings.cache_clear()
    rng = random.Random(20261119)
    query, query_few = _unit(rng), _unit(rng)
    rows = await _seed(pg_sessionmaker, user_id, _pool(rng, query, query_few))

    probe = query if which == "main" else query_few
    got = await nearest_semantic_facts(
        pg_sessionmaker,
        user_id=user_id,
        query_vector=probe,
        embedding_model=_MODEL,
        project=project,
        tiers=tiers,
        limit=limit,
        min_similarity=_FLOOR,
    )

    expected = _reference(rows, probe, project=project, tiers=tiers, limit=limit)
    assert expected, "the case must exercise at least one row"
    assert [row["id"] for row in got] == [row_id for row_id, _ in expected]
    assert [row["similarity"] for row in got] == pytest.approx([s for _, s in expected], abs=1e-5)


async def test_nearest_semantic_facts_returns_empty_when_no_row_passes_the_floor(
    pg_sessionmaker, user_id
) -> None:
    rng = random.Random(20261119)
    query, query_few = _unit(rng), _unit(rng)
    await _seed(pg_sessionmaker, user_id, _pool(rng, query, query_few))

    got = await nearest_semantic_facts(
        pg_sessionmaker,
        user_id=user_id,
        query_vector=_unit(rng),
        embedding_model=_MODEL,
        project="pA",
        limit=5,
        min_similarity=_FLOOR,
    )

    assert got == []


async def test_dense_search_returns_the_reference_rows_with_full_precision_similarity(
    pg_sessionmaker, user_id
) -> None:
    rng = random.Random(20261119)
    query, query_few = _unit(rng), _unit(rng)
    rows = await _seed(pg_sessionmaker, user_id, _pool(rng, query, query_few))

    got = await dense_search(
        pg_sessionmaker,
        user_id=user_id,
        query_vector=query,
        embedding_model=_MODEL,
        project="pA",
        limit=6,
    )

    expected = _reference(
        rows, query, project="pA", tiers=None, limit=6, floor=None, latest_only=False
    )
    assert [item_id for item_id, _ in got] == [row_id for row_id, _ in expected]
    assert [similarity for _, similarity in got] == pytest.approx(
        [s for _, s in expected], abs=1e-5
    )


@pytest.mark.parametrize("project", ["pA", None], ids=["a-project", "no-project"])
async def test_top_known_facts_returns_the_reference_order_of_one_session(
    pg_sessionmaker, user_id, project
) -> None:
    rng = random.Random(20261119)
    query, query_few = _unit(rng), _unit(rng)
    far = {"vec": _unit(rng), "tier": "episodic", "project": project}
    own_source, other_source, no_session = [
        row["id"]
        for row in await _seed(
            pg_sessionmaker,
            user_id,
            [far | {"session": "s1"}, far | {"session": "s2"}, far],
        )
    ]
    pool = [
        row | {"project": project if row["project"] == "pA" else "pB", "sources": [own_source]}
        for row in _pool(rng, query, query_few)
    ]
    # A fact with no source has no JSON array in the column.
    stored = {"vec": _at_similarity(query, 0.975, rng), "tier": "semantic", "project": project}
    own = await _seed(pg_sessionmaker, user_id, [*pool, stored | {"session": "s1"}])
    closer = {"vec": _at_similarity(query, 0.9999, rng), "tier": "semantic", "project": project}
    await _seed(
        pg_sessionmaker,
        user_id,
        [
            closer | {"sources": [other_source]},
            closer | {"sources": [own_source, other_source]},
            closer | {"sources": [own_source, 2**31 - 1]},
            closer | {"sources": [own_source, no_session]},
            closer | {"sources": [], "session": "s2"},
            closer | {"session": "s2"},
            closer,
        ],
    )

    got = await top_known_facts(
        pg_sessionmaker,
        user_id=user_id,
        session_id="s1",
        project=project,
        query_vector=query,
        embedding_model=_MODEL,
        limit=5,
    )

    expected = _reference(own, query, project=project, tiers=_DEFAULT_TIERS, limit=5, floor=None)
    assert [row["id"] for row in got] == [row_id for row_id, _ in expected]
    assert own[-1]["id"] in [row["id"] for row in got]


async def test_a_source_that_is_no_integer_is_an_unknown_source(pg_sessionmaker, user_id) -> None:
    rng = random.Random(20261224)
    row = {"vec": _unit(rng), "project": "pA", "session": "s1"}
    (turn,) = await _seed(pg_sessionmaker, user_id, [row | {"tier": "episodic"}])
    own = turn["id"]
    bad = [
        [str(own)],
        [None],
        [float(own)],
        [own + 0.5],
        [-own],
        [2**31],
        [10**30],
        [True],
        [[own]],
        [{"id": own}],
        [own, "x"],
        own,
        "text",
        {"id": own},
    ]
    fact = row | {"tier": "semantic"}
    # A fact of the session passes the query by its own session. A fact with no session makes the
    # query read each of its sources.
    stored = await _seed(
        pg_sessionmaker,
        user_id,
        [fact | {"sources": sources} for sources in [[own], *bad]]
        + [fact | {"session": None, "sources": sources} for sources in [*bad, [own, "x"]]],
    )

    async with pg_sessionmaker() as session:
        found = await restatement.facts_of_session(session, user_id, "pA", "s1")

    assert found == [stored[0]["id"]]


def _rows_read(node: dict[str, Any]) -> int:
    """The rows that *node* and its children handled, over all their loops."""
    kinds = ("Actual Rows", "Rows Removed by Filter", "Rows Removed by Join Filter")
    own = sum(node.get(kind, 0) for kind in kinds) * node.get("Actual Loops", 1)
    return int(own) + sum(_rows_read(child) for child in node.get("Plans", []))


async def test_the_session_facts_query_does_not_compare_each_fact_with_each_session_row(
    pg_sessionmaker, user_id
) -> None:
    rng = random.Random(20261224)
    row = {"vec": _unit(rng), "project": "pA"}
    turns, facts = 1000, 400
    rows = await _seed(
        pg_sessionmaker,
        user_id,
        [row | {"tier": "working", "session": "long"} for _ in range(turns)]
        + [row | {"tier": "episodic", "session": "other"}],
    )
    # The newest facts are of another session, so the query must pass each of them.
    await _seed(
        pg_sessionmaker,
        user_id,
        [row | {"tier": "semantic", "sources": [rows[0]["id"]]}]
        + [row | {"tier": "semantic", "sources": [rows[-1]["id"]]} for _ in range(facts)],
    )
    await _fresh_table(pg_sessionmaker)
    seen: list[tuple[str, Any]] = []

    def keep(conn: Any, cursor: Any, statement: str, parameters: Any, *_: Any) -> None:
        seen.append((statement, parameters))

    engine = db_engine.get_memory_engine()
    event.listen(engine.sync_engine, "before_cursor_execute", keep)
    async with pg_sessionmaker() as session:
        found = await restatement.facts_of_session(session, user_id, "pA", "long")
    event.remove(engine.sync_engine, "before_cursor_execute", keep)
    ((statement, parameters),) = [item for item in seen if "json_array_elements" in item[0]]

    async with engine.connect() as connection:
        explain = f"EXPLAIN (ANALYZE, FORMAT JSON) {statement}"
        doc = (await connection.exec_driver_sql(explain, parameters)).scalar_one()
    plan = json.loads(doc) if isinstance(doc, str) else doc

    assert len(found) == 1
    assert _rows_read(plan[0]["Plan"]) < 10 * (turns + facts)


def _find_node(node: dict[str, Any], index_name: str) -> dict[str, Any] | None:
    if node.get("Index Name") == index_name:
        return node
    for child in node.get("Plans", []):
        if (found := _find_node(child, index_name)) is not None:
            return found
    return None


async def test_nearest_semantic_facts_stops_at_limit_when_few_rows_pass_the_floor(
    pg_sessionmaker, user_id
) -> None:
    rng = random.Random(20261119)
    query = _unit(rng)
    far = [{"vec": _unit(rng), "tier": "semantic", "project": "pA"} for _ in range(3000)]
    near = [{"vec": _at_similarity(query, 0.95, rng), "tier": "semantic", "project": "pA"}]
    await _seed(pg_sessionmaker, user_id, far + near)

    sql = _build_nearest_semantic_facts_sql(
        VECTOR_DIM, _tier_list(_DEFAULT_TIERS), "pA", user_id=user_id
    )
    params = {
        "qvec": _pgvector_literal(query),
        "user_id": user_id,
        "emb_model": _MODEL,
        "min_similarity": _FLOOR,
        "limit": 5,
        **_project_sql_params("pA"),
    }
    async with pg_sessionmaker() as session:
        await _apply_hnsw_scan_gucs(session)
        for guc in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
            await session.execute(text(f"SET LOCAL {guc} = off"))
        doc = (
            await session.execute(text(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}"), params)
        ).scalar_one()
    plan = json.loads(doc) if isinstance(doc, str) else doc

    scan = _find_node(plan[0]["Plan"], _FACT_INDEX)
    assert scan is not None, "the plan must use the HNSW index"
    assert "<=>" not in scan.get("Filter", "")
    removed = scan.get("Rows Removed by Filter", 0)
    assert removed < len(far) // 10, f"the scan must stop at LIMIT, removed {removed} rows"


async def _fresh_table(sm) -> None:
    """Remove what earlier tests left in the indexes, and count the rows.

    Deleted rows and old counts bring the costs of the two vector indexes close together.
    """
    async with sm() as session, session.begin():
        await session.execute(_NO_TIME_LIMIT)
        await session.execute(text("REINDEX TABLE session_memory"))
        await session.execute(text("ANALYZE session_memory"))


async def _explain(sm, sql: str, params: dict[str, Any]) -> dict[str, Any]:
    """The EXPLAIN plan of *sql* with the scan GUCs set and the non-index paths priced out."""
    async with sm() as session:
        await _apply_hnsw_scan_gucs(session)
        for guc in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
            await session.execute(text(f"SET LOCAL {guc} = off"))
        doc = (await session.execute(text(f"EXPLAIN (FORMAT JSON) {sql}"), params)).scalar_one()
    plan = json.loads(doc) if isinstance(doc, str) else doc
    return plan[0]["Plan"]


@pytest.mark.parametrize("builder", ["dense", "nearest", "chunks"])
async def test_each_builder_plans_on_its_half_precision_index_and_the_chunk_builder_does_not(
    pg_sessionmaker, user_id, builder
) -> None:
    rng = random.Random(20261119)
    query = _unit(rng)
    await _seed(
        pg_sessionmaker,
        user_id,
        # Most rows are not facts, so the fact index is clearly the cheaper one for the fact search.
        [
            {"vec": _unit(rng), "tier": tier, "project": "pA"}
            for tier in ("semantic", "working", "working", "working")
            for _ in range(100)
        ],
    )
    await _fresh_table(pg_sessionmaker)
    scope = {"qvec": _pgvector_literal(query), "user_id": user_id, "emb_model": _MODEL}
    project = _project_sql_params("pA")
    sql, params = {
        "dense": (
            _build_dense_search_sql(VECTOR_DIM, None, "pA", user_id=user_id),
            {**scope, "limit": 5, **project},
        ),
        "nearest": (
            _build_nearest_semantic_facts_sql(VECTOR_DIM, None, "pA", user_id=user_id),
            {**scope, "limit": 5, "min_similarity": _FLOOR, **project},
        ),
        "chunks": (
            _build_dense_search_chunks_sql(VECTOR_DIM, "pA", user_id=user_id),
            {**scope, "fanout": 50, "limit": 5, **project},
        ),
    }[builder]

    plan = await _explain(pg_sessionmaker, sql, params)

    used = [name for name in (_HNSW_INDEX, _FACT_INDEX) if _find_node(plan, name) is not None]
    expected = {"dense": [_HNSW_INDEX], "nearest": [_HNSW_INDEX]}
    assert used == expected.get(builder, [])


@pytest.mark.parametrize(
    ("tiers", "index"),
    [
        (_DEFAULT_TIERS, _FACT_INDEX),
        (("semantic",), _FACT_INDEX),
        (("procedural",), _FACT_INDEX),
        (("semantic", "episodic"), _HNSW_INDEX),
        (None, _HNSW_INDEX),
    ],
    ids=["default", "semantic", "procedural", "with-episodic", "no-tier"],
)
async def test_a_fact_search_above_the_cap_plans_on_the_index_that_its_tiers_allow(
    pg_sessionmaker, user_id, monkeypatch, tiers, index
) -> None:
    rng = random.Random(20261223)
    query = _unit(rng)
    await _seed(
        pg_sessionmaker,
        user_id,
        [
            {"vec": _unit(rng), "tier": tier, "project": "pA"}
            for tier in ("semantic", "procedural", "episodic", "working", "working", "working")
            for _ in range(60)
        ],
    )
    await _fresh_table(pg_sessionmaker)
    monkeypatch.setenv("MEMORY_DENSE_EXACT_MAX_ROWS", "1")
    get_memory_settings.cache_clear()
    tier_filter = None if tiers is None else _tier_list(tiers)
    params = {
        "qvec": _pgvector_literal(query),
        "user_id": user_id,
        "emb_model": _MODEL,
        "limit": 5,
        **_project_sql_params("pA"),
    }

    async with pg_sessionmaker() as session:
        exact = await prefer_exact_scan(
            session, user_id=user_id, project="pA", tier_filter=tier_filter
        )
    sql = _build_nearest_semantic_facts_sql(
        VECTOR_DIM, tier_filter, "pA", user_id=user_id, exact=exact
    )
    params["min_similarity"] = _FLOOR
    plan = await _explain(pg_sessionmaker, sql, params)

    assert exact is False
    assert [name for name in (_HNSW_INDEX, _FACT_INDEX) if _find_node(plan, name)] == [index]


# --- revision 0025_facts_hnsw_index ------------------------------------------------------------

_PARENT = "0024_recall_total"
_REVISION = "0025_facts_hnsw_index"
_INDEX_STATE = (
    "SELECT i.indisvalid, i.indisready, c.oid::int, pg_get_indexdef(i.indexrelid) FROM pg_index i "
    "JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = 'ix_session_memory_facts_hnsw_half'"
)
_CREATE_BY_HAND = (
    "CREATE INDEX CONCURRENTLY ix_session_memory_facts_hnsw_half ON session_memory USING hnsw "
    "((embedding::halfvec(384)) halfvec_cosine_ops) "
    "WHERE \"isLatest\" IS TRUE AND tier IN ('semantic', 'procedural')"
)
_SEED_FACTS = (
    'INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, embedding) '
    "SELECT 'u1', '2026-01-01T00:00:00Z', 'fact', 'row ' || g, '2026-01-01T00:00:00Z', 'semantic', "
    "('[' || array_to_string(ARRAY(SELECT random() FROM generate_series(1, 384)), ',') || "
    "']')::vector FROM generate_series(1, {rows}) g"
)


@pytest.fixture
def fact_bed() -> Iterator[str]:
    """A scratch database at the parent revision, with 200 fact rows."""
    name = f"mtfact_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", _PARENT)
        _execute(_url(name), _SEED_FACTS.format(rows=200))
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_the_fact_index_revision_goes_up_down_and_up_again(fact_bed) -> None:
    assert _fetch(fact_bed, _INDEX_STATE) == []

    _migrate(fact_bed, "upgrade", _REVISION)

    assert _version(fact_bed) == _REVISION
    ((valid, ready, oid, definition),) = _fetch(fact_bed, _INDEX_STATE)
    assert valid and ready
    assert "((embedding)::halfvec(384)) halfvec_cosine_ops" in definition
    assert '"isLatest" IS TRUE' in definition and "semantic" in definition

    _migrate(fact_bed, "stamp", _PARENT)
    _migrate(fact_bed, "upgrade", _REVISION)
    assert _fetch(fact_bed, _INDEX_STATE)[0][2] == oid, "a second run keeps the valid index"

    _migrate(fact_bed, "downgrade", _PARENT)
    assert _version(fact_bed) == _PARENT
    assert _fetch(fact_bed, _INDEX_STATE) == []
    assert _fetch(fact_bed, "SELECT count(*) FROM session_memory") == [(200,)]

    _migrate(fact_bed, "upgrade", _REVISION)
    assert [row[:2] for row in _fetch(fact_bed, _INDEX_STATE)] == [(True, True)]


async def test_the_fact_index_revision_replaces_an_invalid_leftover(fact_bed) -> None:
    writer, builder = await asyncio.gather(*(asyncpg.connect(**_dsn(fact_bed)) for _ in range(2)))
    try:
        transaction = writer.transaction()
        await transaction.start()
        await writer.execute(_SEED_FACTS.format(rows=1))
        await builder.execute("SET lock_timeout = '300ms'")
        with pytest.raises(asyncpg.LockNotAvailableError):
            await builder.execute(_CREATE_BY_HAND)
        await transaction.rollback()
    finally:
        await asyncio.gather(writer.close(), builder.close())
    assert [row[0] for row in _fetch(fact_bed, _INDEX_STATE)] == [False]

    await asyncio.to_thread(_migrate, fact_bed, "upgrade", _REVISION)

    assert [row[:2] for row in _fetch(fact_bed, _INDEX_STATE)] == [(True, True)]


async def test_a_write_goes_on_while_the_fact_index_builds(fact_bed) -> None:
    """An open write holds the build back. A blocking build would then queue each later write."""
    older, writer, watcher = await asyncio.gather(
        *(asyncpg.connect(**_dsn(fact_bed)) for _ in range(3))
    )
    build: asyncio.Task[None] | None = None
    try:
        transaction = older.transaction()
        await transaction.start()
        await older.execute(_SEED_FACTS.format(rows=1))
        build = asyncio.create_task(asyncio.to_thread(_migrate, fact_bed, "upgrade", _REVISION))

        async def build_waits() -> bool:
            return bool(
                await watcher.fetchval(
                    "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
                    "AND query LIKE 'CREATE INDEX%' AND wait_event_type = 'Lock'"
                )
            )

        await _wait_until(build_waits, "the index build to wait for the open write")
        await writer.execute("SET lock_timeout = '2s'")
        await writer.execute(_SEED_FACTS.format(rows=1))
        await transaction.commit()
        await build
    finally:
        await asyncio.gather(older.close(), writer.close(), watcher.close())
        if build is not None:
            await asyncio.gather(build, return_exceptions=True)

    assert [row[:2] for row in _fetch(fact_bed, _INDEX_STATE)] == [(True, True)]
    assert _fetch(fact_bed, "SELECT count(*) FROM session_memory") == [(202,)]


_TS = "2026-07-11T00:00:00.000Z"


def _mem_row(index: int, owner: str, content: str = "storage engine") -> dict:
    return {
        "sessionContentId": index,
        "userId": owner,
        "sessionId": f"s{index}",
        "ts": _TS,
        "role": "user",
        "content": content,
        "embedding": None,
        "importance": None,
        "concepts": None,
        "enrichedAt": _TS,
    }


async def _seed_concepts(
    sm, owner: str, postings: dict[str, int]
) -> tuple[int, dict[str, list[int]]]:
    """One seed row that posts every concept, plus ``total - 1`` extra rows for each concept."""
    rows = [_mem_row(1, owner)]
    owners: list[str] = []
    for concept, total in postings.items():
        for _ in range(total - 1):
            rows.append(_mem_row(len(rows) + 1, owner))
            owners.append(concept)
    async with sm() as session:
        ids = await insert_memories(session, rows)
        seed_id, extra_ids = ids[0], ids[1:]
        posters: dict[str, list[int]] = {concept: [] for concept in postings}
        links = [{"memoryId": seed_id, "concept": c, "userId": owner} for c in postings]
        for memory_id, concept in zip(extra_ids, owners, strict=True):
            posters[concept].append(memory_id)
            links.append({"memoryId": memory_id, "concept": concept, "userId": owner})
        await insert_concepts(session, links)
        await session.commit()
    return seed_id, posters


async def _hold_table_lock(
    url: str, *tables: str
) -> tuple[asyncpg.Connection, asyncpg.connection.transaction.Transaction]:
    conn = await asyncpg.connect(**_dsn(url))
    transaction = conn.transaction()
    await transaction.start()
    for table in tables:
        await conn.execute(f"LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE")
    return conn, transaction


async def test_the_capped_postings_statement_marks_the_hubs_on_postgresql(
    pg_sessionmaker, user_id, monkeypatch
) -> None:
    monkeypatch.setattr(sm_repo, "_CONCEPT_HUB_MAX_POSTINGS", 3)
    counts = {"rare": 2, "at_limit": 3, "over_limit": 4, "big_hub": 9}
    seed_id, posters = await _seed_concepts(pg_sessionmaker, user_id, counts)

    results = await concept_search(pg_sessionmaker, user_id=user_id, seed_memory_ids=[seed_id])

    expected = sorted(m for c, ids in posters.items() if counts[c] <= 3 for m in ids)
    assert sorted(mid for mid, _ in results) == expected


async def test_all_hub_seed_set_keeps_the_three_rarest_on_postgresql(
    pg_sessionmaker, user_id, monkeypatch
) -> None:
    monkeypatch.setattr(sm_repo, "_CONCEPT_HUB_MAX_POSTINGS", 1)
    counts = {"c_busiest": 6, "c_third": 4, "c_rarest": 2, "c_busy": 5, "c_second": 3}
    seed_id, posters = await _seed_concepts(pg_sessionmaker, user_id, counts)

    results = await concept_search(pg_sessionmaker, user_id=user_id, seed_memory_ids=[seed_id])

    expected = sorted(m for c in ("c_rarest", "c_second", "c_third") for m in posters[c])
    assert sorted(mid for mid, _ in results) == expected


async def test_a_real_statement_timeout_empties_the_lexical_and_the_concept_leg(
    pg_sessionmaker, user_id, migrated_url, monkeypatch
) -> None:
    monkeypatch.setattr(sm_repo, "_RECALL_SIDE_LEG_TIMEOUT_MS", 150)
    seed_id, _ = await _seed_concepts(pg_sessionmaker, user_id, {"shared": 2})
    sm_repo._last_leg_timeout_log_bucket.clear()
    conn, transaction = await _hold_table_lock(migrated_url, "session_memory", "memory_concept")
    try:
        lexical, concept = await asyncio.gather(
            lexical_search(pg_sessionmaker, user_id=user_id, query="storage engine"),
            concept_search(pg_sessionmaker, user_id=user_id, seed_memory_ids=[seed_id]),
        )
    finally:
        await transaction.rollback()
        await conn.close()

    assert lexical == []
    assert concept == []
    assert set(sm_repo._last_leg_timeout_log_bucket) == {"lexical", "concept"}

    assert await lexical_search(pg_sessionmaker, user_id=user_id, query="storage engine")
    assert await concept_search(pg_sessionmaker, user_id=user_id, seed_memory_ids=[seed_id])


# --- the recall limits -----------------------------------------------------------------------------

_LIMIT_ROWS = """
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, project,
                            "isLatest", "originClass", "sessionKind")
SELECT :user_id, '2026-01-01T00:00:00Z', 'fact', :content, '2026-01-01T00:00:00Z', :tier,
       :project, :latest, :origin, :kind
FROM generate_series(1, :count)
RETURNING id
"""
_FREQUENT = "quibblex quibblex quibblex quibblex"
_ONCE = "one quibblex among several other plain words of a longer note"


def _setting(monkeypatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    get_memory_settings.cache_clear()


async def _add(
    sm,
    owner: str,
    content: str = _ONCE,
    *,
    tier: str = "semantic",
    project: str = "/p",
    hidden: bool = False,
    count: int = 5,
) -> set[int]:
    params = {"user_id": owner, "content": content, "tier": tier, "project": project}
    marker = {"latest": not hidden, "origin": None, "kind": None, "count": count}
    if hidden:
        marker |= {"origin": "agent", "kind": "subagent"}
    async with sm() as session, session.begin():
        rows = await session.execute(text(_LIMIT_ROWS), params | marker)
        return {row[0] for row in rows}


@pytest_asyncio.fixture
async def cap_rows(pg_sessionmaker, user_id):
    """Five old rows that rank high, five newer rows that rank low, then newer rows that each
    miss one filter."""
    other = f"{user_id}-other"
    old = await _add(pg_sessionmaker, user_id, _FREQUENT)
    new = await _add(pg_sessionmaker, user_id)
    await _add(pg_sessionmaker, other, count=10)
    await _add(pg_sessionmaker, user_id, project="/q", count=10)
    await _add(pg_sessionmaker, user_id, tier="episodic", count=10)
    await _add(pg_sessionmaker, user_id, hidden=True, count=10)
    yield old, new
    async with pg_sessionmaker() as session, session.begin():
        await session.execute(delete(SessionMemory).where(SessionMemory.userId == other))


@pytest.mark.parametrize(
    ("cap", "newest"), [("0", False), ("5", True), ("10", False)], ids=["off", "five", "ten"]
)
async def test_the_row_cap_ranks_the_newest_matching_rows(
    pg_sessionmaker, user_id, cap_rows, cap, newest, monkeypatch
) -> None:
    old, new = cap_rows
    _setting(monkeypatch, "MEMORY_LEXICAL_MAX_ROWS", cap)

    hits = await lexical_search(
        pg_sessionmaker,
        user_id=user_id,
        query="quibblex",
        limit=5,
        tiers=["semantic"],
        project="/p",
    )

    # A cap that lost a filter would fill its places with the newer rows that miss that filter.
    assert {memory_id for memory_id, _score in hits} == (new if newest else old)


async def test_the_row_cap_keeps_to_the_owners_of_the_recall(
    pg_sessionmaker, user_id, monkeypatch
) -> None:
    partner, stranger = f"{user_id}-partner", f"{user_id}-stranger"
    own = await _add(pg_sessionmaker, user_id)
    shared = await _add(pg_sessionmaker, partner)
    await _add(pg_sessionmaker, stranger, _FREQUENT, count=20)
    _setting(monkeypatch, "MEMORY_LEXICAL_MAX_ROWS", "10")

    async def found(owners: str | list[str]) -> set[int]:
        hits = await lexical_search(
            pg_sessionmaker, user_id=owners, query="quibblex", limit=50, project="/p"
        )
        return {memory_id for memory_id, _score in hits}

    try:
        assert await found(user_id) == own
        assert await found([user_id, partner]) == own | shared
    finally:
        async with pg_sessionmaker() as session, session.begin():
            owners = SessionMemory.userId.in_([partner, stranger])
            await session.execute(delete(SessionMemory).where(owners))


async def test_the_row_cap_sits_below_the_ranking(pg_sessionmaker, user_id, monkeypatch) -> None:
    await _add(pg_sessionmaker, user_id, count=60)
    _setting(monkeypatch, "MEMORY_LEXICAL_MAX_ROWS", "20")
    stmt, params = lexical_statement(
        "quibblex",
        limit=5,
        ownership=sm_repo._ownership_clause(user_id),
        filters=sm_repo._and_not_hidden_sql(),
    )
    params |= sm_repo._ownership_clause_params(user_id)

    async with pg_sessionmaker() as session:
        explain = text(f"EXPLAIN (ANALYZE, VERBOSE, FORMAT JSON) {stmt.text}")
        value = (await session.execute(explain, params)).scalar()
    root = (json.loads(value) if isinstance(value, str) else value)[0]["Plan"]

    nodes, inner = [root], []
    while nodes:
        node = nodes.pop()
        nodes.extend(node.get("Plans", []))
        if node is not root and node["Node Type"] == "Limit":
            inner.append(node)
    (capped,) = inner
    assert (root["Node Type"], capped["Actual Rows"]) == ("Limit", 20)
    assert "ts_rank_cd" in json.dumps(root) and "ts_rank_cd" not in json.dumps(capped)


_SLEEPING = text(
    "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
    "AND state = 'active' AND pid <> pg_backend_pid() AND query LIKE '%pg_sleep(30)%'"
)


async def _until_sleeping(sm, expected: int) -> None:
    async with asyncio.timeout(15):
        while True:
            async with sm() as session:
                if (await session.execute(_SLEEPING)).scalar() == expected:
                    return
            await asyncio.sleep(0.05)


@pytest.mark.parametrize("stop", ["cancel", "maximum"])
async def test_a_stopped_recall_ends_its_statement_on_the_server(
    pg_sessionmaker, user_id, stop, monkeypatch
) -> None:
    def sleeps(*_args: Any, **_kwargs: Any) -> tuple[Any, dict[str, Any]]:
        return text("SELECT 1 AS id, 1.0 AS rank FROM pg_sleep(30)"), {}

    monkeypatch.setattr(sm_repo, "lexical_statement", sleeps)
    monkeypatch.setattr(sm_repo, "_RECALL_SIDE_LEG_TIMEOUT_MS", 60_000)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    _setting(monkeypatch, "MEMORY_RECALL_MAX_MS", "5000" if stop == "maximum" else "0")

    task = asyncio.create_task(
        recall_mod.recall(pg_sessionmaker, user_id=user_id, query="quibblex")
    )
    await _until_sleeping(pg_sessionmaker, 1)
    if stop == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert await asyncio.wait_for(task, 20) == []

    await _until_sleeping(pg_sessionmaker, 0)
