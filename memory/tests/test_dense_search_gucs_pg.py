"""Tier-2 integration proof for the plans of the dense searches: scan settings and exact scan.

Runs ONLY against a live Postgres bed — skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set:

    MEMTRUNK_TEST_PG_DIRECT_URL   direct Postgres (no bouncer)   -> DATABASE_URL

It proves the one thing the SQLite/session-double Tier-1 suite (test_dense_search_sql.py)
cannot: that ``SET LOCAL`` really is TRANSACTION-scoped on Postgres, which is the entire
reason a session-level ``SET`` is forbidden here — under PgBouncer transaction pooling
the backend is un-pinned between transactions, so a GUC that outlived its transaction
would be applied to some other tenant's query and a GUC that didn't reach the transaction
at all would silently leave the dense leg untuned. The direct (un-bounced) DSN is what
makes the proof strong: ``pg_backend_pid()`` is asserted identical across the two
transactions, so the GUC's disappearance can only be transaction scoping — not the pool
handing back a different backend.

The second part proves the exact scan of a narrow scope. It migrates its own scratch database to
head. The exact plan returns the rows of a brute-force search in Python, the capped count picks the
plan at the cap with index-only scans, and a failed count costs no result.
"""

from __future__ import annotations

from memtrunk_memory.shared.settings import get_memory_settings
import json
import os
import random
import uuid
from collections.abc import Iterator
from typing import Any

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import text

from memtrunk_memory.ingestion.consolidation import _apply_worker_statement_timeout
from memtrunk_memory.repositories import dense_scope
from memtrunk_memory.repositories import session_memory as sm_repo
from memtrunk_memory.shared.platform.vector_type import VECTOR_DIM
from tests.test_migration_revisions_pg import _dsn, _execute, _migrate, _run, _url
from tests.test_nearest_semantic_facts_pg import _at_similarity, _cosine, _unit

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)


@pytest_asyncio.fixture
async def pg_sessionmaker(monkeypatch):
    """Point settings at the live bed and yield the memory sessionmaker, cleaned up after."""
    monkeypatch.setenv("DATABASE_URL", _DIRECT_URL)
    # Memory shares the bed's one database: these prove pool, lock and index behaviour, not the
    # two-database split.
    monkeypatch.setenv("MEMORY_DATABASE_URL", _DIRECT_URL)

    from memtrunk_memory.shared.platform import engine as db_engine
    from memtrunk_memory.shared.settings import get_memory_settings
    from memtrunk_memory.repositories.session_memory import reset_hnsw_capability_for_testing

    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    reset_hnsw_capability_for_testing()

    yield db_engine.get_memory_sessionmaker()

    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    reset_hnsw_capability_for_testing()
    get_memory_settings.cache_clear()


async def _scalar(session, sql: str):
    return (await session.execute(text(sql))).scalar()


async def test_set_local_ef_search_does_not_survive_its_transaction(pg_sessionmaker) -> None:
    from memtrunk_memory.repositories.session_memory import _apply_hnsw_scan_gucs

    configured = str(get_memory_settings().memory_hnsw_ef_search)

    async with pg_sessionmaker() as session:
        await _apply_hnsw_scan_gucs(session)
        inside = await _scalar(session, "SELECT current_setting('hnsw.ef_search', true)")
        first_pid = await _scalar(session, "SELECT pg_backend_pid()")
        await session.commit()

    async with pg_sessionmaker() as session:
        after = await _scalar(session, "SELECT current_setting('hnsw.ef_search', true)")
        second_pid = await _scalar(session, "SELECT pg_backend_pid()")

    assert inside == configured, "the GUC must reach the transaction that needs it"
    assert first_pid == second_pid, "same backend — otherwise this proves nothing about scoping"
    assert after != configured, "SET LOCAL must not leak into the next transaction"


async def test_iterative_scan_is_applied_when_the_bed_runs_pgvector_080_or_newer(
    pg_sessionmaker,
) -> None:
    from memtrunk_memory.repositories.session_memory import (
        _apply_hnsw_scan_gucs,
        _iterative_scan_supported,
        _pgvector_at_least,
    )

    async with pg_sessionmaker() as session:
        version = await _scalar(
            session, "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        )
        if not _pgvector_at_least(version, (0, 8)):
            pytest.skip(f"bed runs pgvector {version!r}; hnsw.iterative_scan needs >= 0.8.0")

        assert await _iterative_scan_supported(session) is True
        await _apply_hnsw_scan_gucs(session)
        assert await _scalar(session, "SELECT current_setting('hnsw.iterative_scan', true)") == (
            get_memory_settings().memory_hnsw_iterative_scan
        )


# --- the exact scan of a narrow scope ---------------------------------------------------------

_MODEL = "test-dense-scope-model"
_CAP = 200
_LIMIT = 12
_SEED = 20261223
_DEFAULT_TIERS = ("working", "episodic", "semantic", "procedural", "knowledge")
_FACT_TIERS = ("semantic", "procedural")
_SUBAGENT_CUTOFF = "2026-03-01T00:00:00Z"
_DIGESTED_CUTOFF = "2026-04-01T00:00:00Z"
_OLD, _NEW = "2026-01-01T00:00:00Z", "2026-05-01T00:00:00Z"
_INSERT = (
    'INSERT INTO session_memory ("userId", project, tier, role, ts, content, "enrichedAt", '
    '"sessionKind", "originClass", "isLatest", "knowledgeType", "embeddingModel", embedding) '
    "VALUES ($1, $2, $3, $4, $5, $6, $5, $7, $8, $9, $10, $11, $12::text::vector)"
)


def _query_vector() -> list[float]:
    return _unit(random.Random(_SEED))


def _rows(
    count: int,
    low: float,
    high: float,
    *,
    owner: str = "big",
    project: str | None = "narrow",
    tiers: tuple[str, ...] = ("working", "episodic", "semantic", "procedural"),
    role: str | None = None,
    **extra: Any,
) -> list[dict[str, Any]]:
    """*count* rows whose cosine with the query lies between *low* and *high*."""
    return [
        {
            "owner": owner,
            "project": project,
            "tier": tiers[i % len(tiers)],
            "role": role or ("user", "assistant", "fact")[i % 3],
            "ts": _NEW,
            "band": (low, high),
            **extra,
        }
        for i in range(count)
    ]


def _corpus() -> list[dict[str, Any]]:
    """Rows of four users. A row that a case must not return is nearer than the rows it returns."""
    hidden = {"latest": False, "origin": "agent", "kind": "subagent"}
    return [
        # The rows of the narrow scopes.
        *_rows(40, 0.20, 0.60),
        *_rows(20, 0.20, 0.55, project="linked"),
        *_rows(10, 0.35, 0.65, project=None, tiers=_FACT_TIERS),
        *_rows(3, 0.40, 0.45, project=None, tiers=("episodic",), knowledge="decision"),
        *_rows(25, 0.25, 0.65, owner="small"),
        *_rows(8, 0.25, 0.65, owner="small", project=None, tiers=_FACT_TIERS),
        *_rows(15, 0.20, 0.60, owner="peer"),
        # Retired facts: a recall reads them, a fact search does not.
        *_rows(4, 0.66, 0.69, tiers=_FACT_TIERS, latest=False),
        # Rows that the age cutoffs exclude.
        *_rows(5, 0.70, 0.72, tiers=("working",), kind="subagent", ts=_OLD),
        *_rows(5, 0.72, 0.75, tiers=("episodic",), role="user", ts=_OLD),
        # Rows that the default tiers, the hidden filter or the model filter exclude.
        *_rows(5, 0.76, 0.79, tiers=("agent_reported",), role="agent_reported"),
        *_rows(5, 0.94, 0.95, tiers=_FACT_TIERS, **hidden),
        *_rows(5, 0.95, 0.96, model="other-model"),
        *_rows(3, 0.0, 0.0, model=_MODEL, vector=False),
        # NULL-project rows that are not durable knowledge belong to no named project.
        *_rows(10, 0.85, 0.89, project=None, tiers=("working",)),
        # Another project of the same user. Its owner count is far above the cap.
        *_rows(585, 0.80, 0.93, project="wide", tiers=("working", "episodic", "semantic")),
        *_rows(15, 0.30, 0.50, project="wide", tiers=("procedural",)),
        # Another user with the same project keys.
        *_rows(30, 0.97, 0.98, owner="stranger"),
        *_rows(30, 0.98, 0.99, owner="stranger", project=None, tiers=_FACT_TIERS),
        *_rows(30, 0.99, 0.999, owner="stranger", project="linked"),
    ]


@pytest.fixture(scope="module")
def scope_bed() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """A scratch database at head that holds the corpus, with the ids of its rows."""
    name = f"mtscope_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        rng, query, used, rows = random.Random(_SEED + 1), _query_vector(), set(), _corpus()
        for index, row in enumerate(rows):
            low, high = row.pop("band")
            if row.pop("vector", True):
                # Distinct similarities, far enough apart that float4 rounding keeps the order.
                while (grid := rng.randrange(int(low * 100_000), int(high * 100_000))) in used:
                    pass
                used.add(grid)
                row["vec"] = _at_similarity(query, grid / 100_000, rng)
            row["content"] = f"row {index}"

        async def seed() -> dict[str, int]:
            connection = await asyncpg.connect(**_dsn(_url(name)))
            try:
                await connection.executemany(
                    _INSERT,
                    [
                        (
                            row["owner"],
                            row["project"],
                            row["tier"],
                            row["role"],
                            row["ts"],
                            row["content"],
                            row.get("kind"),
                            row.get("origin"),
                            row.get("latest", True),
                            row.get("knowledge"),
                            row.get("model", _MODEL),
                            sm_repo._pgvector_literal(row["vec"]) if "vec" in row else None,
                        )
                        for row in rows
                    ],
                )
                await connection.execute("VACUUM ANALYZE session_memory")
                stored = await connection.fetch("SELECT id, content FROM session_memory")
                return {record["content"]: record["id"] for record in stored}
            finally:
                await connection.close()

        ids = _run(seed)
        yield _url(name), [{**row, "id": ids[row["content"]]} for row in rows]
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def scope_sm(monkeypatch, scope_bed):
    """The memory sessionmaker of the scratch database, with the cap at ``_CAP``."""
    monkeypatch.setenv("MEMORY_DATABASE_URL", scope_bed[0])
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", scope_bed[0])
    monkeypatch.setenv("MEMORY_DENSE_EXACT_MAX_ROWS", str(_CAP))

    from memtrunk_memory.shared.platform import engine as db_engine

    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    sm_repo.reset_hnsw_capability_for_testing()

    yield db_engine.get_memory_sessionmaker()

    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    sm_repo.reset_hnsw_capability_for_testing()
    get_memory_settings.cache_clear()


@pytest.fixture
def choices(monkeypatch) -> list[bool]:
    """Record the plan that each search picked."""
    picked: list[bool] = []

    async def record(session: Any, **scope: Any) -> bool:
        picked.append(await dense_scope.prefer_exact_scan(session, **scope))
        return picked[-1]

    monkeypatch.setattr(sm_repo, "prefer_exact_scan", record)
    return picked


def _in_scope(row: dict[str, Any], project: str | list[str] | None) -> bool:
    if project is None:
        return True
    if project == []:
        return row["project"] is None
    keys = [project] if isinstance(project, str) else project
    durable = row["tier"] in _FACT_TIERS or (
        row.get("knowledge") is not None and row["tier"] != "agent_reported"
    )
    return row["project"] in keys or (row["project"] is None and durable)


def _aged_out(row: dict[str, Any], subagent: str | None, digested: str | None) -> bool:
    return (
        subagent is not None
        and row["tier"] == "working"
        and row.get("kind") == "subagent"
        and row["ts"] <= subagent
    ) or (
        digested is not None
        and row["tier"] == "episodic"
        and row["role"] in ("user", "assistant")
        and row["ts"] <= digested
    )


def _brute_force(
    rows: list[dict[str, Any]],
    *,
    owners: str | list[str],
    project: str | list[str] | None,
    tiers: tuple[str, ...] = _DEFAULT_TIERS,
    roles: tuple[str, ...] | None = None,
    subagent: str | None = None,
    digested: str | None = None,
    latest_only: bool = False,
) -> list[tuple[int, float]]:
    """The true nearest rows of the scope, as (id, cosine)."""
    wanted = [owners] if isinstance(owners, str) else owners
    query = _query_vector()
    scored = [
        (row["id"], _cosine(row["vec"], query))
        for row in rows
        if row["owner"] in wanted
        and "vec" in row
        and row.get("model", _MODEL) == _MODEL
        and row["tier"] in tiers
        and (roles is None or row["role"] in roles)
        and _in_scope(row, project)
        and not _aged_out(row, subagent, digested)
        and not (
            row.get("latest", True) is False
            and row.get("origin") == "agent"
            and row.get("kind") == "subagent"
            and row["tier"] in _FACT_TIERS
        )
        and (row.get("latest", True) or not latest_only)
    ]
    return sorted(scored, key=lambda pair: -pair[1])[:_LIMIT]


_CASES: dict[str, dict[str, Any]] = {
    "small-user": {"owners": "small", "project": "narrow"},
    "narrow-project-of-a-large-user": {"owners": "big", "project": "narrow"},
    "null-only": {"owners": "big", "project": []},
    "linked-projects": {"owners": "big", "project": ["narrow", "linked"]},
    "two-owners": {"owners": ["small", "peer"], "project": "narrow"},
    "tier-filter": {"owners": "big", "project": "wide", "tiers": ("procedural",)},
    "role-filter": {"owners": "big", "project": "narrow", "roles": ("user",)},
    "age-cutoffs": {
        "owners": "big",
        "project": "narrow",
        "subagent": _SUBAGENT_CUTOFF,
        "digested": _DIGESTED_CUTOFF,
    },
    "no-project-filter": {"owners": "small", "project": None},
}


@pytest.mark.parametrize("case", list(_CASES.values()), ids=list(_CASES))
async def test_the_exact_plan_returns_the_brute_force_rows(
    scope_sm, scope_bed, choices, case
) -> None:
    got = await sm_repo.dense_search(
        scope_sm,
        user_id=case["owners"],
        query_vector=_query_vector(),
        embedding_model=_MODEL,
        project=case["project"],
        tiers=case.get("tiers"),
        roles=case.get("roles"),
        subagent_working_before=case.get("subagent"),
        digested_raw_before=case.get("digested"),
        limit=_LIMIT,
    )

    expected = _brute_force(scope_bed[1], **case)
    assert choices == [True], "the scope must take the exact plan"
    assert len(expected) == _LIMIT
    assert [row_id for row_id, _ in got] == [row_id for row_id, _ in expected]
    assert [score for _, score in got] == pytest.approx([s for _, s in expected], abs=1e-5)


@pytest.mark.parametrize("name", ["narrow-project-of-a-large-user", "null-only", "linked-projects"])
async def test_the_exact_fact_searches_return_the_brute_force_rows(
    scope_sm, scope_bed, choices, name
) -> None:
    case = _CASES[name]
    scope = {"user_id": case["owners"], "query_vector": _query_vector(), "project": case["project"]}

    nearest = await sm_repo.nearest_semantic_facts(
        scope_sm, embedding_model=_MODEL, limit=_LIMIT, **scope
    )
    known = await sm_repo.top_known_facts(scope_sm, embedding_model=_MODEL, limit=_LIMIT, **scope)

    expected = _brute_force(scope_bed[1], **case, tiers=_FACT_TIERS, latest_only=True)
    content = {row["id"]: row["content"] for row in scope_bed[1]}
    assert choices == [True, True]
    assert expected
    assert [row["id"] for row in nearest] == [row_id for row_id, _ in expected]
    assert [row["content"] for row in known] == [content[row_id] for row_id, _ in expected]


def _plan_nodes(node: dict[str, Any]) -> list[dict[str, Any]]:
    return [node, *(found for child in node.get("Plans", []) for found in _plan_nodes(child))]


async def _plan_of(session: Any, explain: str, sql: str, params: dict[str, Any]) -> list[dict]:
    doc = (await session.execute(text(f"EXPLAIN ({explain}) {sql}"), params)).scalar_one()
    plan = json.loads(doc) if isinstance(doc, str) else doc
    return _plan_nodes(plan[0]["Plan"])


@pytest.mark.parametrize("builder", ["dense", "nearest", "top_known"])
async def test_the_exact_statement_uses_no_vector_index(scope_sm, builder) -> None:
    sql = {
        "dense": lambda: sm_repo._build_dense_search_sql(
            VECTOR_DIM, list(_FACT_TIERS), "narrow", user_id="big", exact=True
        ),
        "nearest": lambda: sm_repo._build_nearest_semantic_facts_sql(
            VECTOR_DIM, list(_FACT_TIERS), "narrow", user_id="big", exact=True
        ),
        "top_known": lambda: sm_repo._build_top_known_facts_sql(
            VECTOR_DIM, "narrow", user_id="big", exact=True
        ),
    }[builder]()
    params = {
        "qvec": sm_repo._pgvector_literal(_query_vector()),
        "emb_model": _MODEL,
        "limit": _LIMIT,
        "user_id": "big",
        "project": "narrow",
        **({"min_similarity": 0.0} if builder == "nearest" else {}),
    }
    async with scope_sm() as session:
        # An index order by the distance would win now, if one could serve this statement.
        for guc in ("enable_seqscan", "enable_sort"):
            await session.execute(text(f"SET LOCAL {guc} = off"))
        nodes = await _plan_of(session, "FORMAT JSON", sql, params)

    assert [n["Index Name"] for n in nodes if "hnsw" in n.get("Index Name", "")] == []
    assert any(n["Node Type"] == "Sort" for n in nodes)


@pytest_asyncio.fixture
async def cap_owner(scope_sm):
    """A user with 5 rows and 3 global durable rows for project ``p``, plus rows outside it."""
    owner = f"cap-{uuid.uuid4().hex}"
    rows = [("p", "working", True)] * 5 + [(None, "semantic", True)] * 3
    rows += [(None, "semantic", False)] * 2 + [(None, "working", True)] * 4
    rows += [("q", "procedural", True)] * 4
    async with scope_sm() as session:
        for project, tier, latest in rows:
            await session.execute(
                text(
                    'INSERT INTO session_memory ("userId", project, tier, "isLatest", ts, role, '
                    "content, \"enrichedAt\") VALUES (:u, :p, :t, :l, :ts, 'user', 'c', :ts)"
                ),
                {"u": owner, "p": project, "t": tier, "l": latest, "ts": _NEW},
            )
        await session.commit()
    yield owner
    async with scope_sm() as session:
        await session.execute(text('DELETE FROM session_memory WHERE "userId" = :u'), {"u": owner})
        await session.commit()


@pytest.mark.parametrize(
    ("project", "tiers", "rows"),
    [
        ("p", None, 8),
        (["p", "q"], None, 12),
        ([], None, 9),
        (None, None, 18),
        ("p", ["procedural"], 4),
        ("p", ["semantic", "procedural"], 8),
    ],
    ids=["named", "linked", "null-only", "no-filter", "one-tier", "two-tiers"],
)
async def test_a_scope_of_cap_rows_is_exact_and_one_more_row_is_not(
    scope_sm, cap_owner, monkeypatch, project, tiers, rows
) -> None:
    async def choose(cap: int) -> bool:
        monkeypatch.setenv("MEMORY_DENSE_EXACT_MAX_ROWS", str(cap))
        get_memory_settings.cache_clear()
        async with scope_sm() as session:
            return await dense_scope.prefer_exact_scan(
                session, user_id=cap_owner, project=project, tier_filter=tiers
            )

    assert await choose(rows) is True
    assert await choose(rows - 1) is False


async def test_the_count_reads_indexes_only_and_stops_at_the_cap(scope_sm, scope_bed) -> None:
    owner = f"count-{uuid.uuid4().hex}"
    seed = (
        'INSERT INTO session_memory ("userId", project, tier, ts, role, content, "enrichedAt") '
        "SELECT {owner}, CASE WHEN g % 4 = 0 THEN NULL ELSE 'p' END, "
        "CASE WHEN g % 2 = 0 THEN 'semantic' ELSE 'procedural' END, '2026-01-01T00:00:00Z', "
        "'user', 'c', '2026-01-01T00:00:00Z' FROM generate_series(1, {rows}) g"
    )
    _execute(scope_bed[0], seed.format(owner=f"'{owner}'", rows=4000))
    _execute(scope_bed[0], seed.format(owner="'other-' || (g % 40)", rows=40_000))
    try:
        _execute(scope_bed[0], "VACUUM ANALYZE session_memory")
        sql = dense_scope._build_scope_count_sql(owner, "p", ["procedural"])
        params = {"count_limit": 101, "user_id": owner, "project": "p"}
        async with scope_sm() as session:
            nodes = await _plan_of(session, "ANALYZE, FORMAT JSON", sql, params)
    finally:
        _execute(
            scope_bed[0],
            "DELETE FROM session_memory WHERE ts = '2026-01-01T00:00:00Z' "
            f"AND content = 'c' AND (\"userId\" = '{owner}' OR \"userId\" LIKE 'other-%')",
        )

    scans = [n for n in nodes if "Relation Name" in n]
    assert len(scans) == 3, "own rows, global durable rows and the tier count"
    assert {n["Node Type"] for n in scans} == {"Index Only Scan"}
    assert [n["Actual Rows"] for n in nodes if n["Node Type"] == "Limit"] == [101, 101, 101]


async def test_a_failed_count_falls_back_to_the_index_and_the_search_returns_rows(
    scope_sm, choices, monkeypatch
) -> None:
    monkeypatch.setattr(
        dense_scope,
        "_build_scope_count_sql",
        lambda *scope: "SELECT 1 / (:count_limit - :count_limit) > 0",
    )

    got = await sm_repo.dense_search(
        scope_sm,
        user_id="big",
        query_vector=_query_vector(),
        embedding_model=_MODEL,
        project="narrow",
        limit=_LIMIT,
    )

    assert choices == [False]
    assert got


async def test_the_count_savepoint_keeps_the_worker_statement_timeout(scope_sm) -> None:
    async with scope_sm() as session:
        await _apply_worker_statement_timeout(session, 120_000)
        await dense_scope.prefer_exact_scan(
            session, user_id="big", project="narrow", tier_filter=None
        )
        assert (
            await _scalar(session, "SELECT setting FROM pg_settings WHERE name='statement_timeout'")
            == "120000"
        )
