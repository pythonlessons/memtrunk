"""Live-PostgreSQL proof that the filtered read never runs a generic plan.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set.

PgBouncer in transaction mode lets one connection reuse one prepared statement for every
execution of the same query text. After five executions PostgreSQL may switch such a statement to
a generic plan. In a generic plan ``tier`` and the trim string are parameters, so the planner
cannot match the partial md5 index.

Each test uses a scratch database with 160,000 ``session_memory`` rows for 150 users and 100
projects, so the generic plan estimates few rows and wins the cost race. The partial index is
built after the last ANALYZE, so its expression has no statistics, as on a live table. The tests
show that the switch happens without the pin and that ``_custom_plan`` stops it.

The module also proves that a delete of the memory graph and ``entities prune`` get no generic
plan for a query over an id set. Those cases run on a migrated scratch database of their own.

The engine of the service sets ``prepared_statement_cache_size = 0`` and unique statement names
(``shared/platform/engine.py``), so a statement of the service never repeats. To reproduce the
reuse of a pooler, the tests use a plain asyncpg engine with the SQLAlchemy statement cache on.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name
from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

import asyncpg
import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from memtrunk_memory.ingestion import entity_cleanup
from memtrunk_memory.repositories import graph
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.repositories.session_memory import get_semantic_facts
from tests import session_erase_support as support
from tests.graph_pg_support import new_user, seed
from tests.test_entity_orphan_cleanup import _entity, _relation, _store
from tests.test_migration_revisions_pg import (  # noqa: F401 (fixtures)
    _dsn,
    _execute,
    _migrate,
    _url,
    pytestmark,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

_PARENT = "0021_drop_mention_entityid_index"
_REVISION = "c9e4a7b2d158"
_INDEX = "ix_session_memory_latest_semantic_text_md5"
_ROWS = 200_000
_CLAIMS = ["A1B2" * 8 + " " + "C3D4" * 8, "a claim that no row holds"]
_FILL = f"""
INSERT INTO session_memory ("userId", "sessionId", ts, role, content, importance, "enrichedAt", tier,
                            "isLatest", project)
SELECT u, 's' || (k % 500), '2026-12-01T00:00:00.000Z', 'assistant',
       CASE WHEN k = 10 AND tier = 'semantic' AND latest THEN '{"a1b2" * 8} {"c3d4" * 8}'
            ELSE md5(k::text) || ' ' || md5((k + 1)::text) END,
       0.5, '2026-12-01T00:00:00.000Z', tier, latest, project
FROM (
    SELECT k, 'u1' AS u, 'semantic' AS tier, true AS latest,
           CASE WHEN k <= 22000 THEN 'p1' WHEN k <= 29200 THEN 'p2' WHEN k <= 34400 THEN 'p3'
                ELSE 'p' || (4 + k % 97) END AS project
    FROM generate_series(1, 40000) AS k
  UNION ALL
    SELECT 100000 + k, 'u' || (2 + k % 150), 'semantic', true, 'p' || (1 + k % 100)
    FROM generate_series(1, 10000) AS k
  UNION ALL
    SELECT 200000 + k, CASE WHEN k % 2 = 0 THEN 'u1' ELSE 'u' || (2 + k % 150) END,
           (ARRAY['semantic', 'working', 'episodic', 'knowledge'])[1 + k % 4], k % 3 = 0,
           CASE WHEN k % 40 = 0 THEN NULL WHEN k % 2 = 0 THEN 'p' || (1 + k % 3)
                ELSE 'p' || (1 + k % 100) END
    FROM generate_series(1, 110000) AS k
) AS plan
"""
_BTRIM_STATEMENTS = "statement LIKE '%btr' || 'im%'"


@pytest.fixture(scope="module")
def scratch_url() -> Iterator[str]:
    """A database with the schema up to the parent revision, filled and analysed, whose
    expression index is built AFTER the last ANALYZE, as when a revision runs on a live table."""
    admin = _url("postgres")
    # Each test worker builds its own copy, so the name must differ between them.
    name = f"mtplan_{uuid.uuid4().hex[:10]}"
    _execute(admin, f'CREATE DATABASE "{name}"')
    url = _url(name)
    try:
        _migrate(url, "upgrade", _PARENT)
        _execute(url, _FILL)
        _execute(url, "ANALYZE session_memory")
        _migrate(url, "upgrade", _REVISION)
        yield url
    finally:
        _execute(admin, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@asynccontextmanager
async def _reused_session(url: str) -> Any:
    """One kept connection that reuses its prepared statements, as a pooler does."""
    engine = create_async_engine(url, pool_size=1, max_overflow=0)
    try:
        async with AsyncSession(engine) as session:
            yield session
    finally:
        await engine.dispose()


async def _read_once(session: AsyncSession) -> list[dict[str, Any]]:
    rows = await get_semantic_facts(
        None, user_id="u1", project="p1", texts=_CLAIMS, session=session
    )  # type: ignore[arg-type]
    await session.rollback()
    return rows


async def _run_reads(url: str, executions: int) -> dict[str, int]:
    async with _reused_session(url) as session:
        for _ in range(executions):
            assert len(await _read_once(session)) == 1
        connection = await session.connection()
        raw = await connection.get_raw_connection()
        row = await raw.driver_connection.fetchrow(  # type: ignore[union-attr]
            "SELECT sum(custom_plans) AS custom_plans, sum(generic_plans) AS generic_plans "
            f"FROM pg_prepared_statements WHERE {_BTRIM_STATEMENTS}"
        )
    return {"custom_plans": int(row["custom_plans"]), "generic_plans": int(row["generic_plans"])}


async def test_ten_executions_through_a_reused_prepared_statement_never_run_a_generic_plan(
    scratch_url: str,
) -> None:
    assert await _run_reads(scratch_url, 10) == {"custom_plans": 10, "generic_plans": 0}


@contextmanager
def _without_the_pin(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    @asynccontextmanager
    async def no_pin(_session: Any) -> Any:
        yield

    monkeypatch.setattr(repo, "_custom_plan", no_pin)
    yield


async def test_negative_control_without_the_pin_the_statement_switches_to_a_generic_plan(
    scratch_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The proof above is empty if the statement never switches without the pin."""
    with _without_the_pin(monkeypatch):
        counts = await _run_reads(scratch_url, 10)

    assert counts["generic_plans"] > 0


def _sql_literal(value: Any) -> str:
    if isinstance(value, list):
        return "ARRAY[" + ", ".join(_sql_literal(item) for item in value) + "]::text[]"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int | float):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


async def _captured_read(url: str) -> tuple[str, tuple[Any, ...]]:
    """The SELECT of the real read, with its bound values."""
    sent: list[tuple[str, tuple[Any, ...]]] = []
    async with _reused_session(url) as session:
        sync_engine = session.bind.sync_engine  # type: ignore[union-attr]

        def hook(conn, cursor, statement, parameters, context, executemany) -> None:  # noqa: ANN001
            if statement.lstrip().startswith("SELECT") and "btrim" in statement:
                sent.append((statement, tuple(parameters)))

        event.listen(sync_engine, "before_cursor_execute", hook)
        await _read_once(session)
    return sent[0]


async def _plan_at_execution(url: str, pinned: bool, execution: int) -> dict[str, Any]:
    """The plan of the *execution*-th run of the prepared read, with or without the pin."""
    statement, params = await _captured_read(url)
    call = f"EXECUTE q({', '.join(map(_sql_literal, params))})"
    connection = await asyncpg.connect(**_dsn(url))
    try:
        await connection.execute(f"PREPARE q AS {statement}")
        for _ in range(execution - 1):
            await connection.execute(call)
        if pinned:
            await connection.execute("SET plan_cache_mode = force_custom_plan")
        text_plan = await connection.fetchval(f"EXPLAIN (COSTS OFF, FORMAT JSON) {call}")
    finally:
        await connection.close()
    return json.loads(text_plan)[0]["Plan"]


def _index_names(plan: dict[str, Any]) -> set[str]:
    found = {plan["Index Name"]} if "Index Name" in plan else set()
    for child in plan.get("Plans", []):
        found |= _index_names(child)
    return found


@pytest.mark.parametrize("execution", [7, 10])
async def test_a_pinned_run_plans_on_the_text_index_and_an_unpinned_run_does_not(
    scratch_url: str, execution: int
) -> None:
    pinned = await _plan_at_execution(scratch_url, True, execution)
    unpinned = await _plan_at_execution(scratch_url, False, execution)

    assert _INDEX in _index_names(pinned)
    assert _INDEX not in _index_names(unpinned)


async def test_a_delete_on_a_connection_that_keeps_statements_gets_no_generic_plan(
    pg_sessionmaker, migrated_url: str
):
    user = new_user()
    await support.add_relations(*(support.relation(user, [n]) for n in range(1, 501)))
    engine = create_async_engine(migrated_url)  # it keeps its prepared statements
    settings: list[str] = []

    def record(conn, cursor, statement, *_args) -> None:
        if "force_custom_plan" in statement:
            settings.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", record)
    try:
        async with AsyncSession(engine) as session, session.begin():
            await session.execute(text("SET LOCAL statement_timeout = 5000"))
            # Small sets first, on ids that no relation names. The large set comes last.
            for run in range(8):
                assert await graph.close_delete(session, {user: [10**9 + run]}, ()) == 0
            settings.clear()
            assert await graph.close_delete(session, {user: range(1, 150_001)}, ()) == 500
            # One time for the look and for the release of one delete.
            assert len(settings) == 1
            # The pattern is a parameter, so that this statement does not match itself.
            plans = text(
                "SELECT generic_plans, custom_plans FROM pg_prepared_statements "
                "WHERE statement LIKE :pattern"
            )
            found = await session.execute(plans, {"pattern": "%json_array_elements%LIMIT%"})
            (runs,) = found.all()
    finally:
        await engine.dispose()

    assert tuple(runs) == (0, 9)


@pytest.fixture
def unplanned(pg_sessionmaker) -> list[str]:
    """Each id set query that runs before its transaction has ``plan_cache_mode`` set."""
    planned: list[bool] = []
    found: list[str] = []

    def begin(conn) -> None:
        planned.clear()

    def record(conn, cursor, statement, *_args) -> None:
        if "force_custom_plan" in statement:
            planned.append(True)
        elif not planned and ("unnest(" in statement or "json_array_elements(" in statement):
            found.append(statement)

    engine = pg_sessionmaker.kw["bind"].sync_engine
    event.listen(engine, "begin", begin)
    event.listen(engine, "before_cursor_execute", record)
    return found


@pytest.mark.parametrize("delete", [False, True], ids=["count", "delete"])
async def test_the_cleanup_plans_each_id_set_query_with_its_values(
    pg_sessionmaker, unplanned, delete
):
    user = new_user()
    memory_id, _, _ = await seed(user)
    dead, idle = await _store(_entity("dead", user_id=user), _entity("idle", user_id=user))
    await _store(_relation(dead, idle, memory_id + 1_000_000, user_id=user))

    (result,) = await entity_cleanup.prune(pg_sessionmaker, users=[user], delete=delete)

    assert (result.relations, result.entities) == (1, 2)
    assert unplanned == []


async def test_the_session_erase_plans_each_id_set_query_with_its_values(
    pg_sessionmaker, unplanned
):
    user = new_user()
    (memory_id,) = await support.add(support.memory(user))
    await support.add_relations(support.relation(user, [memory_id]))

    counts = await support.erase(user)

    assert (counts["session_memory"], counts["memory_relation"]) == (1, 1)
    assert unplanned == []
