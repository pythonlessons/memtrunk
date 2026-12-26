"""Tier-2 live-PostgreSQL proof of memory's data-bearing revisions (0004, 0006, 0008, 0009, 0011, 0012, 0013, 0014, 0015, 0016, 0017, 0018, 0019, 0020, 0021, 0022) and the chain.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set:

    MEMTRUNK_TEST_PG_DIRECT_URL   direct Postgres (no bouncer), a superuser role that may CREATE
                                  DATABASE and an EVENT TRIGGER (the pgvector CI image's user is)

The SQLite suite cannot run these revisions (the history is PostgreSQL-only), and the DB-free chain
tests of the host application record calls against a fake ``op``. Here each
revision runs on a real server, built from the previous revision with rows already in place. The bed
is never touched beyond the scratch databases this module creates and drops: one template migrated
to 0003, cloned per test.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import asyncpg
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import event, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from memtrunk_memory.admin import reads
from memtrunk_memory.repositories import recall_total, session_memory, stats
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryDedupLabel,
    SessionMemoryArchive,
    SubagentTurnFactRun,
)
from memtrunk_memory.shared.platform.migrations import make_memory_alembic_config
from memtrunk_memory.shared.settings import get_memory_settings
from tests.overview_counts_support import (
    FLOOR,
    old_awaiting_embedding_counts,
    old_enrichment_backlog,
    seed_mixed_turns,
)

T = TypeVar("T")

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

_FALLBACK = "0003_instance_fallback"
_SAMPLING_DESIGN = "0004_usefulness_sampling_design"
_TOOL_EXCERPT = "0005_usefulness_tool_excerpt"
_LABEL_TOOL_RESULTS = "0006_label_tool_results_only"
_INJECTION_QUERY = "0007_memory_injection_query"
_ADMIN_LAYERS = "0008_admin_memory_layers"
_JUDGEMENT_NULLABLE = "0009_judgement_columns_nullable"
_JUDGE_PROJECT = "0010_judge_project_state"
_HALFVEC = "0011_halfvec_parent_hnsw"
_HALF_INDEX = "ix_session_memory_embedding_hnsw_half"
_PLAIN_INDEX = "ix_session_memory_embedding_hnsw"
_RELAXED = ("memoryId", "digestId", "memoryChars", "requestChars", "replyChars", "followupChars")
_COVERAGE_CHECK = "ck_memory_usefulness_label_coverageReason"
_OLD_COVERAGE_REASONS = (
    "none",
    "missing_task_context",
    "missing_assistant_evidence",
    "tool_names_only",
    "empty_item",
    "truncated_context",
    "ambiguous_evidence",
)
_PAUSE_KEY = (7101, 7102)

_JUDGEMENT = (
    'INSERT INTO memory_usefulness_judgement ("userId", "eventId", "judgedAt", status, '
    '"taxonomyVersion", "judgeVersion", "requestChars", "replyChars", "followupChars", '
    '"memoryId", "digestId", "memoryChars") '
    "VALUES ('u1', 1, '2026-01-01T00:00:00Z', 'ok', 1, 'j1', 0, 0, 0, 1, 1, 0)"
)
_WRITER_JUDGEMENT = (
    'INSERT INTO memory_usefulness_judgement ("userId", "eventId", "judgedAt", status, '
    "\"taxonomyVersion\", \"judgeVersion\") VALUES ($1, $2, '2026-01-01T00:00:00Z', 'judged', 1, 'j2')"
)
_LABEL = (
    'INSERT INTO memory_usefulness_label ("judgementId", "eventId", "memoryId", '
    '"presentedPosition", "userId", "eventTs", "judgedAt", "itemKind", rendered, '
    "\"coverageReason\") VALUES ($1, $1, $1, 0, 'u1', '', '2026-01-01T00:00:00Z', "
    "'memory', true, $2)"
)
_PAUSE_BEFORE_VALIDATE = f"""
CREATE FUNCTION pause_before_validate() RETURNS event_trigger LANGUAGE plpgsql AS $$
BEGIN
  IF current_query() ILIKE '%VALIDATE CONSTRAINT%' THEN
    PERFORM pg_advisory_lock{_PAUSE_KEY};
    PERFORM pg_advisory_unlock{_PAUSE_KEY};
  END IF;
END $$;
CREATE EVENT TRIGGER pause_before_validate ON ddl_command_start
  WHEN TAG IN ('ALTER TABLE') EXECUTE FUNCTION pause_before_validate();
"""


def _run(make: Callable[[], Coroutine[None, None, T]]) -> T:
    """``asyncio.run`` on a worker thread, so the helpers below also work inside async tests."""
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(lambda: asyncio.run(make())).result()


def _url(database: str) -> str:
    return (
        make_url(_DIRECT_URL)
        .set(database=database, drivername="postgresql+asyncpg")
        .render_as_string(hide_password=False)
    )


def _dsn(url: str) -> dict:
    parsed = make_url(url)
    return {
        "host": parsed.host,
        "port": parsed.port,
        "user": parsed.username,
        "password": parsed.password,
        "database": parsed.database,
    }


def _execute(url: str, sql: str, *args) -> None:
    async def run() -> None:
        connection = await asyncpg.connect(**_dsn(url))
        try:
            await connection.execute(sql, *args)
        finally:
            await connection.close()

    _run(run)


def _fetch(url: str, sql: str, *args) -> list[tuple]:
    async def run() -> list[tuple]:
        connection = await asyncpg.connect(**_dsn(url))
        try:
            return [tuple(row) for row in await connection.fetch(sql, *args)]
        finally:
            await connection.close()

    return _run(run)


def _migrate(url: str, direction: str, revision: str) -> None:
    """Run memory's own env.py against ``url`` only; it reads the database from the settings."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MEMORY_DATABASE_URL", url)
        patch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
        get_memory_settings.cache_clear()
        try:
            getattr(command, direction)(make_memory_alembic_config(), revision)
        finally:
            get_memory_settings.cache_clear()


def _version(url: str) -> str:
    return _fetch(url, "SELECT version_num FROM memory_alembic_version")[0][0]


def _columns(url: str, *names: str) -> set[tuple]:
    return {
        tuple(row)
        for row in _fetch(
            url,
            "SELECT table_name, column_name, is_nullable, coalesce(column_default, '') "
            "FROM information_schema.columns WHERE table_schema = 'public' "
            'AND "column_name" = ANY($1)',
            list(names),
        )
    }


def _check_validated(url: str) -> bool:
    return _fetch(
        url, "SELECT convalidated FROM pg_constraint WHERE conname = $1", _COVERAGE_CHECK
    )[0][0]


@pytest.fixture(scope="module")
def template() -> Iterator[str]:
    name = f"mtrev_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", _FALLBACK)
        yield name
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture
def bed(template: str) -> Iterator[str]:
    name = f"{template}_{uuid.uuid4().hex[:6]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}" TEMPLATE "{template}"')
    try:
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_the_history_round_trips_to_head_and_back_to_the_instance_fallback_revision(bed) -> None:
    head = ScriptDirectory.from_config(make_memory_alembic_config()).get_current_head()
    _migrate(bed, "upgrade", "head")
    assert _version(bed) == head
    _migrate(bed, "downgrade", _FALLBACK)
    assert _version(bed) == _FALLBACK
    _migrate(bed, "upgrade", "head")
    assert _version(bed) == head


def test_the_sampling_design_revision_adds_two_nullable_columns_and_keeps_existing_rows(
    bed,
) -> None:
    _execute(bed, _JUDGEMENT)
    _execute(bed, _LABEL, 1, None)
    _migrate(bed, "upgrade", _SAMPLING_DESIGN)
    assert _columns(bed, "samplingDesign", "poolEligible") == {
        ("memory_usefulness_judgement", "samplingDesign", "YES", ""),
        ("memory_usefulness_label", "poolEligible", "YES", ""),
    }
    assert _fetch(
        bed,
        'SELECT (SELECT "samplingDesign" IS NULL FROM memory_usefulness_judgement), '
        '(SELECT "poolEligible" IS NULL FROM memory_usefulness_label)',
    ) == [(True, True)]
    _migrate(bed, "downgrade", _FALLBACK)
    assert _columns(bed, "samplingDesign", "poolEligible") == set()
    assert _fetch(
        bed,
        "SELECT (SELECT count(*) FROM memory_usefulness_judgement), "
        "(SELECT count(*) FROM memory_usefulness_label)",
    ) == [(1, 1)]


def test_the_label_revision_widens_the_check_over_existing_rows_and_guards_its_downgrade(
    bed,
) -> None:
    _migrate(bed, "upgrade", _TOOL_EXCERPT)
    for position, reason in enumerate((*_OLD_COVERAGE_REASONS, None), start=1):
        _execute(bed, _LABEL, position, reason)
    with pytest.raises(asyncpg.CheckViolationError):
        _execute(bed, _LABEL, 100, "tool_results_only")

    _migrate(bed, "upgrade", _LABEL_TOOL_RESULTS)
    assert _check_validated(bed)
    _execute(bed, _LABEL, 100, "tool_results_only")
    with pytest.raises(asyncpg.CheckViolationError):
        _execute(bed, _LABEL, 101, "bogus")
    assert _fetch(bed, "SELECT count(*) FROM memory_usefulness_label") == [
        (len(_OLD_COVERAGE_REASONS) + 2,)
    ]

    with pytest.raises(RuntimeError, match="tool_results_only"):
        _migrate(bed, "downgrade", _TOOL_EXCERPT)
    assert _version(bed) == _LABEL_TOOL_RESULTS
    _execute(
        bed, "DELETE FROM memory_usefulness_label WHERE \"coverageReason\" = 'tool_results_only'"
    )
    _migrate(bed, "downgrade", _TOOL_EXCERPT)
    assert _check_validated(bed)
    with pytest.raises(asyncpg.CheckViolationError):
        _execute(bed, _LABEL, 100, "tool_results_only")


async def _wait_until(poll: Callable[[], Coroutine[None, None, bool]], what: str) -> None:
    for _ in range(600):
        if await poll():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


async def test_the_label_revision_validates_only_after_its_ddl_lock_is_gone(bed) -> None:
    """Held just before its VALIDATE statement, a single-transaction form of the revision would
    still own ACCESS EXCLUSIVE and stall every writer; this one has committed and let them through."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _TOOL_EXCERPT)
    await asyncio.to_thread(_execute, bed, _LABEL, 1, "none")
    gate, writer = await asyncio.gather(*(asyncpg.connect(**_dsn(bed)) for _ in range(2)))
    try:
        await gate.execute(_PAUSE_BEFORE_VALIDATE)
        await gate.execute("SELECT pg_advisory_lock($1, $2)", *_PAUSE_KEY)
        migration = asyncio.create_task(
            asyncio.to_thread(_migrate, bed, "upgrade", _LABEL_TOOL_RESULTS)
        )

        async def paused() -> bool:
            return bool(
                await gate.fetchval(
                    "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                    "AND classid = $1 AND objid = $2",
                    *_PAUSE_KEY,
                )
            )

        try:
            await _wait_until(paused, "the migration to reach its VALIDATE statement")
            assert not await gate.fetchval(
                "SELECT convalidated FROM pg_constraint WHERE conname = $1", _COVERAGE_CHECK
            )
            assert not await gate.fetchval(
                "SELECT count(*) FROM pg_locks l JOIN pg_class c ON c.oid = l.relation "
                "WHERE c.relname = 'memory_usefulness_label' AND l.mode = 'AccessExclusiveLock'"
            )
            await writer.execute("SET lock_timeout = '3s'")
            await writer.execute(_LABEL, 2, "tool_results_only")
            with pytest.raises(asyncpg.CheckViolationError):
                await writer.execute(_LABEL, 3, "bogus")
        finally:
            await gate.execute("SELECT pg_advisory_unlock_all()")
        await migration
    finally:
        await asyncio.gather(gate.close(), writer.close())
    assert _check_validated(bed)
    assert _fetch(bed, "SELECT count(*) FROM memory_usefulness_label") == [(2,)]


def test_the_admin_layers_revision_defaults_every_row_to_an_empty_object(bed) -> None:
    principal = (
        "INSERT INTO memory_principal (\"userId\", links, \"syncedAt\") VALUES ($1, '{}', 't')"
    )
    _migrate(bed, "upgrade", _INJECTION_QUERY)
    _execute(bed, principal, "u1")
    _execute(bed, "INSERT INTO memory_principal_org (\"orgId\", \"syncedAt\") VALUES ('o1', 't')")

    _migrate(bed, "upgrade", _ADMIN_LAYERS)
    assert _columns(bed, "memoryGrants", "memorySelf", "memoryDefaults") == {
        ("memory_principal", "memoryGrants", "NO", "'{}'::json"),
        ("memory_principal", "memorySelf", "NO", "'{}'::json"),
        ("memory_principal_org", "memoryDefaults", "NO", "'{}'::json"),
    }
    _execute(bed, principal, "u2")
    assert (
        _fetch(
            bed,
            'SELECT "memoryGrants"::text, "memorySelf"::text FROM memory_principal ORDER BY "userId"',
        )
        == [("{}", "{}")] * 2
    )
    assert _fetch(bed, 'SELECT "memoryDefaults"::text FROM memory_principal_org') == [("{}",)]

    _migrate(bed, "downgrade", _INJECTION_QUERY)
    assert _columns(bed, "memoryGrants", "memorySelf", "memoryDefaults") == set()
    assert _fetch(bed, "SELECT count(*) FROM memory_principal") == [(2,)]
    _migrate(bed, "upgrade", _ADMIN_LAYERS)
    assert (
        _fetch(bed, 'SELECT "memorySelf"::text FROM memory_principal ORDER BY "userId"')
        == [("{}",)] * 2
    )


def _judgement_nullability(url: str, *names: str) -> dict[str, str]:
    return {
        column: nullable
        for table, column, nullable, _default in _columns(url, *names)
        if table == "memory_usefulness_judgement"
    }


def _nullability_drift(url: str) -> list[tuple[str, str]]:
    """``alembic check``'s own comparison, narrowed to the nullability it reports."""

    def compare(connection) -> list[tuple[str, str]]:
        diffs = compare_metadata(MigrationContext.configure(connection), MemoryBase.metadata)
        return sorted(
            (diff[2], diff[3])
            for group in diffs
            if isinstance(group, list)
            for diff in group
            if diff[0] == "modify_nullable"
        )

    async def run() -> list[tuple[str, str]]:
        engine = create_async_engine(url)
        try:
            async with engine.connect() as connection:
                return await connection.run_sync(compare)
        finally:
            await engine.dispose()

    return _run(run)


def test_the_head_schema_is_exactly_as_nullable_as_the_models_declare_it(bed) -> None:
    _migrate(bed, "upgrade", "head")
    assert _nullability_drift(bed) == []


def test_the_judgement_nullable_revision_lets_the_item_less_judge_row_in_and_guards_its_downgrade(
    bed,
) -> None:
    _migrate(bed, "upgrade", _ADMIN_LAYERS)
    assert _judgement_nullability(bed, *_RELAXED, "taxonomyVersion") == {
        **dict.fromkeys(_RELAXED, "NO"),
        "taxonomyVersion": "NO",
    }
    with pytest.raises(asyncpg.NotNullViolationError):
        _execute(bed, _WRITER_JUDGEMENT, "u2", 2)
    _execute(bed, _JUDGEMENT)

    _migrate(bed, "upgrade", _JUDGEMENT_NULLABLE)
    assert _judgement_nullability(bed, *_RELAXED, "taxonomyVersion") == {
        **dict.fromkeys(_RELAXED, "YES"),
        "taxonomyVersion": "NO",
    }
    assert _fetch(
        bed,
        'SELECT "memoryId", "digestId", "memoryChars", "requestChars" FROM memory_usefulness_judgement',
    ) == [(1, 1, 0, 0)]
    _execute(bed, _WRITER_JUDGEMENT, "u2", 2)
    assert _fetch(
        bed,
        'SELECT "memoryId", "digestId", "requestChars" FROM memory_usefulness_judgement WHERE "eventId" = 2',
    ) == [(None, None, None)]

    with pytest.raises(RuntimeError, match=r"1 memory_usefulness_judgement row\(s\) hold NULL"):
        _migrate(bed, "downgrade", _ADMIN_LAYERS)
    assert _version(bed) == _JUDGEMENT_NULLABLE
    _execute(bed, 'DELETE FROM memory_usefulness_judgement WHERE "eventId" = 2')
    _migrate(bed, "downgrade", _ADMIN_LAYERS)
    assert _judgement_nullability(bed, *_RELAXED) == (dict.fromkeys(_RELAXED, "NO"))
    assert _fetch(bed, "SELECT count(*) FROM memory_usefulness_judgement") == [(1,)]
    _migrate(bed, "upgrade", _JUDGEMENT_NULLABLE)
    assert _version(bed) == _JUDGEMENT_NULLABLE


_SEED_EMBEDDINGS = (
    'INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", embedding, '
    "\"embeddingModel\") SELECT 'u1', '2026-01-01T00:00:00Z', 'assistant', 'row ' || g, "
    "'2026-01-01T00:00:00Z', "
    "('[' || array_to_string(ARRAY(SELECT random() FROM generate_series(1, 384)), ',') || ']')::vector, "
    "'m' FROM generate_series(1, 200) g"
)
_HNSW_STATE = (
    "SELECT c.relname, i.indisvalid, i.indisready, c.oid::int, pg_get_indexdef(i.indexrelid) "
    "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
    "WHERE i.indrelid = 'session_memory'::regclass AND pg_get_indexdef(i.indexrelid) ILIKE '%hnsw%'"
)


def _hnsw_indexes(url: str) -> dict[str, tuple[bool, bool, int, str]]:
    """Every HNSW index on ``session_memory``: name -> (valid, ready, oid, definition)."""
    return {
        name: (valid, ready, oid, definition)
        for name, valid, ready, oid, definition in _fetch(url, _HNSW_STATE)
    }


def test_the_halfvec_revision_swaps_the_plain_index_for_the_half_index_and_keeps_every_row(
    bed,
) -> None:
    _migrate(bed, "upgrade", _JUDGE_PROJECT)
    _execute(bed, _SEED_EMBEDDINGS)
    assert set(_hnsw_indexes(bed)) == {_PLAIN_INDEX}

    _migrate(bed, "upgrade", _HALFVEC)

    assert _version(bed) == _HALFVEC
    indexes = _hnsw_indexes(bed)
    assert set(indexes) == {_HALF_INDEX}
    valid, ready, _oid, definition = indexes[_HALF_INDEX]
    assert valid and ready
    assert "((embedding)::halfvec(384)) halfvec_cosine_ops" in definition
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(200,)]


def test_a_second_run_of_the_halfvec_revision_changes_nothing(bed) -> None:
    _migrate(bed, "upgrade", _JUDGE_PROJECT)
    _migrate(bed, "upgrade", _HALFVEC)
    before = _hnsw_indexes(bed)

    _migrate(bed, "stamp", _JUDGE_PROJECT)
    _migrate(bed, "upgrade", _HALFVEC)

    assert _version(bed) == _HALFVEC
    assert _hnsw_indexes(bed) == before


def test_the_halfvec_downgrade_rebuilds_the_plain_index_before_it_drops_the_half_index(bed) -> None:
    _migrate(bed, "upgrade", _JUDGE_PROJECT)
    _execute(bed, _SEED_EMBEDDINGS)
    _migrate(bed, "upgrade", _HALFVEC)

    _migrate(bed, "downgrade", _JUDGE_PROJECT)

    assert _version(bed) == _JUDGE_PROJECT
    indexes = _hnsw_indexes(bed)
    assert set(indexes) == {_PLAIN_INDEX}
    valid, ready, _oid, definition = indexes[_PLAIN_INDEX]
    assert valid and ready
    assert "USING hnsw (embedding vector_cosine_ops)" in definition
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(200,)]

    _migrate(bed, "upgrade", _HALFVEC)
    assert set(_hnsw_indexes(bed)) == {_HALF_INDEX}


async def test_the_halfvec_revision_recovers_from_an_invalid_leftover_of_a_failed_build(
    bed,
) -> None:
    """A build that waits on an older write transaction past ``lock_timeout`` fails and leaves an
    INVALID index. The next upgrade drops it and builds a valid one."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _JUDGE_PROJECT)
    await asyncio.to_thread(_execute, bed, _SEED_EMBEDDINGS)
    writer, builder = await asyncio.gather(*(asyncpg.connect(**_dsn(bed)) for _ in range(2)))
    try:
        transaction = writer.transaction()
        await transaction.start()
        await writer.execute(
            _SEED_EMBEDDINGS.replace("generate_series(1, 200)", "generate_series(1, 1)")
        )
        await builder.execute("SET lock_timeout = '300ms'")
        with pytest.raises(asyncpg.LockNotAvailableError):
            await builder.execute(
                f"CREATE INDEX CONCURRENTLY {_HALF_INDEX} "
                "ON session_memory USING hnsw ((embedding::halfvec(384)) halfvec_cosine_ops)"
            )
        await transaction.rollback()
    finally:
        await asyncio.gather(writer.close(), builder.close())
    assert {name: state[0] for name, state in _hnsw_indexes(bed).items()} == {
        _HALF_INDEX: False,
        _PLAIN_INDEX: True,
    }

    await asyncio.to_thread(_migrate, bed, "upgrade", _HALFVEC)

    indexes = _hnsw_indexes(bed)
    assert set(indexes) == {_HALF_INDEX}
    assert indexes[_HALF_INDEX][:2] == (True, True)


_READ_INDEXES = "0012_dedup_sweep_read_indexes"
_READ_INDEX_NAMES = (
    "ix_session_memory_dedup_unswept",
    "ix_session_memory_dedup_unswept_project",
    "ix_session_memory_latest_derived",
    "ix_session_memory_latest_derived_project",
)
_READ_INDEX_STATE = (
    "SELECT c.relname, i.indisvalid, i.indisready, c.oid::int, pg_get_indexdef(i.indexrelid) "
    "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
    "WHERE i.indrelid = 'session_memory'::regclass AND c.relname = ANY($1::text[])"
)
_SEED_DERIVED = (
    'INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", embedding, '
    "\"embeddingModel\", tier, project) SELECT 'u1', '2026-01-01T00:00:00Z', 'assistant', "
    "'row ' || g, '2026-01-01T00:00:00Z', "
    "('[' || array_to_string(ARRAY(SELECT random() FROM generate_series(1, 384)), ',') || ']')::vector, "
    "'m', 'semantic', CASE WHEN g % 2 = 0 THEN 'proj-a' END FROM generate_series(1, 200) g"
)
_SCOPE = "AND project = 'proj-a' "
_SEED_PLAN = (
    'EXPLAIN SELECT id FROM session_memory WHERE "userId" = \'u1\' AND "isLatest" IS true '
    'AND "dedupCheckedAt" IS NULL AND embedding IS NOT NULL AND "embeddingModel" = \'m\' '
    "AND tier IN ('semantic', 'procedural') {scope}AND id > 0 ORDER BY id LIMIT 3000"
)
_CENSUS_PLAN = (
    "EXPLAIN SELECT id, content FROM session_memory WHERE \"userId\" = 'u1' "
    "AND \"isLatest\" IS true AND id > 0 AND tier IN ('semantic', 'procedural') "
    "{scope}ORDER BY id LIMIT 2000"
)


def _read_indexes(url: str) -> dict[str, tuple[bool, bool, int, str]]:
    """The four read indexes on ``session_memory``: name -> (valid, ready, oid, definition)."""
    rows = _fetch(url, _READ_INDEX_STATE, list(_READ_INDEX_NAMES))
    return {name: (valid, ready, oid, definition) for name, valid, ready, oid, definition in rows}


_COMPETING_INDEXES = (
    "SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
    "WHERE i.indrelid = 'session_memory'::regclass AND NOT i.indisprimary AND NOT i.indisunique "
    "AND c.relname <> ALL($1::text[])"
)


def _plan(url: str, explain: str, keep: str) -> str:
    """The plan of ``explain`` when ``keep`` is the only non-unique index left.

    A bed this small has no statistics, so the planner may prefer another partial index. The
    other indexes are dropped inside a transaction that rolls back, so the plan shows whether the
    one index can serve the statement."""

    async def run() -> str:
        connection = await asyncpg.connect(**_dsn(url))
        try:
            transaction = connection.transaction()
            await transaction.start()
            for (name,) in await connection.fetch(_COMPETING_INDEXES, [keep]):
                await connection.execute(f'DROP INDEX "{name}"')
            await connection.execute(
                "SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off"
            )
            plan = "\n".join(row[0] for row in await connection.fetch(explain))
            await transaction.rollback()
            return plan
        finally:
            await connection.close()

    return _run(run)


def test_the_read_indexes_revision_builds_four_valid_partial_btree_indexes_the_reads_use(
    bed,
) -> None:
    _migrate(bed, "upgrade", _HALFVEC)
    _execute(bed, _SEED_DERIVED)

    _migrate(bed, "upgrade", _READ_INDEXES)

    assert _version(bed) == _READ_INDEXES
    indexes = _read_indexes(bed)
    assert set(indexes) == set(_READ_INDEX_NAMES)
    for name, (valid, ready, _oid, definition) in indexes.items():
        assert valid and ready
        assert "USING btree" in definition and '"isLatest" IS TRUE' in definition
        assert "'semantic'" in definition and "'procedural'" in definition
        assert ('"dedupCheckedAt" IS NULL' in definition) is ("unswept" in name)
        assert ("project, id" in definition) is name.endswith("_project")
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(200,)]
    for keep, explain, scope in (
        ("ix_session_memory_dedup_unswept", _SEED_PLAN, ""),
        ("ix_session_memory_dedup_unswept_project", _SEED_PLAN, _SCOPE),
        ("ix_session_memory_latest_derived", _CENSUS_PLAN, ""),
        ("ix_session_memory_latest_derived_project", _CENSUS_PLAN, _SCOPE),
    ):
        plan = _plan(bed, explain.format(scope=scope), keep)
        assert f"using {keep} on" in plan.lower(), (keep, plan)
    assert _hnsw_indexes(bed).keys() == {_HALF_INDEX}


def test_a_second_run_of_the_read_indexes_revision_changes_nothing(bed) -> None:
    _migrate(bed, "upgrade", _HALFVEC)
    _migrate(bed, "upgrade", _READ_INDEXES)
    before = _read_indexes(bed)

    _migrate(bed, "stamp", _HALFVEC)
    _migrate(bed, "upgrade", _READ_INDEXES)

    assert _version(bed) == _READ_INDEXES
    assert _read_indexes(bed) == before


def test_the_read_indexes_downgrade_drops_only_its_four_indexes(bed) -> None:
    _migrate(bed, "upgrade", _HALFVEC)
    _execute(bed, _SEED_DERIVED)
    _migrate(bed, "upgrade", _READ_INDEXES)
    half_before = _hnsw_indexes(bed)

    _migrate(bed, "downgrade", _HALFVEC)

    assert _version(bed) == _HALFVEC
    assert _read_indexes(bed) == {}
    assert _hnsw_indexes(bed) == half_before
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(200,)]

    _migrate(bed, "upgrade", _READ_INDEXES)
    assert set(_read_indexes(bed)) == set(_READ_INDEX_NAMES)


async def test_the_read_indexes_revision_recovers_from_an_invalid_leftover(bed) -> None:
    """A build that waits on an older write transaction past ``lock_timeout`` fails and leaves an
    INVALID index. The next upgrade drops it, builds a valid one and leaves the valid ones as they
    are."""
    leftover = "ix_session_memory_latest_derived"
    await asyncio.to_thread(_migrate, bed, "upgrade", _HALFVEC)
    await asyncio.to_thread(_execute, bed, _SEED_DERIVED)
    await asyncio.to_thread(
        _execute,
        bed,
        f'CREATE INDEX {_READ_INDEX_NAMES[0]} ON session_memory ("userId", "embeddingModel", id) '
        'WHERE "isLatest" IS TRUE AND "dedupCheckedAt" IS NULL AND embedding IS NOT NULL '
        "AND tier IN ('semantic','procedural')",
    )
    valid_oid = _read_indexes(bed)[_READ_INDEX_NAMES[0]][2]
    writer, builder = await asyncio.gather(*(asyncpg.connect(**_dsn(bed)) for _ in range(2)))
    try:
        transaction = writer.transaction()
        await transaction.start()
        await writer.execute(
            _SEED_DERIVED.replace("generate_series(1, 200)", "generate_series(1, 1)")
        )
        await builder.execute("SET lock_timeout = '300ms'")
        with pytest.raises(asyncpg.LockNotAvailableError):
            await builder.execute(
                f'CREATE INDEX CONCURRENTLY {leftover} ON session_memory ("userId", id) '
                "WHERE \"isLatest\" IS TRUE AND tier IN ('semantic','procedural')"
            )
        await transaction.rollback()
    finally:
        await asyncio.gather(writer.close(), builder.close())
    assert _read_indexes(bed)[leftover][0] is False

    await asyncio.to_thread(_migrate, bed, "upgrade", _READ_INDEXES)

    indexes = _read_indexes(bed)
    assert set(indexes) == set(_READ_INDEX_NAMES)
    assert all(state[:2] == (True, True) for state in indexes.values())
    assert indexes[_READ_INDEX_NAMES[0]][2] == valid_oid


_INBLOCK = "0013_inblock_dedup"
_SEED_EVENT = (
    'INSERT INTO memory_injection_event (ts, "userId", outcome, "rowCount", "injectedChars", '
    '"candidateIds", "candidateScores", "candidateDenseScores", "renderedIds", "poolIds") '
    "VALUES ('2026-01-01T00:00:00Z', 'u1', 'injected', 0, 0, '[]', '[]', '[]', '[]', '[]')"
)
_INBLOCK_TYPE = (
    "SELECT data_type FROM information_schema.columns "
    "WHERE table_name = 'memory_injection_event' AND column_name = 'inblockDedup'"
)


def test_the_inblock_revision_adds_a_nullable_json_column_and_keeps_existing_events(bed) -> None:
    _migrate(bed, "upgrade", _READ_INDEXES)
    _execute(bed, _SEED_EVENT)

    _migrate(bed, "upgrade", _INBLOCK)

    assert _version(bed) == _INBLOCK
    assert _columns(bed, "inblockDedup") == {("memory_injection_event", "inblockDedup", "YES", "")}
    assert _fetch(bed, _INBLOCK_TYPE) == [("json",)]
    assert _fetch(bed, 'SELECT "inblockDedup" IS NULL FROM memory_injection_event') == [(True,)]
    _execute(
        bed,
        'UPDATE memory_injection_event SET "inblockDedup" = \'{"v": 1, "dropped": [[2, 1, 1.0]]}\'',
    )
    assert _fetch(
        bed, 'SELECT "inblockDedup"::jsonb @> \'{"v": 1}\' FROM memory_injection_event'
    ) == [(True,)]


def test_the_inblock_downgrade_drops_the_column_and_keeps_the_events(bed) -> None:
    _migrate(bed, "upgrade", _READ_INDEXES)
    _execute(bed, _SEED_EVENT)
    _migrate(bed, "upgrade", _INBLOCK)

    _migrate(bed, "downgrade", _READ_INDEXES)

    assert _version(bed) == _READ_INDEXES
    assert _columns(bed, "inblockDedup") == set()
    assert _fetch(bed, "SELECT count(*) FROM memory_injection_event") == [(1,)]

    _migrate(bed, "upgrade", _INBLOCK)
    assert _version(bed) == _INBLOCK


async def test_the_inblock_revision_fails_fast_behind_an_open_reader_and_runs_after_it(bed) -> None:
    """An open reader holds the table, so the ALTER cannot lock it. The revision gives up after its
    own lock timeout and stays unstamped, instead of queueing and blocking later readers. A timer
    ends the reader after 10 s, so a revision with no timeout fails this test and does not hang."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _READ_INDEXES)
    reader = await asyncpg.connect(**_dsn(bed))
    try:
        transaction = reader.transaction()
        await transaction.start()
        await reader.fetchval("SELECT count(*) FROM memory_injection_event")

        async def release_after(seconds: float) -> None:
            await asyncio.sleep(seconds)
            await transaction.rollback()

        timer = asyncio.create_task(release_after(10))
        with pytest.raises(Exception, match="lock timeout"):
            await asyncio.to_thread(_migrate, bed, "upgrade", _INBLOCK)
        timer.cancel()
        await transaction.rollback()
    finally:
        await reader.close()
    assert _version(bed) == _READ_INDEXES
    assert _columns(bed, "inblockDedup") == set()

    await asyncio.to_thread(_migrate, bed, "upgrade", _INBLOCK)
    assert _version(bed) == _INBLOCK


_DEDUP_LABEL = "0014_memory_dedup_label"
_LABEL_INSERT = (
    'INSERT INTO memory_dedup_label ("userId", "runId", "createdAt", "sourcePath", "claimHash", '
    '"claimChars", "existingMemoryId", "candidateRank", "candidateCount", named, decision, '
    "outcome, applied, \"judgeModel\", \"promptHash\") VALUES ('u1', 'r', '2026-01-01T00:00:00Z', "
    "$1, 'h', 3, 7, 1, 1, true, 'DUPLICATE', 'adjudicated_duplicate', $2, 'm', 'p')"
)


def test_the_dedup_label_revision_creates_the_table_with_constraints_and_indexes(bed) -> None:
    _migrate(bed, "upgrade", _INBLOCK)
    assert _fetch(bed, "SELECT to_regclass('memory_dedup_label')::text") == [(None,)]

    _migrate(bed, "upgrade", _DEDUP_LABEL)

    assert _version(bed) == _DEDUP_LABEL
    assert _fetch(
        bed,
        "SELECT count(*) FROM information_schema.columns WHERE table_name = 'memory_dedup_label'",
    ) == [(len(MemoryDedupLabel.__table__.c),)]
    assert _fetch(
        bed,
        "SELECT conname FROM pg_constraint "
        "WHERE conrelid = 'memory_dedup_label'::regclass AND contype IN ('u', 'c') ORDER BY 1",
    ) == [
        ("ck_memory_dedup_label_applied",),
        ("ck_memory_dedup_label_sourcePath",),
        ("uq_memory_dedup_label_pair",),
    ]
    assert _fetch(
        bed,
        "SELECT indexname FROM pg_indexes WHERE tablename = 'memory_dedup_label' "
        "AND indexname LIKE 'ix_%' ORDER BY 1",
    ) == [
        (index.name,) for index in sorted(MemoryDedupLabel.__table__.indexes, key=lambda i: i.name)
    ]
    assert _fetch(
        bed,
        "SELECT count(*) FROM pg_constraint "
        "WHERE conrelid = 'memory_dedup_label'::regclass AND contype = 'f'",
    ) == [(0,)]


def test_the_dedup_label_table_enforces_its_pair_key_and_closed_value_sets(bed) -> None:
    _migrate(bed, "upgrade", _DEDUP_LABEL)

    _execute(bed, _LABEL_INSERT, "retro-sweep", "reported")

    assert _fetch(bed, 'SELECT "dryRun", "rawNamed", "claimText" FROM memory_dedup_label') == [
        (False, False, None)
    ]
    with pytest.raises(asyncpg.UniqueViolationError):
        _execute(bed, _LABEL_INSERT, "retro-sweep", "reported")
    with pytest.raises(asyncpg.CheckViolationError):
        _execute(bed, _LABEL_INSERT, "elsewhere", "reported")
    with pytest.raises(asyncpg.CheckViolationError):
        _execute(bed, _LABEL_INSERT, "ingest-facts", "merged")
    _execute(bed, _LABEL_INSERT, "ingest-facts", "wouldMerge")
    assert _fetch(bed, "SELECT count(*) FROM memory_dedup_label") == [(2,)]


def test_the_dedup_label_downgrade_drops_the_table_and_the_upgrade_rebuilds_it(bed) -> None:
    _migrate(bed, "upgrade", _DEDUP_LABEL)
    _execute(bed, _LABEL_INSERT, "retro-sweep", "reported")

    _migrate(bed, "downgrade", _INBLOCK)

    assert _version(bed) == _INBLOCK
    assert _fetch(bed, "SELECT to_regclass('memory_dedup_label')::text") == [(None,)]
    assert _fetch(
        bed, "SELECT count(*) FROM pg_indexes WHERE indexname LIKE 'ix_memory_dedup_label_%'"
    ) == [(0,)]

    _migrate(bed, "upgrade", _DEDUP_LABEL)
    assert _fetch(bed, "SELECT count(*) FROM memory_dedup_label") == [(0,)]


_ARCHIVE = "0015_session_memory_archive"
_ARCHIVE_CHECK = "ck_session_memory_archive_content_all_or_none"
_ARCHIVE_INSERT = (
    'INSERT INTO session_memory_archive ("memoryId", "userId", ts, role, tier, "contentZ", codec, '
    "\"rawBytes\", \"archivedAt\") VALUES (7, 'u1', '2026-01-01T00:00:00Z', 'user', 'working', "
    "$1, $2, $3, '2026-02-01T00:00:00Z')"
)


def test_the_archive_revision_creates_the_table_with_its_check_and_indexes(bed) -> None:
    _migrate(bed, "upgrade", _DEDUP_LABEL)
    assert _fetch(bed, "SELECT to_regclass('session_memory_archive')::text") == [(None,)]

    _migrate(bed, "upgrade", _ARCHIVE)

    assert _version(bed) == _ARCHIVE
    assert _fetch(
        bed,
        "SELECT count(*) FROM information_schema.columns "
        "WHERE table_name = 'session_memory_archive'",
    ) == [(len(SessionMemoryArchive.__table__.c) - 1,)]  # 0027_placed_project adds one later
    assert _fetch(
        bed,
        "SELECT conname FROM pg_constraint "
        "WHERE conrelid = 'session_memory_archive'::regclass AND contype = 'c'",
    ) == [(_ARCHIVE_CHECK,)]
    assert _fetch(
        bed,
        "SELECT indexname FROM pg_indexes WHERE tablename = 'session_memory_archive' "
        "AND indexname LIKE 'ix_%' ORDER BY 1",
    ) == [
        (index.name,)
        for index in sorted(SessionMemoryArchive.__table__.indexes, key=lambda i: i.name)
    ]
    assert _fetch(
        bed,
        "SELECT count(*) FROM pg_constraint "
        "WHERE conrelid = 'session_memory_archive'::regclass AND contype = 'f'",
    ) == [(0,)]
    assert _fetch(
        bed,
        "SELECT attstorage::text FROM pg_attribute "
        "WHERE attrelid = 'session_memory_archive'::regclass AND attname = 'contentZ'",
    ) == [("e",)]


def test_the_archive_check_lets_content_be_all_present_or_all_absent_only(bed) -> None:
    _migrate(bed, "upgrade", _ARCHIVE)

    _execute(bed, _ARCHIVE_INSERT, b"frame", "zstd9v1", 5)
    _execute(bed, _ARCHIVE_INSERT, None, None, None)

    assert _fetch(bed, 'SELECT "contentZ" IS NULL FROM session_memory_archive ORDER BY id') == [
        (False,),
        (True,),
    ]
    for half in (
        (b"frame", None, None),
        (None, "zstd9v1", None),
        (None, None, 5),
        (b"f", "z", None),
    ):
        with pytest.raises(asyncpg.CheckViolationError):
            _execute(bed, _ARCHIVE_INSERT, *half)


def test_the_archive_key_is_its_own_so_one_memory_id_can_appear_twice(bed) -> None:
    _migrate(bed, "upgrade", _ARCHIVE)

    _execute(bed, _ARCHIVE_INSERT, None, None, None)
    _execute(bed, _ARCHIVE_INSERT, None, None, None)

    assert _fetch(
        bed, 'SELECT count(DISTINCT "memoryId"), count(*) FROM session_memory_archive'
    ) == [(1, 2)]


def test_the_archive_downgrade_drops_the_table_and_the_upgrade_rebuilds_it(bed) -> None:
    _migrate(bed, "upgrade", _ARCHIVE)
    _execute(bed, _ARCHIVE_INSERT, None, None, None)

    _migrate(bed, "downgrade", _DEDUP_LABEL)

    assert _version(bed) == _DEDUP_LABEL
    assert _fetch(bed, "SELECT to_regclass('session_memory_archive')::text") == [(None,)]
    assert _fetch(
        bed, "SELECT count(*) FROM pg_indexes WHERE indexname LIKE 'ix_session_memory_archive_%'"
    ) == [(0,)]

    _migrate(bed, "upgrade", _ARCHIVE)
    assert _fetch(bed, "SELECT count(*) FROM session_memory_archive") == [(0,)]


_SUBAGENT_RECALL = "0016_injection_subagent_recall"
_SUBAGENT_COLUMNS = ("subagentRecallMode", "recallOrigin")
_SUBAGENT_LENGTHS = (
    "SELECT column_name, character_maximum_length FROM information_schema.columns "
    "WHERE table_name = 'memory_injection_event' "
    "AND column_name IN ('subagentRecallMode', 'recallOrigin') ORDER BY column_name"
)


def test_the_subagent_recall_revision_adds_two_nullable_columns_and_keeps_existing_events(
    bed,
) -> None:
    _migrate(bed, "upgrade", _ARCHIVE)
    _execute(bed, _SEED_EVENT)

    _migrate(bed, "upgrade", _SUBAGENT_RECALL)

    assert _version(bed) == _SUBAGENT_RECALL
    assert _columns(bed, *_SUBAGENT_COLUMNS) == {
        ("memory_injection_event", name, "YES", "") for name in _SUBAGENT_COLUMNS
    }
    assert _fetch(bed, _SUBAGENT_LENGTHS) == [("recallOrigin", 8), ("subagentRecallMode", 16)]
    assert _fetch(
        bed,
        'SELECT "subagentRecallMode" IS NULL AND "recallOrigin" IS NULL FROM memory_injection_event',
    ) == [(True,)]
    _execute(
        bed,
        "UPDATE memory_injection_event SET \"subagentRecallMode\" = 'ab:seed', "
        "\"recallOrigin\" = 'seed'",
    )
    assert _fetch(
        bed, 'SELECT "subagentRecallMode", "recallOrigin" FROM memory_injection_event'
    ) == [("ab:seed", "seed")]


def test_the_subagent_recall_downgrade_drops_the_columns_and_keeps_the_events(bed) -> None:
    _migrate(bed, "upgrade", _ARCHIVE)
    _execute(bed, _SEED_EVENT)
    _migrate(bed, "upgrade", _SUBAGENT_RECALL)

    _migrate(bed, "downgrade", _ARCHIVE)

    assert _version(bed) == _ARCHIVE
    assert _columns(bed, *_SUBAGENT_COLUMNS) == set()
    assert _fetch(bed, "SELECT count(*) FROM memory_injection_event") == [(1,)]

    _migrate(bed, "upgrade", _SUBAGENT_RECALL)
    assert _fetch(bed, 'SELECT "recallOrigin" IS NULL FROM memory_injection_event') == [(True,)]


_UNCONSUMED_DIGEST = "0017_unconsumed_digest_index"
_UNCONSUMED_INDEX = "ix_session_memory_unconsumed_digest"
_SEED_CONSUMED_DIGESTS = """
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, "consolidatedAt")
SELECT 'u' || (g % 50), '2026-01-01T00:00:00Z', 'summary', 'consumed ' || g,
       '2026-01-01T00:00:00Z', 'episodic', '2026-02-01T00:00:00Z'
FROM generate_series(1, 50000) g
"""
_SEED_EPISODIC_TURNS = """
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier)
SELECT 'u' || (g % 50), '2026-01-01T00:00:00Z', 'user', 'turn ' || g,
       '2026-01-01T00:00:00Z', 'episodic'
FROM generate_series(1, 5000) g
"""
_SEED_OPEN_DIGESTS = """
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier)
SELECT 'u' || g, '2026-03-0' || (4 - g) || 'T00:00:00Z', 'summary', 'open ' || g,
       '2026-03-01T00:00:00Z', 'episodic'
FROM generate_series(1, 3) g
"""
_SEED_DIGESTS = (
    f"{_SEED_CONSUMED_DIGESTS};{_SEED_EPISODIC_TURNS};{_SEED_OPEN_DIGESTS};ANALYZE session_memory"
)
_UNCONSUMED_INDEX_STATE = (
    "SELECT i.indisvalid, i.indisready, c.oid::int, pg_get_indexdef(i.indexrelid) "
    "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
    "WHERE i.indrelid = 'session_memory'::regclass AND c.relname = $1"
)


def _unconsumed_index(url: str) -> tuple[bool, bool, int, str] | None:
    rows = _fetch(url, _UNCONSUMED_INDEX_STATE, _UNCONSUMED_INDEX)
    return rows[0] if rows else None


def _unconsumed_digest_read(url: str) -> tuple[list[dict], str]:
    """Run ``get_unconsumed_digests`` on the bed and return its rows and the GENERIC plan of the
    statement that it sent. A generic plan hides the values of bound parameters from the planner,
    so it proves that the statement text carries the partial predicate."""

    async def run() -> tuple[list[dict], str]:
        engine = create_async_engine(url)
        sent: list[tuple[str, tuple]] = []

        @event.listens_for(engine.sync_engine, "before_cursor_execute")
        def _capture(_connection, _cursor, statement, parameters, _context, _many) -> None:  # noqa: ANN001
            if "FROM session_memory" in statement:
                sent.append((statement, tuple(parameters)))

        try:
            rows = await session_memory.get_unconsumed_digests(
                async_sessionmaker(engine, expire_on_commit=False)
            )
        finally:
            await engine.dispose()
        ((statement, parameters),) = sent
        connection = await asyncpg.connect(**_dsn(url))
        try:
            await connection.execute("SET plan_cache_mode = force_generic_plan")
            await connection.execute(f"PREPARE digest_read(integer) AS {statement}")
            arguments = ", ".join(repr(value) for value in parameters)
            plan = await connection.fetch(f"EXPLAIN EXECUTE digest_read({arguments})")
        finally:
            await connection.close()
        return rows, "\n".join(row[0] for row in plan)

    return _run(run)


def test_the_unconsumed_digest_revision_builds_a_valid_partial_btree_that_the_read_uses(
    bed,
) -> None:
    _migrate(bed, "upgrade", _SUBAGENT_RECALL)
    _execute(bed, _SEED_DIGESTS)

    _migrate(bed, "upgrade", _UNCONSUMED_DIGEST)

    assert _version(bed) == _UNCONSUMED_DIGEST
    valid, ready, _oid, definition = _unconsumed_index(bed)
    assert valid and ready
    assert "USING btree (ts, id)" in definition
    assert (
        "WHERE (((tier)::text = 'episodic'::text) AND ((role)::text = 'summary'::text) "
        'AND ("consolidatedAt" IS NULL))'
    ) in definition
    rows, plan = _unconsumed_digest_read(bed)
    assert [row["content"] for row in rows] == ["open 3", "open 2", "open 1"]
    assert f"using {_UNCONSUMED_INDEX} on session_memory" in plan.lower(), plan
    assert "Sort" not in plan and "Seq Scan" not in plan, plan
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(55003,)]


def test_a_second_run_of_the_unconsumed_digest_revision_changes_nothing(bed) -> None:
    _migrate(bed, "upgrade", _UNCONSUMED_DIGEST)
    before = _unconsumed_index(bed)

    _migrate(bed, "stamp", _SUBAGENT_RECALL)
    _migrate(bed, "upgrade", _UNCONSUMED_DIGEST)

    assert _version(bed) == _UNCONSUMED_DIGEST
    assert _unconsumed_index(bed) == before


def test_the_unconsumed_digest_downgrade_drops_only_its_index_and_keeps_the_rows(bed) -> None:
    _migrate(bed, "upgrade", _SUBAGENT_RECALL)
    _execute(bed, _SEED_DIGESTS)
    _migrate(bed, "upgrade", _UNCONSUMED_DIGEST)
    others = _fetch(bed, "SELECT count(*) FROM pg_indexes WHERE tablename = 'session_memory'")

    _migrate(bed, "downgrade", _SUBAGENT_RECALL)

    assert _version(bed) == _SUBAGENT_RECALL
    assert _unconsumed_index(bed) is None
    assert _fetch(bed, "SELECT count(*) FROM pg_indexes WHERE tablename = 'session_memory'") == [
        (others[0][0] - 1,)
    ]
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(55003,)]

    _migrate(bed, "upgrade", _UNCONSUMED_DIGEST)
    assert _unconsumed_index(bed)[:2] == (True, True)


async def test_the_unconsumed_digest_revision_recovers_from_an_invalid_leftover(bed) -> None:
    """A build that waits on an older write transaction past ``lock_timeout`` fails and leaves an
    INVALID index. The next upgrade drops it and builds a valid one."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _SUBAGENT_RECALL)
    writer, builder = await asyncio.gather(*(asyncpg.connect(**_dsn(bed)) for _ in range(2)))
    try:
        transaction = writer.transaction()
        await transaction.start()
        await writer.execute(_SEED_OPEN_DIGESTS)
        await builder.execute("SET lock_timeout = '300ms'")
        with pytest.raises(asyncpg.LockNotAvailableError):
            await builder.execute(
                f"CREATE INDEX CONCURRENTLY {_UNCONSUMED_INDEX} ON session_memory (ts, id) "
                "WHERE tier = 'episodic'"
            )
        await transaction.rollback()
    finally:
        await asyncio.gather(writer.close(), builder.close())
    assert (await asyncio.to_thread(_unconsumed_index, bed))[0] is False

    await asyncio.to_thread(_migrate, bed, "upgrade", _UNCONSUMED_DIGEST)

    valid, ready, _oid, definition = await asyncio.to_thread(_unconsumed_index, bed)
    assert valid and ready and "consolidatedAt" in definition


_EXTENDED = "0018_usefulness_extended_fields"
_EXTENDED_COLUMNS = {
    ("memory_usefulness_label", "value", "YES", ""),
    ("memory_usefulness_label", "alreadyKnown", "YES", ""),
    ("memory_usefulness_label", "usefulShare", "YES", ""),
    ("memory_usefulness_label", "possiblyOutdated", "YES", ""),
    ("memory_usefulness_label", "hasDuplicate", "YES", ""),
    ("memory_usefulness_label", "duplicateOfMemoryId", "YES", ""),
    ("memory_usefulness_judgement", "blockEffect", "YES", ""),
}
_EXTENDED_NAMES = tuple(sorted({column for _table, column, _null, _default in _EXTENDED_COLUMNS}))
_EXTENDED_CHECKS = {
    "ck_memory_usefulness_label_value": (
        "memory_usefulness_label",
        "value",
        ("critical", "helpful", "marginal", "none"),
    ),
    "ck_memory_usefulness_label_alreadyKnown": (
        "memory_usefulness_label",
        "alreadyKnown",
        ("yes", "no", "unknown"),
    ),
    "ck_memory_usefulness_label_usefulShare": (
        "memory_usefulness_label",
        "usefulShare",
        ("all", "most", "some", "little", "none"),
    ),
    "ck_memory_usefulness_label_possiblyOutdated": (
        "memory_usefulness_label",
        "possiblyOutdated",
        ("yes", "no", "unknown"),
    ),
    "ck_memory_usefulness_judgement_blockEffect": (
        "memory_usefulness_judgement",
        "blockEffect",
        ("helped", "no_effect", "drift", "unknown"),
    ),
}
_EXTENDED_CHECK_STATE = (
    "SELECT conname, convalidated FROM pg_constraint WHERE conname = ANY($1) ORDER BY conname"
)


def _extended_columns(url: str) -> set[tuple]:
    tables = {table for table, *_ in _EXTENDED_COLUMNS}
    return {row for row in _columns(url, *_EXTENDED_NAMES) if row[0] in tables}


def _extended_check_state(url: str) -> list[tuple[str, bool]]:
    return _fetch(url, _EXTENDED_CHECK_STATE, sorted(_EXTENDED_CHECKS))


def _extended_checks_validated() -> list[tuple[str, bool]]:
    return [(name, True) for name in sorted(_EXTENDED_CHECKS)]


def test_the_extended_fields_revision_adds_seven_nullable_columns_and_keeps_existing_rows(
    bed,
) -> None:
    _migrate(bed, "upgrade", _UNCONSUMED_DIGEST)
    _execute(bed, _JUDGEMENT)
    _execute(bed, _LABEL, 1, "none")
    assert _extended_columns(bed) == set()

    _migrate(bed, "upgrade", _EXTENDED)

    assert _version(bed) == _EXTENDED
    assert _extended_columns(bed) == _EXTENDED_COLUMNS
    assert _fetch(
        bed,
        'SELECT (SELECT "blockEffect" IS NULL FROM memory_usefulness_judgement), '
        '(SELECT "value" IS NULL AND "alreadyKnown" IS NULL AND "usefulShare" IS NULL '
        'AND "possiblyOutdated" IS NULL AND "hasDuplicate" IS NULL '
        'AND "duplicateOfMemoryId" IS NULL FROM memory_usefulness_label), '
        "(SELECT count(*) FROM memory_usefulness_judgement), "
        "(SELECT count(*) FROM memory_usefulness_label)",
    ) == [(True, True, 1, 1)]


def test_the_extended_fields_checks_are_validated_after_the_upgrade(bed) -> None:
    _migrate(bed, "upgrade", _EXTENDED)
    assert _extended_check_state(bed) == _extended_checks_validated()


@pytest.mark.parametrize(("name", "spec"), sorted(_EXTENDED_CHECKS.items()))
def test_each_extended_check_accepts_its_values_and_null_and_rejects_any_other(
    bed, name: str, spec: tuple[str, str, tuple[str, ...]]
) -> None:
    table, column, values = spec
    _migrate(bed, "upgrade", _EXTENDED)
    _execute(bed, _JUDGEMENT)
    _execute(bed, _LABEL, 1, None)
    update = f'UPDATE {table} SET "{column}" = $1'
    for accepted in (*values, None):
        _execute(bed, update, accepted)
        assert _fetch(bed, f'SELECT "{column}" FROM {table}') == [(accepted,)]
    for rejected in ("bogus", "", " ", values[0].upper(), f"{values[0]} ", "x" * 5_000):
        with pytest.raises(asyncpg.CheckViolationError, match=name):
            _execute(bed, update, rejected)
    assert _fetch(bed, f'SELECT "{column}" FROM {table}') == [(None,)]


def test_the_extended_fields_check_does_not_reject_the_columns_of_the_previous_revision(
    bed,
) -> None:
    _migrate(bed, "upgrade", _EXTENDED)
    _execute(bed, _JUDGEMENT)
    _execute(bed, _LABEL, 1, "none")
    _execute(bed, _WRITER_JUDGEMENT, "u9", 9)
    assert _fetch(
        bed,
        'SELECT count(*) FROM memory_usefulness_judgement WHERE "blockEffect" IS NULL',
    ) == [(2,)]


def test_the_duplicate_pointer_takes_any_integer_and_has_no_check_and_no_foreign_key(bed) -> None:
    _migrate(bed, "upgrade", _EXTENDED)
    _execute(bed, _JUDGEMENT)
    _execute(bed, _LABEL, 1, None)
    for pointer in (999_999, 0, -1, 2_147_483_647, None):
        _execute(bed, 'UPDATE memory_usefulness_label SET "duplicateOfMemoryId" = $1', pointer)
    assert _fetch(
        bed,
        "SELECT count(*) FROM pg_constraint c JOIN pg_attribute a ON a.attrelid = c.conrelid "
        "AND a.attnum = ANY (c.conkey) WHERE a.attname = 'duplicateOfMemoryId' "
        "AND c.conrelid = 'memory_usefulness_label'::regclass",
    ) == [(0,)]
    _execute(bed, 'UPDATE memory_usefulness_label SET "hasDuplicate" = true')
    assert _fetch(bed, 'SELECT "hasDuplicate" FROM memory_usefulness_label') == [(True,)]


def test_the_extended_fields_downgrade_drops_the_checks_and_the_columns_and_keeps_the_rows(
    bed,
) -> None:
    _migrate(bed, "upgrade", _EXTENDED)
    _execute(bed, _JUDGEMENT)
    _execute(bed, _LABEL, 1, "none")
    _execute(
        bed, 'UPDATE memory_usefulness_label SET "value" = \'critical\', "hasDuplicate" = true'
    )
    _execute(bed, "UPDATE memory_usefulness_judgement SET \"blockEffect\" = 'helped'")

    _migrate(bed, "downgrade", _UNCONSUMED_DIGEST)

    assert _version(bed) == _UNCONSUMED_DIGEST
    assert _extended_columns(bed) == set()
    assert _extended_check_state(bed) == []
    assert _fetch(
        bed,
        "SELECT (SELECT count(*) FROM memory_usefulness_judgement), "
        "(SELECT count(*) FROM memory_usefulness_label)",
    ) == [(1, 1)]

    _migrate(bed, "upgrade", _EXTENDED)
    assert _extended_columns(bed) == _EXTENDED_COLUMNS
    assert _extended_check_state(bed) == _extended_checks_validated()


def test_a_rerun_of_the_extended_fields_revision_keeps_the_values_and_replaces_the_checks(
    bed,
) -> None:
    _migrate(bed, "upgrade", _EXTENDED)
    _execute(bed, _JUDGEMENT)
    _execute(bed, _LABEL, 1, "none")
    _execute(bed, "UPDATE memory_usefulness_label SET \"value\" = 'helpful'")
    _execute(
        bed, "ALTER TABLE memory_usefulness_label DROP CONSTRAINT ck_memory_usefulness_label_value"
    )

    _migrate(bed, "stamp", _UNCONSUMED_DIGEST)
    _migrate(bed, "upgrade", _EXTENDED)

    assert _version(bed) == _EXTENDED
    assert _extended_columns(bed) == _EXTENDED_COLUMNS
    assert _fetch(bed, 'SELECT "value" FROM memory_usefulness_label') == [("helpful",)]
    assert _extended_check_state(bed) == _extended_checks_validated()
    with pytest.raises(asyncpg.CheckViolationError):
        _execute(bed, "UPDATE memory_usefulness_label SET \"value\" = 'bogus'")


async def test_the_extended_fields_revision_validates_only_after_its_ddl_lock_is_gone(bed) -> None:
    """Held just before its first VALIDATE statement, the revision has committed its columns and its
    NOT VALID checks: a writer gets through and a value outside a set is already refused."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _UNCONSUMED_DIGEST)
    await asyncio.to_thread(_execute, bed, _LABEL, 1, "none")
    gate, writer = await asyncio.gather(*(asyncpg.connect(**_dsn(bed)) for _ in range(2)))
    try:
        await gate.execute(_PAUSE_BEFORE_VALIDATE)
        await gate.execute("SELECT pg_advisory_lock($1, $2)", *_PAUSE_KEY)
        migration = asyncio.create_task(asyncio.to_thread(_migrate, bed, "upgrade", _EXTENDED))

        async def paused() -> bool:
            return bool(
                await gate.fetchval(
                    "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                    "AND classid = $1 AND objid = $2",
                    *_PAUSE_KEY,
                )
            )

        try:
            await _wait_until(paused, "the migration to reach its VALIDATE statement")
            assert await gate.fetch(_EXTENDED_CHECK_STATE, sorted(_EXTENDED_CHECKS)) == [
                (name, False) for name in sorted(_EXTENDED_CHECKS)
            ]
            assert not await gate.fetchval(
                "SELECT count(*) FROM pg_locks l JOIN pg_class c ON c.oid = l.relation "
                "WHERE c.relname = ANY ($1) AND l.mode = 'AccessExclusiveLock'",
                ["memory_usefulness_label", "memory_usefulness_judgement"],
            )
            await writer.execute("SET lock_timeout = '3s'")
            await writer.execute(_LABEL, 2, "none")
            await writer.execute(
                "UPDATE memory_usefulness_label SET \"value\" = 'helpful' WHERE id = 2"
            )
            with pytest.raises(asyncpg.CheckViolationError):
                await writer.execute(
                    "UPDATE memory_usefulness_label SET \"value\" = 'bogus' WHERE id = 2"
                )
        finally:
            await gate.execute("SELECT pg_advisory_unlock_all()")
        await migration
    finally:
        await asyncio.gather(gate.close(), writer.close())
    assert _extended_check_state(bed) == _extended_checks_validated()
    assert _fetch(bed, "SELECT count(*) FROM memory_usefulness_label") == [(2,)]


_SESSION_AGENT_ID = "0019_session_memory_agent_id"


def _session_agent_id_columns(url: str) -> set[tuple]:
    return {row for row in _columns(url, "agentId") if row[0] == "session_memory"}


def test_the_session_agent_id_revision_adds_one_nullable_column_without_a_default(bed) -> None:
    _migrate(bed, "upgrade", _EXTENDED)
    assert _session_agent_id_columns(bed) == set()

    _migrate(bed, "upgrade", _SESSION_AGENT_ID)

    assert _version(bed) == _SESSION_AGENT_ID
    assert _session_agent_id_columns(bed) == {("session_memory", "agentId", "YES", "")}


def test_the_session_agent_id_downgrade_drops_the_column_and_a_second_upgrade_restores_it(
    bed,
) -> None:
    _migrate(bed, "upgrade", _SESSION_AGENT_ID)

    _migrate(bed, "downgrade", _EXTENDED)

    assert _version(bed) == _EXTENDED
    assert _session_agent_id_columns(bed) == set()
    _migrate(bed, "upgrade", _SESSION_AGENT_ID)
    assert _session_agent_id_columns(bed) == {("session_memory", "agentId", "YES", "")}


_OVERVIEW_COUNTS = "0020_overview_count_indexes"
_OVERVIEW_DEFINITIONS = {
    "ix_memory_entity_mention_userId": ('memory_entity_mention USING btree ("userId")'),
    "ix_memory_entity_userId": 'memory_entity USING btree ("userId")',
    "ix_session_memory_userId_docPath_knowledge": (
        'session_memory USING btree ("userId", "docPath") '
        "WHERE ((tier)::text = 'knowledge'::text)"
    ),
    "ix_session_memory_userId_knowledgeType": (
        'session_memory USING btree ("userId", "knowledgeType") WHERE ("knowledgeType" IS NOT NULL)'
    ),
}
_OVERVIEW_INDEX_STATE = (
    "SELECT c.relname, i.indisvalid, i.indisready, pg_get_indexdef(i.indexrelid) "
    "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = ANY($1) "
    "ORDER BY c.relname"
)
_SEED_KNOWLEDGE_ROWS = """
INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier, "knowledgeType", "docPath")
SELECT 'u' || (g % 20), '2026-01-01T00:00:00Z', 'user', 'row ' || g, '2026-01-01T00:00:00Z',
       CASE WHEN g % 10 = 0 THEN 'knowledge' ELSE 'working' END,
       CASE WHEN g % 10 = 0 THEN 'fact' END,
       CASE WHEN g % 10 = 0 THEN '/doc/' || (g % 7) END
FROM generate_series(1, 4000) g;
ANALYZE session_memory
"""


def _overview_indexes(url: str) -> dict[str, tuple[bool, bool, str]]:
    """The four count indexes: name -> (valid, ready, definition from the table name on)."""
    rows = _fetch(url, _OVERVIEW_INDEX_STATE, list(_OVERVIEW_DEFINITIONS))
    return {
        name: (valid, ready, definition.split(" ON public.")[1])
        for name, valid, ready, definition in rows
    }


def _overview_read_plan(url: str, read: Callable[..., Coroutine], keep: str) -> str:
    """The GENERIC plan of the statement that ``read`` sends, with ``keep`` as the only index left.

    A generic plan hides the bound values from the planner, so it proves that the statement text
    carries the predicate of a partial index. The competing indexes are dropped inside a
    transaction that rolls back."""

    async def run() -> str:
        engine = create_async_engine(url)
        sent: list[tuple[str, tuple]] = []

        @event.listens_for(engine.sync_engine, "before_cursor_execute")
        def _capture(_connection, _cursor, statement, parameters, _context, _many) -> None:  # noqa: ANN001
            if "FROM session_memory" in statement:
                sent.append((statement, tuple(parameters)))

        try:
            await read(async_sessionmaker(engine, expire_on_commit=False), user_id="u0")
        finally:
            await engine.dispose()
        # A count that leaves out hidden rows sends the hidden-row read second. The partial
        # index of the revision under test serves the first read.
        (statement, parameters), *_hidden_read = sent
        connection = await asyncpg.connect(**_dsn(url))
        try:
            transaction = connection.transaction()
            await transaction.start()
            for (name,) in await connection.fetch(_COMPETING_INDEXES, [keep]):
                await connection.execute(f'DROP INDEX "{name}"')
            await connection.execute(
                "SET LOCAL plan_cache_mode = force_generic_plan; "
                "SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off"
            )
            await connection.execute(f"PREPARE overview_read AS {statement}")
            arguments = ", ".join(repr(value) for value in parameters)
            plan = "\n".join(
                row[0]
                for row in await connection.fetch(f"EXPLAIN EXECUTE overview_read({arguments})")
            )
            await transaction.rollback()
            return plan
        finally:
            await connection.close()

    return _run(run)


def test_the_overview_count_revision_builds_four_valid_btree_indexes_the_reads_use(bed) -> None:
    _migrate(bed, "upgrade", _SESSION_AGENT_ID)
    _execute(bed, _SEED_KNOWLEDGE_ROWS)
    assert _overview_indexes(bed) == {}

    _migrate(bed, "upgrade", _OVERVIEW_COUNTS)

    assert _version(bed) == _OVERVIEW_COUNTS
    assert _overview_indexes(bed) == {
        name: (True, True, definition) for name, definition in _OVERVIEW_DEFINITIONS.items()
    }
    for keep, read in (
        ("ix_session_memory_userId_knowledgeType", stats.knowledge_type_counts),
        ("ix_session_memory_userId_docPath_knowledge", stats.count_knowledge_docs),
    ):
        plan = _overview_read_plan(bed, read, keep)
        assert f'using "{keep}" on session_memory' in plan, (keep, plan)
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(4000,)]


def test_a_second_run_of_the_overview_count_revision_changes_nothing(bed) -> None:
    _migrate(bed, "upgrade", _OVERVIEW_COUNTS)
    before = _fetch(
        bed,
        "SELECT c.relname, c.oid::int FROM pg_class c WHERE c.relname = ANY($1) ORDER BY 1",
        list(_OVERVIEW_DEFINITIONS),
    )

    _migrate(bed, "stamp", _SESSION_AGENT_ID)
    _migrate(bed, "upgrade", _OVERVIEW_COUNTS)

    assert _version(bed) == _OVERVIEW_COUNTS
    assert len(before) == 4
    assert (
        _fetch(
            bed,
            "SELECT c.relname, c.oid::int FROM pg_class c WHERE c.relname = ANY($1) ORDER BY 1",
            list(_OVERVIEW_DEFINITIONS),
        )
        == before
    )


def test_the_overview_count_downgrade_drops_only_its_indexes_and_a_second_run_repeats_it(
    bed,
) -> None:
    _migrate(bed, "upgrade", _SESSION_AGENT_ID)
    _execute(bed, _SEED_KNOWLEDGE_ROWS)
    others = _fetch(bed, "SELECT count(*) FROM pg_indexes WHERE schemaname = 'public'")
    _migrate(bed, "upgrade", _OVERVIEW_COUNTS)

    _migrate(bed, "downgrade", _SESSION_AGENT_ID)

    assert _version(bed) == _SESSION_AGENT_ID
    assert _overview_indexes(bed) == {}
    assert _fetch(bed, "SELECT count(*) FROM pg_indexes WHERE schemaname = 'public'") == others
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(4000,)]
    _migrate(bed, "stamp", _OVERVIEW_COUNTS)
    _migrate(bed, "downgrade", _SESSION_AGENT_ID)
    assert _overview_indexes(bed) == {}
    _migrate(bed, "upgrade", _OVERVIEW_COUNTS)
    assert set(_overview_indexes(bed)) == set(_OVERVIEW_DEFINITIONS)


async def test_the_overview_count_revision_recovers_from_an_invalid_leftover(bed) -> None:
    """A build that waits on an older write transaction past ``lock_timeout`` fails and leaves an
    INVALID index. The next upgrade drops it and builds a valid one."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _SESSION_AGENT_ID)
    writer, builder = await asyncio.gather(*(asyncpg.connect(**_dsn(bed)) for _ in range(2)))
    try:
        transaction = writer.transaction()
        await transaction.start()
        await writer.execute(
            'INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier) '
            "VALUES ('u1', '2026-01-01T00:00:00Z', 'user', 'x', '2026-01-01T00:00:00Z', 'working')"
        )
        await builder.execute("SET lock_timeout = '300ms'")
        with pytest.raises(asyncpg.LockNotAvailableError):
            await builder.execute(
                'CREATE INDEX CONCURRENTLY "ix_session_memory_userId_knowledgeType" ON session_memory ("userId")'
            )
        await transaction.rollback()
    finally:
        await asyncio.gather(writer.close(), builder.close())
    leftover = await asyncio.to_thread(_overview_indexes, bed)
    assert leftover["ix_session_memory_userId_knowledgeType"][0] is False

    await asyncio.to_thread(_migrate, bed, "upgrade", _OVERVIEW_COUNTS)

    assert await asyncio.to_thread(_overview_indexes, bed) == {
        name: (True, True, definition) for name, definition in _OVERVIEW_DEFINITIONS.items()
    }


_DROP_MENTION = "0021_drop_mention_entityid_index"
_MENTION_PLAIN = "ix_memory_entity_mention_entityId"
_MENTION_PAIR = "uq_memory_entity_mention_pair"
_MENTION_INDEX_STATE = (
    "SELECT c.relname, i.indisvalid, i.indisready, i.indisunique, pg_get_indexdef(i.indexrelid) "
    "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
    "WHERE c.relname = ANY($1) ORDER BY c.relname"
)
_SEED_MENTIONS = """
INSERT INTO memory_entity_mention ("entityId", "memoryId", "userId")
SELECT g % 2000, g, 'u1' FROM generate_series(1, 20000) g;
ANALYZE memory_entity_mention
"""
_MENTION_ENTITY_READ = 'EXPLAIN SELECT "memoryId" FROM memory_entity_mention WHERE "entityId" = 7'
_MENTION_PLAIN_DEFINITION = 'memory_entity_mention USING btree ("entityId")'
_MENTION_PAIR_DEFINITION = 'memory_entity_mention USING btree ("entityId", "memoryId")'


def _mention_indexes(url: str) -> dict[str, tuple[bool, bool, bool, str]]:
    """The two ``"entityId"`` indexes: name -> (valid, ready, unique, definition from the table)."""
    rows = _fetch(url, _MENTION_INDEX_STATE, [_MENTION_PLAIN, _MENTION_PAIR])
    return {
        name: (valid, ready, unique, definition.split(" ON public.")[1])
        for name, valid, ready, unique, definition in rows
    }


def test_the_drop_mention_revision_drops_the_plain_index_and_keeps_the_pair_index(bed) -> None:
    _migrate(bed, "upgrade", _OVERVIEW_COUNTS)
    _execute(bed, _SEED_MENTIONS)
    before = _mention_indexes(bed)
    assert before[_MENTION_PLAIN] == (True, True, False, _MENTION_PLAIN_DEFINITION)

    _migrate(bed, "upgrade", _DROP_MENTION)

    assert _version(bed) == _DROP_MENTION
    assert _mention_indexes(bed) == {_MENTION_PAIR: before[_MENTION_PAIR]}
    assert before[_MENTION_PAIR] == (True, True, True, _MENTION_PAIR_DEFINITION)
    plan = "\n".join(row[0] for row in _fetch(bed, _MENTION_ENTITY_READ))
    assert _MENTION_PAIR in plan, plan
    assert _fetch(bed, "SELECT count(*) FROM memory_entity_mention") == [(20000,)]


def test_a_second_run_of_the_drop_mention_revision_changes_nothing(bed) -> None:
    _migrate(bed, "upgrade", _DROP_MENTION)
    before = _mention_indexes(bed)

    _migrate(bed, "stamp", _OVERVIEW_COUNTS)
    _migrate(bed, "upgrade", _DROP_MENTION)

    assert _version(bed) == _DROP_MENTION
    assert _mention_indexes(bed) == before
    assert set(before) == {_MENTION_PAIR}


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(f'DROP INDEX "{_MENTION_PAIR}"', id="missing"),
        pytest.param(
            "UPDATE pg_index SET indisvalid = false "
            f"WHERE indexrelid = '{_MENTION_PAIR}'::regclass",
            id="invalid",
        ),
        pytest.param(
            "UPDATE pg_index SET indisready = false "
            f"WHERE indexrelid = '{_MENTION_PAIR}'::regclass",
            id="not-ready",
        ),
    ],
)
def test_the_drop_mention_upgrade_raises_and_keeps_the_plain_index_without_a_usable_pair_index(
    bed, damage: str
) -> None:
    _migrate(bed, "upgrade", _OVERVIEW_COUNTS)
    _execute(bed, damage)

    with pytest.raises(RuntimeError, match=_MENTION_PAIR):
        _migrate(bed, "upgrade", _DROP_MENTION)

    assert _version(bed) == _OVERVIEW_COUNTS
    assert _mention_indexes(bed)[_MENTION_PLAIN] == (True, True, False, _MENTION_PLAIN_DEFINITION)


def test_the_drop_mention_downgrade_builds_a_valid_plain_index_and_a_second_run_repeats_it(
    bed,
) -> None:
    _migrate(bed, "upgrade", _OVERVIEW_COUNTS)
    _execute(bed, _SEED_MENTIONS)
    _migrate(bed, "upgrade", _DROP_MENTION)
    pair = _mention_indexes(bed)[_MENTION_PAIR]

    _migrate(bed, "downgrade", _OVERVIEW_COUNTS)

    assert _version(bed) == _OVERVIEW_COUNTS
    assert _mention_indexes(bed) == {
        _MENTION_PLAIN: (True, True, False, _MENTION_PLAIN_DEFINITION),
        _MENTION_PAIR: pair,
    }
    assert _fetch(bed, "SELECT count(*) FROM memory_entity_mention") == [(20000,)]
    _migrate(bed, "stamp", _DROP_MENTION)
    _migrate(bed, "downgrade", _OVERVIEW_COUNTS)
    assert _mention_indexes(bed)[_MENTION_PLAIN][:2] == (True, True)
    _migrate(bed, "upgrade", _DROP_MENTION)
    assert set(_mention_indexes(bed)) == {_MENTION_PAIR}


async def test_the_drop_mention_downgrade_replaces_an_invalid_leftover_of_a_failed_build(
    bed,
) -> None:
    """A build that waits on an older write transaction past ``lock_timeout`` fails and leaves an
    INVALID index. The downgrade drops it and builds a valid one."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _DROP_MENTION)
    writer, builder = await asyncio.gather(*(asyncpg.connect(**_dsn(bed)) for _ in range(2)))
    try:
        transaction = writer.transaction()
        await transaction.start()
        await writer.execute(
            'INSERT INTO memory_entity_mention ("entityId", "memoryId", "userId") '
            "VALUES (1, 1, 'u1')"
        )
        await builder.execute("SET lock_timeout = '300ms'")
        with pytest.raises(asyncpg.LockNotAvailableError):
            await builder.execute(
                f'CREATE INDEX CONCURRENTLY "{_MENTION_PLAIN}" '
                'ON memory_entity_mention ("entityId")'
            )
        await transaction.rollback()
    finally:
        await asyncio.gather(writer.close(), builder.close())
    leftover = await asyncio.to_thread(_mention_indexes, bed)
    assert leftover[_MENTION_PLAIN][0] is False

    await asyncio.to_thread(_migrate, bed, "downgrade", _OVERVIEW_COUNTS)

    assert (await asyncio.to_thread(_mention_indexes, bed))[_MENTION_PLAIN] == (
        True,
        True,
        False,
        _MENTION_PLAIN_DEFINITION,
    )


async def test_the_not_exists_counts_equal_the_old_form_on_postgresql(bed) -> None:
    await asyncio.to_thread(_migrate, bed, "upgrade", "head")
    engine = create_async_engine(bed)
    try:
        sm = async_sessionmaker(engine, expire_on_commit=False)
        ids = await seed_mixed_turns(sm)
        for floor in (0, FLOOR):
            new = await stats.enrichment_backlog(sm, min_content_chars=floor)
            assert new == await old_enrichment_backlog(sm, min_content_chars=floor)
            assert 0 < new < len(ids)
            for user in ("u1", "u2"):
                counts = await stats.awaiting_embedding_by_project(
                    sm, user_id=user, min_content_chars=floor
                )
                old = await old_awaiting_embedding_counts(sm, user_id=user, min_content_chars=floor)
                assert counts == {project: n for project, n in old.items() if project != "/off"}
                assert counts
    finally:
        await engine.dispose()


async def test_a_statement_timeout_in_an_overview_facet_leaves_the_shared_transaction_usable(
    bed,
) -> None:
    """PostgreSQL aborts the whole transaction on a timeout. The savepoint of the facet rolls back
    and the next facet on the same session still runs. Without the savepoint it does not."""
    engine = create_async_engine(bed)
    sleep, timeout = text("SELECT pg_sleep(5)"), text("SET LOCAL statement_timeout = '200ms'")

    async def slow(session) -> None:  # noqa: ANN001
        await session.execute(sleep)

    async def fast(session) -> int:  # noqa: ANN001
        return (await session.execute(text("SELECT 7"))).scalar_one()

    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            await session.execute(timeout)
            assert await reads._fail_open("slow", slow, session, nested_in=session) is None
            assert await reads._fail_open("fast", fast, session, nested_in=session) == 7
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            await session.execute(timeout)
            with pytest.raises(DBAPIError, match="statement timeout"):
                await slow(session)
            with pytest.raises(DBAPIError, match="current transaction is aborted"):
                await fast(session)
    finally:
        await engine.dispose()


_LATEST_TEXT_MD5 = "c9e4a7b2d158"
_RUN_LEDGER = "0022_subagent_turn_fact_run"
_RUN_INSERT = (
    'INSERT INTO subagent_turn_fact_run ("userId", "reportId", mode, arm, status, "createdAt") '
    "VALUES ('u1', $1, $2, 'shadow', 'ok', '2026-01-01T00:00:00Z')"
)


def test_the_run_ledger_revision_creates_the_table_with_its_key_and_index(bed) -> None:
    _migrate(bed, "upgrade", _LATEST_TEXT_MD5)
    assert _fetch(bed, "SELECT to_regclass('subagent_turn_fact_run')::text") == [(None,)]

    _migrate(bed, "upgrade", _RUN_LEDGER)

    assert _version(bed) == _RUN_LEDGER
    assert _fetch(
        bed,
        "SELECT count(*) FROM information_schema.columns WHERE table_name = 'subagent_turn_fact_run'",
    ) == [(len(SubagentTurnFactRun.__table__.c),)]
    assert _fetch(
        bed,
        "SELECT conname FROM pg_constraint "
        "WHERE conrelid = 'subagent_turn_fact_run'::regclass AND contype IN ('u', 'f') ORDER BY 1",
    ) == [("uq_subagent_turn_fact_run_reportId_mode",)]
    assert _fetch(
        bed,
        "SELECT indexname FROM pg_indexes WHERE tablename = 'subagent_turn_fact_run' "
        "AND indexname LIKE 'ix_%'",
    ) == [("ix_subagent_turn_fact_run_userId_createdAt",)]


def test_the_run_ledger_closes_a_report_and_mode_to_one_row_and_defaults_its_counters(bed) -> None:
    _migrate(bed, "upgrade", _RUN_LEDGER)

    _execute(bed, _RUN_INSERT, 7, "shadow")
    _execute(bed, _RUN_INSERT, 7, "on")

    with pytest.raises(asyncpg.UniqueViolationError):
        _execute(bed, _RUN_INSERT, 7, "shadow")
    assert _fetch(
        bed,
        'SELECT items, rejects, folded, "newRows", "wouldSupersede", "inputChars", windows, '
        '"truncatedWindows", "costUsd", model, "promptHash" FROM subagent_turn_fact_run '
        "WHERE mode = 'on'",
    ) == [(0, 0, 0, 0, 0, 0, 0, 0, 0.0, None, None)]


def test_the_run_ledger_downgrade_drops_the_table_and_the_upgrade_rebuilds_it(bed) -> None:
    _migrate(bed, "upgrade", _RUN_LEDGER)
    _execute(bed, _RUN_INSERT, 7, "shadow")

    _migrate(bed, "downgrade", _LATEST_TEXT_MD5)

    assert _version(bed) == _LATEST_TEXT_MD5
    assert _fetch(bed, "SELECT to_regclass('subagent_turn_fact_run')::text") == [(None,)]
    assert _fetch(
        bed, "SELECT count(*) FROM pg_indexes WHERE indexname LIKE 'ix_subagent_turn_fact_run_%'"
    ) == [(0,)]

    _migrate(bed, "upgrade", _RUN_LEDGER)
    assert _fetch(bed, "SELECT count(*) FROM subagent_turn_fact_run") == [(0,)]


_HIDDEN_INDEX = "0023_hidden_row_marker_index"
_HIDDEN_INDEX_NAME = "ix_session_memory_userId_subagent_hidden"
_HIDDEN_INDEX_DEFINITION = (
    'session_memory USING btree ("userId") WHERE (("isLatest" IS FALSE) AND '
    "((\"originClass\")::text = 'agent'::text) AND ((\"sessionKind\")::text = 'subagent'::text) AND "
    '("supersededBy" IS NULL))'
)
_HIDDEN_INDEX_STATE = (
    "SELECT i.indisvalid, i.indisready, pg_get_indexdef(i.indexrelid) FROM pg_index i "
    "JOIN pg_class c ON c.oid = i.indexrelid WHERE c.relname = $1"
)


def _hidden_index(url: str) -> list[tuple]:
    return [
        (valid, ready, definition.split(" ON public.")[1])
        for valid, ready, definition in _fetch(url, _HIDDEN_INDEX_STATE, _HIDDEN_INDEX_NAME)
    ]


def test_the_hidden_marker_revision_builds_one_valid_partial_index(bed) -> None:
    _migrate(bed, "upgrade", _RUN_LEDGER)
    _execute(bed, _SEED_KNOWLEDGE_ROWS)
    assert _hidden_index(bed) == []

    _migrate(bed, "upgrade", _HIDDEN_INDEX)

    assert _version(bed) == _HIDDEN_INDEX
    assert _hidden_index(bed) == [(True, True, _HIDDEN_INDEX_DEFINITION)]
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(4000,)]


def test_a_second_run_of_the_hidden_marker_revision_changes_nothing(bed) -> None:
    _migrate(bed, "upgrade", _HIDDEN_INDEX)
    sql = "SELECT c.oid::int FROM pg_class c WHERE c.relname = $1"
    before = _fetch(bed, sql, _HIDDEN_INDEX_NAME)

    _migrate(bed, "stamp", _RUN_LEDGER)
    _migrate(bed, "upgrade", _HIDDEN_INDEX)

    assert _version(bed) == _HIDDEN_INDEX
    assert len(before) == 1 and _fetch(bed, sql, _HIDDEN_INDEX_NAME) == before


def test_the_hidden_marker_downgrade_drops_only_its_index_and_a_second_run_repeats_it(bed) -> None:
    _migrate(bed, "upgrade", _RUN_LEDGER)
    _execute(bed, _SEED_KNOWLEDGE_ROWS)
    others = _fetch(bed, "SELECT count(*) FROM pg_indexes WHERE schemaname = 'public'")
    _migrate(bed, "upgrade", _HIDDEN_INDEX)

    _migrate(bed, "downgrade", _RUN_LEDGER)

    assert _version(bed) == _RUN_LEDGER
    assert _hidden_index(bed) == []
    assert _fetch(bed, "SELECT count(*) FROM pg_indexes WHERE schemaname = 'public'") == others
    assert _fetch(bed, "SELECT count(*) FROM session_memory") == [(4000,)]
    _migrate(bed, "stamp", _HIDDEN_INDEX)
    _migrate(bed, "downgrade", _RUN_LEDGER)
    assert _hidden_index(bed) == []
    _migrate(bed, "upgrade", _HIDDEN_INDEX)
    assert len(_hidden_index(bed)) == 1


_RECALL_TOTAL = "0024_recall_total"


def _recall_total_tables(url: str) -> list[tuple]:
    return _fetch(
        url,
        "SELECT column_name, is_nullable FROM information_schema.columns "
        "WHERE table_name = 'memory_recall_total' ORDER BY column_name",
    )


def test_the_recall_total_revision_creates_the_table_and_the_downgrade_drops_it(bed) -> None:
    _migrate(bed, "upgrade", _HIDDEN_INDEX)
    assert _recall_total_tables(bed) == []

    _migrate(bed, "upgrade", _RECALL_TOTAL)

    assert _version(bed) == _RECALL_TOTAL
    assert _recall_total_tables(bed) == [
        ("since", "NO"),
        ("totalProbableMisses", "NO"),
        ("totalRecalls", "NO"),
        ("updatedAt", "NO"),
        ("userId", "NO"),
    ]
    _execute(
        bed,
        "INSERT INTO memory_recall_total (\"userId\", since, \"updatedAt\") VALUES ('u', 's', 'n')",
    )
    assert _fetch(bed, 'SELECT "totalRecalls", "totalProbableMisses" FROM memory_recall_total') == [
        (0, 0)
    ]

    _migrate(bed, "downgrade", _HIDDEN_INDEX)

    assert _version(bed) == _HIDDEN_INDEX
    assert _recall_total_tables(bed) == []
    _migrate(bed, "upgrade", _RECALL_TOTAL)
    assert _fetch(bed, "SELECT count(*) FROM memory_recall_total") == [(0,)]


def test_concurrent_writers_of_the_recall_totals_lose_no_count_on_postgresql(bed) -> None:
    _migrate(bed, "upgrade", _RECALL_TOTAL)
    writers, users, per_writer = 24, ("u1", "u2", "u3"), 5

    async def write(sm: async_sessionmaker, writer: int) -> None:
        async with sm() as session:
            deltas = [
                (user, per_writer, writer % 2, f"2026-01-01T00:00:{writer:02d}Z") for user in users
            ]
            await recall_total.add_totals(session, deltas[::-1] if writer % 2 else deltas)
            await session.commit()

    async def run() -> None:
        engine = create_async_engine(bed, pool_size=writers)
        try:
            sm = async_sessionmaker(engine, expire_on_commit=False)
            await asyncio.gather(*(write(sm, writer) for writer in range(writers)))
        finally:
            await engine.dispose()

    _run(run)

    assert _fetch(
        bed,
        'SELECT "userId", "totalRecalls", "totalProbableMisses" FROM memory_recall_total '
        'ORDER BY "userId"',
    ) == [(user, writers * per_writer, writers // 2) for user in users]
