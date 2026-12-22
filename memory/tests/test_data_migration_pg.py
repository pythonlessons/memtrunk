"""Tier-2 live-PostgreSQL proof that the data copy accepts a source at the gateway's schema.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (see
test_migration_revisions_pg.py for the role it needs). The source is a scratch database at the
baseline revision, which holds exactly the tables and columns that a gateway database held. The
target is a scratch database at the head revision. Every database name ends in ``_scratch``, and
the bed is never touched beyond the databases that this module creates and drops.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest

from memtrunk_memory.shared import data_migration as dm
from tests.test_migration_revisions_pg import (
    _DIRECT_URL,
    _execute,
    _fetch,
    _migrate,
    _url,
)

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

_BASELINE = "0001_memory_baseline"
_SOURCE_HEAD = "gateway-head-scratch"
_TARGET_ONLY_NEW = ("memory_dedup_label", "session_memory_archive", "subagent_turn_fact_run")
_EVENT = (
    'INSERT INTO memory_injection_event (id, ts, "userId", outcome, "rowCount", "injectedChars", '
    '"candidateIds", "candidateScores", "candidateDenseScores", "renderedIds", "poolIds") '
    "VALUES ($1, '2026-01-01T00:00:00Z', 'u1', 'injected', 1, 10, '[1]', '[0.5]', '[0.4]', '[1]', "
    "'[1]')"
)


def _scratch_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}_scratch"


def _create(name: str, template: str | None = None) -> str:
    suffix = f' TEMPLATE "{template}"' if template else ""
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"{suffix}')
    return name


def _drop(*names: str) -> None:
    for name in names:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture(scope="module")
def source_template() -> Iterator[str]:
    name = _create(_scratch_name("mtdms"))
    try:
        _migrate(_url(name), "upgrade", _BASELINE)
        _execute(_url(name), "CREATE TABLE alembic_version (version_num TEXT NOT NULL)")
        _execute(_url(name), "INSERT INTO alembic_version VALUES ($1)", _SOURCE_HEAD)
        yield name
    finally:
        _drop(name)


@pytest.fixture(scope="module")
def target_template() -> Iterator[str]:
    name = _create(_scratch_name("mtdmt"))
    try:
        _migrate(_url(name), "upgrade", "head")
        yield name
    finally:
        _drop(name)


@pytest.fixture
def pair(source_template: str, target_template: str) -> Iterator[tuple[str, str]]:
    source = _create(_scratch_name("mtdms"), source_template)
    target = _create(_scratch_name("mtdmt"), target_template)
    try:
        for event_id in (1, 2):
            _execute(_url(source), _EVENT, event_id)
        _execute(_url(source), "INSERT INTO memory_setting (key, value) VALUES ('k', '1')")
        yield _url(source), _url(target)
    finally:
        _drop(source, target)


def _count(url: str, table: str) -> int:
    return _fetch(url, f'SELECT count(*) FROM "{table}"')[0][0]


async def test_a_dry_run_reads_only_the_tables_a_gateway_source_holds(pair) -> None:
    source, target = pair
    statuses = await dm.dry_run(source, target, source_head=_SOURCE_HEAD)
    names = [status.name for status in statuses]
    assert names == [table.name for table in dm.COPIED_TABLES]
    assert not set(_TARGET_ONLY_NEW) & set(names)
    assert {s.name: s.source_count for s in statuses}["memory_injection_event"] == 2


async def test_a_copy_from_a_gateway_schema_verifies_and_leaves_target_only_data_alone(
    pair,
) -> None:
    source, target = pair
    record = await dm.apply(source, target, source_head=_SOURCE_HEAD, command_version="test")
    assert set(record.tables) == {table.name for table in dm.COPIED_TABLES}
    assert await dm.verify(source, target, source_head=_SOURCE_HEAD) == record.tables
    assert _count(target, "memory_injection_event") == 2
    assert _count(target, "memory_setting") == 1
    assert _fetch(
        target, 'SELECT count(*) FROM memory_injection_event WHERE "inblockDedup" IS NOT NULL'
    ) == [(0,)]
    assert [_count(target, table) for table in _TARGET_ONLY_NEW] == [0, 0, 0]


async def test_a_second_apply_changes_nothing(pair) -> None:
    source, target = pair
    first = await dm.apply(source, target, source_head=_SOURCE_HEAD, command_version="test")
    second = await dm.apply(source, target, source_head=_SOURCE_HEAD, command_version="test")
    assert second.tables == first.tables
    assert _count(target, "memory_injection_event") == 2


async def test_finalize_erases_the_copied_tables_of_a_gateway_schema(pair) -> None:
    source, target = pair
    await dm.apply(source, target, source_head=_SOURCE_HEAD, command_version="test")
    erased = await dm.finalize(source, target, source_head=_SOURCE_HEAD)
    assert erased == [table.name for table in dm.COPIED_TABLES]
    assert _count(source, "memory_injection_event") == 0
    assert _count(target, "memory_injection_event") == 2
