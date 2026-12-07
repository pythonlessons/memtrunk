"""Live-PostgreSQL proof that ``health_aggregate`` returns plain numbers.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The module creates its own scratch database that holds
only the ``memory_recall_stat`` table, built from the model, so it needs no pgvector and no
migration. It drops the database at the end.

PostgreSQL returns ``numeric`` for ``SUM(bigint)`` and asyncpg returns ``Decimal`` for it, while
SQLite returns ``int``. The SQLite tests of ``health_aggregate`` cannot show the difference. A
``Decimal`` in the result makes the JSON encoder of the admin route fail.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateIndex, CreateTable
from starlette.responses import JSONResponse

from memtrunk_memory.repositories.recall_stat import health_aggregate
from memtrunk_memory.shared.models import MemoryRecallStat
from tests.test_migration_revisions_pg import _execute, _url

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

_FLOOR = 0.3


def _create_statements() -> list[str]:
    table, dialect = MemoryRecallStat.__table__, postgresql.dialect()
    return [
        str(CreateTable(table).compile(dialect=dialect)),
        *(str(CreateIndex(index).compile(dialect=dialect)) for index in table.indexes),
    ]


@pytest.fixture(scope="module")
def scratch_url() -> Iterator[str]:
    name = f"mtrh_{uuid.uuid4().hex[:10]}_scratch"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        for statement in _create_statements():
            _execute(_url(name), statement)
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def session(scratch_url: str) -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(scratch_url)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as db_session:
            yield db_session
    finally:
        await engine.dispose()


@pytest.fixture
def user_id() -> str:
    return f"test-recall-health-{uuid.uuid4().hex}"


async def _seed(session: AsyncSession, user_id: str) -> None:
    """Two projects over two days, so every group sums at least one row and some sum two."""
    today = datetime.now(timezone.utc)
    days = (today.strftime("%Y-%m-%d"), (today - timedelta(days=1)).strftime("%Y-%m-%d"))
    rows = [
        (days[0], "alpha", "scoreBand", "5", 3),
        (days[0], "alpha", "scoreBand", "9", 2),
        (days[0], "alpha", "confidence", "low", 1),
        (days[0], "alpha", "confidence", "ok", 4),
        (days[0], "alpha", "tier", "semantic", 3),
        (days[0], "alpha", "tier", "episodic", 2),
        (days[0], "alpha", "outcome", "injected", 4),
        (days[0], "alpha", "outcome", "abstained", 1),
        (days[1], "alpha", "scoreBand", "5", 2),
        (days[1], "alpha", "confidence", "low", 2),
        (days[1], "alpha", "confidence", "ok", 1),
        (days[1], "alpha", "tier", "semantic", 2),
        (days[1], "alpha", "outcome", "injected", 1),
        (days[1], "alpha", "outcome", "empty", 2),
        (days[0], "beta", "scoreBand", "1", 4),
        (days[0], "beta", "confidence", "low", 3),
        (days[0], "beta", "confidence", "ok", 1),
        (days[0], "beta", "tier", "working", 4),
        (days[0], "beta", "outcome", "abstained", 3),
        (days[0], "beta", "outcome", "injected", 1),
    ]
    session.add_all(
        MemoryRecallStat(
            bucket=bucket, userId=user_id, project=project, metric=metric, key=key, count=count
        )
        for bucket, project, metric, key, count in rows
    )
    await session.commit()


def _assert_plain_numbers(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str)
            _assert_plain_numbers(item)
    else:
        assert value is None or type(value) in (int, float, str), (
            f"{type(value).__name__}: {value!r}"
        )


async def test_health_aggregate_returns_plain_numbers_on_postgres(
    session: AsyncSession, user_id: str
):
    await _seed(session, user_id)

    result = await health_aggregate(session, user_id, low_confidence_floor=_FLOOR)

    _assert_plain_numbers(result)
    assert result == {
        "sinceDays": 30,
        "lowConfidenceFloor": _FLOOR,
        "totalScoredRecalls": 12,
        "lowConfidenceRate": 0.5,
        "scoreDistribution": {"5": 5, "9": 2, "1": 4},
        "tiers": {"semantic": 5, "episodic": 2, "working": 4},
        "outcomes": {"injected": 6, "abstained": 4, "empty": 2},
        "byProject": {
            "alpha": {"recalls": 8, "lowConfidenceRate": 0.375},
            "beta": {"recalls": 4, "lowConfidenceRate": 0.75},
        },
    }


async def test_health_aggregate_result_encodes_with_stdlib_json(
    session: AsyncSession, user_id: str
):
    await _seed(session, user_id)

    result = await health_aggregate(session, user_id, low_confidence_floor=_FLOOR)

    assert json.loads(json.dumps(result)) == result
    assert json.loads(JSONResponse(result).body) == result


async def test_health_aggregate_with_no_rows_encodes_with_stdlib_json(
    session: AsyncSession, user_id: str
):
    result = await health_aggregate(session, user_id, low_confidence_floor=_FLOOR)

    _assert_plain_numbers(result)
    assert result["totalScoredRecalls"] == 0
    assert result["lowConfidenceRate"] is None
    assert result["byProject"] == {}
    assert json.loads(json.dumps(result)) == result
    assert json.loads(JSONResponse(result).body) == result
