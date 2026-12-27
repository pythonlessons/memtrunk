"""The ids of the client turns go into several subqueries, so that PostgreSQL hashes each one."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from sqlalchemy import select

from memtrunk_memory.repositories import retention_skip
from memtrunk_memory.shared.models import MemoryCaptureTurn
from tests import enrichment_retention_support as aged
from tests import test_digest_chunk_coverage as coverage
from tests.test_enrichment_retention_skip import CLIENT

sm = coverage.sm


async def test_the_client_turns_are_split_over_several_subqueries(sm, monkeypatch) -> None:
    """Five client turns in groups of two make three subqueries. Only the last one holds the
    fifth turn."""
    monkeypatch.setattr(retention_skip, "_IDS_PER_SUBQUERY", 2)
    await aged.settings(digests=True)
    client = {await aged.capture(sm, f"{CLIENT} {number}", 10) for number in range(5)}
    await aged.capture(sm, "of the person", 10)

    condition = await retention_skip.deleted_by_retention(sm)

    statement = select(MemoryCaptureTurn.id).where(condition)
    async with sm() as session:
        assert set(await session.scalars(statement)) == client
    assert str(statement.compile(sm.kw["bind"])).count("json_each") == 3
