"""A linked key that goes off during a model call stores nothing, on PostgreSQL.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set. The two
sides use separate connections and READ COMMITTED snapshots.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import os

import pytest

from tests import linked_deep_scenarios as scenarios
from tests.test_calls_outside_transactions_pg import bed  # noqa: F401 (fixtures)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)


@pytest.mark.parametrize("commit", scenarios.COMMITS)
@pytest.mark.parametrize(
    ("place", "point"),
    [
        ("digest", "digest"),
        ("digest", "synthesis"),
        ("mining", "facts"),
        ("report", "single"),
        ("turns", "single"),
    ],
)
async def test_a_linked_switch_that_commits_during_a_call_stores_nothing(
    bed, monkeypatch, place: str, point: str, commit: str
) -> None:
    await scenarios.linked_switch_inside(bed, monkeypatch, place, point, commit)


@pytest.mark.parametrize("commit", [None, *scenarios.COMMITS])
async def test_an_agent_report_is_not_stored_for_a_linked_project_that_is_off(
    bed, monkeypatch, commit: str | None
) -> None:
    await scenarios.report_persist(bed, monkeypatch, commit)
