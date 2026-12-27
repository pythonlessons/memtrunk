"""Live PostgreSQL proof that a principal delete reads a switch-off that commits during it.

Runs only when MEMTRUNK_TEST_PG_DIRECT_URL is set. The module migrates its own scratch database.
SQLite cannot show this, because it has one writer.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from memtrunk_memory.repositories import principals
from memtrunk_memory.repositories.enrichment_backlog import off_user_ids
from memtrunk_memory.shared.principal import PrincipalSnapshot
from tests.erase_race_support import waits_for_a_lock
from tests.settings_support import reset_settings_caches
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)


def _snapshot(user_id: str, *, self_on: bool) -> PrincipalSnapshot:
    return PrincipalSnapshot(
        userId=user_id,
        enabled=True,
        approvedAt=None,
        role="member",
        orgId=None,
        memoryEnabled=True,
        memorySelfEnabled=self_on,
        memoryAdminEnabled=True,
        sessionContentOptIn=False,
        captureUnattributedEnabled=False,
        agentMemoryOptInAt=None,
        usefulnessJudgeOptInAt=None,
        usefulnessJudgeEnabledAt=None,
        usefulnessCrosscheckOptInAt=None,
        usefulnessJudgeEnabled=False,
    )


async def test_a_switch_off_that_commits_during_a_delete_keeps_the_row(
    pg_sessionmaker, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    sm = pg_sessionmaker
    user = f"test-drop-{uuid.uuid4().hex}"
    async with sm() as session, session.begin():
        await principals.upsert_principal(session, _snapshot(user, self_on=True))

    async def delete() -> None:
        async with sm() as session, session.begin():
            await principals.delete_principal(session, user)

    async with sm() as pusher, pusher.begin():  # The block commits after the delete waits.
        await principals.upsert_principal(pusher, _snapshot(user, self_on=False))
        task = asyncio.create_task(delete())
        assert await asyncio.wait_for(waits_for_a_lock(sm, task), 20)
    await asyncio.wait_for(task, 20)

    async with sm() as session:
        assert await off_user_ids(session, {user}) == {user}
