"""Cases of the principal mirror on PostgreSQL. SQLite cannot show them, because it has one writer.

``test_project_share_pg.py`` imports and runs them. They use the database fixtures of
``test_nearest_semantic_facts_pg.py``, and each case uses fresh user ids.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest

from memtrunk_memory.ingestion import job_send_scope
from memtrunk_memory.repositories import principals
from memtrunk_memory.repositories.enrichment_backlog import off_user_ids
from memtrunk_memory.shared.principal import PrincipalSnapshot, ProjectStateSnapshot
from tests.erase_race_support import waits_for_a_lock
from tests.settings_support import reset_settings_caches

_PROJECT = "/p"


def _sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()


def _new_user() -> str:
    return f"test-mirror-{uuid.uuid4().hex}"


def _snapshot(user_id: str, *, self_on: bool = True, **changes: Any) -> PrincipalSnapshot:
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
        **changes,
    )


async def test_a_switch_off_that_commits_during_a_delete_keeps_the_row(
    pg_sessionmaker, monkeypatch: pytest.MonkeyPatch
):
    _sign_in(monkeypatch)
    sm = pg_sessionmaker
    user = _new_user()
    async with sm() as session, session.begin():
        await principals.upsert_principal(session, _snapshot(user))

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


async def test_a_delete_that_commits_between_the_two_reads_of_a_send_refuses_it(
    pg_sessionmaker, monkeypatch: pytest.MonkeyPatch
):
    _sign_in(monkeypatch)
    sm = pg_sessionmaker
    user = _new_user()
    blocked = ProjectStateSnapshot(_PROJECT, False, True, True, False, False)
    async with sm() as session, session.begin():
        await principals.upsert_principal(session, _snapshot(user, projects=(blocked,)))
    original = job_send_scope.load_inject_scopes

    async def delete_first(*args: Any, **kwargs: Any) -> Any:
        async with sm() as other, other.begin():
            await principals.delete_principal(other, user)
        async with sm() as other:  # The delete committed, so a new read finds no switch.
            assert await principals.get_disabled_projects(other, user) == set()
        return await original(*args, **kwargs)

    monkeypatch.setattr(job_send_scope, "load_inject_scopes", delete_first)
    with pytest.raises(job_send_scope.MemoryGateDiscard) as refused:
        await job_send_scope.require_owners_memory(sm, {user}, [(user, _PROJECT)])
    assert refused.value.error is None


@pytest.mark.parametrize("upgrade", [False, True], ids=["reverse", "upgrade"])
async def test_a_later_consent_lock_of_a_transaction_does_not_wait(pg_sessionmaker, upgrade: bool):
    sm = pg_sessionmaker
    first, second = _new_user(), _new_user()
    async with sm() as left, left.begin():
        await principals.lock_consent(left, first)
        async with sm() as right, right.begin():
            await principals.lock_consent(right, second)
            for session, other in ((left, second), (right, first)):
                with pytest.raises(RuntimeError, match="consent"):
                    wanted = None if upgrade else other
                    await asyncio.wait_for(principals.lock_consent(session, wanted), 10)
        # The other transaction ended, so the same lock is free now.
        await principals.lock_consent(left, None if upgrade else second)
