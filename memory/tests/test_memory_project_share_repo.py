"""Tests for the memory_project_share repository (memory project sharing).

Covers join/leave/is_member/list_members/list_shared_projects_for_user against a
real (in-memory SQLite) session. They cover the schema and repository only, not
routes or recall-side scope widening.
"""

from __future__ import annotations

import asyncio

from memtrunk_memory import api
from memtrunk_memory.admin import projects
from memtrunk_memory.repositories import memory_project_share
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker


async def test_an_automatic_join_waits_for_an_open_leave_in_a_sqlite_file(db_file, monkeypatch):
    monkeypatch.setattr(projects, "bool_setting", lambda _key: True)
    actor = api.MemoryActor(
        user_id="u1",
        role="member",
        org_id="org-1",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )
    async with get_memory_sessionmaker()() as session, session.begin():
        await memory_project_share.join(session, "old", "u1")

    async with get_memory_sessionmaker()() as holder:
        await memory_project_share.leave(holder, "new", "u1")
        joining = asyncio.create_task(
            api.memory_admin_call(
                "projects.share_fan_out", actor, body={"oldProject": "old", "newProject": "new"}
            )
        )
        await asyncio.sleep(0.3)
        await holder.commit()

    assert (await asyncio.wait_for(joining, 30)).body == {"joined": False}


class TestMemoryProjectShareRepository:
    async def test_list_members_empty_when_no_rows(self, db_session):
        assert await memory_project_share.list_members(db_session, "proj-a") == []

    async def test_is_member_false_when_no_rows(self, db_session):
        assert await memory_project_share.is_member(db_session, "proj-a", "u1") is False

    async def test_list_shared_projects_for_user_empty_when_no_rows(self, db_session):
        assert await memory_project_share.list_shared_projects_for_user(db_session, "u1") == []

    async def test_join_adds_member(self, db_session):
        await memory_project_share.join(db_session, "proj-a", "u1")
        await db_session.commit()
        assert await memory_project_share.is_member(db_session, "proj-a", "u1") is True
        assert await memory_project_share.list_members(db_session, "proj-a") == ["u1"]

    async def test_double_join_is_noop_not_error(self, db_session):
        await memory_project_share.join(db_session, "proj-a", "u1")
        await db_session.commit()
        await memory_project_share.join(db_session, "proj-a", "u1")  # must not raise
        await db_session.commit()
        assert await memory_project_share.list_members(db_session, "proj-a") == ["u1"]

    async def test_two_users_joined_to_same_project_both_appear_in_list_members(self, db_session):
        await memory_project_share.join(db_session, "proj-a", "u1")
        await memory_project_share.join(db_session, "proj-a", "u2")
        await db_session.commit()
        members = await memory_project_share.list_members(db_session, "proj-a")
        assert set(members) == {"u1", "u2"}

    async def test_user_joined_to_two_projects_both_appear_in_list_shared_projects(
        self, db_session
    ):
        await memory_project_share.join(db_session, "proj-a", "u1")
        await memory_project_share.join(db_session, "proj-b", "u1")
        await db_session.commit()
        projects = await memory_project_share.list_shared_projects_for_user(db_session, "u1")
        assert set(projects) == {"proj-a", "proj-b"}

    async def test_leave_removes_member(self, db_session):
        await memory_project_share.join(db_session, "proj-a", "u1")
        await db_session.commit()
        await memory_project_share.leave(db_session, "proj-a", "u1")
        await db_session.commit()
        assert await memory_project_share.is_member(db_session, "proj-a", "u1") is False
        assert await memory_project_share.list_members(db_session, "proj-a") == []

    async def test_double_leave_is_noop_not_error(self, db_session):
        await memory_project_share.leave(db_session, "proj-a", "u1")  # never joined
        await db_session.commit()
        await memory_project_share.leave(db_session, "proj-a", "u1")  # must not raise
        await db_session.commit()
        assert await memory_project_share.is_member(db_session, "proj-a", "u1") is False

    async def test_leaving_one_project_does_not_affect_membership_in_another(self, db_session):
        await memory_project_share.join(db_session, "proj-a", "u1")
        await memory_project_share.join(db_session, "proj-b", "u1")
        await db_session.commit()
        await memory_project_share.leave(db_session, "proj-a", "u1")
        await db_session.commit()
        assert await memory_project_share.is_member(db_session, "proj-a", "u1") is False
        assert await memory_project_share.is_member(db_session, "proj-b", "u1") is True
        projects = await memory_project_share.list_shared_projects_for_user(db_session, "u1")
        assert projects == ["proj-b"]

    async def test_membership_is_per_project_not_global(self, db_session):
        """A user in proj-a's pool is not automatically a member of proj-b's pool."""
        await memory_project_share.join(db_session, "proj-a", "u1")
        await db_session.commit()
        assert await memory_project_share.is_member(db_session, "proj-b", "u1") is False
        assert await memory_project_share.list_members(db_session, "proj-b") == []
