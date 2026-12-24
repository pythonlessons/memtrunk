"""Project sharing works only inside one organization, and a manual leave lasts.

Members, principals and memory rows are real database rows. The joins and leaves run through the
admin operations that a console calls.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import delete, select

from memtrunk_memory import api
from memtrunk_memory.admin.projects import SHARE_NEEDS_ORGANIZATION
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.injection.loop_reading import execute_service_hop
from memtrunk_memory.repositories import memory_project_share, principals
from memtrunk_memory.repositories import purge as purge_repo
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.memory_service_wire import HopServiceRequest
from memtrunk_memory.shared.models import MemoryProjectShare, MemorySetting
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, PrincipalSnapshot, same_organization
from memtrunk_memory.shared.runtime_config import bool_setting
from memtrunk_memory.shared.settings import get_memory_settings
from tests.service_support import AUTH, ServiceFactory
from tests.test_ledger_erase_forms import _principal
from tests.test_recall_loop_scope import (  # noqa: F401
    PROJECT,
    QUESTION,
    _configure,
    _found,
    _recall,
    _row,
    _seed,
    providers,
)

ANN, BOB = "ann", "bob"
ALIAS = "/work/alias"
OVERVIEW = {"deepEnabledProjects": [], "deepDisabledProjects": []}


@pytest.fixture(autouse=True)
async def _sharing_on(db_session) -> None:
    await _configure(memoryProjectSharingEnabled=True)
    async with get_memory_sessionmaker()() as session, session.begin():
        for org_id in ("org-1", "org-2"):
            await principals.upsert_org(session, OrgSnapshot(org_id, True, True))


def _actor(user_id: str, org_id: str | None, **over: Any) -> api.MemoryActor:
    fields: dict[str, Any] = {
        "user_id": user_id,
        "role": "member",
        "org_id": org_id,
        "auth_enabled": True,
        "can_read_all": False,
        "is_master_admin": False,
        "read_only": False,
        "impersonating": False,
    }
    return api.MemoryActor(**(fields | over))


def _person(user_id: str, org_id: str | None) -> PrincipalSnapshot:
    return replace(_principal(user_id), orgId=org_id)


async def _people(**orgs: str | None) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        for user_id, org_id in orgs.items():
            await api.upsert_principal(session, _person(user_id, org_id))


async def _stored_rows(*user_ids: str, project: str = PROJECT) -> None:
    """Pool rows that exist whatever the join rule says now."""
    async with get_memory_sessionmaker()() as session, session.begin():
        for user_id in user_ids:
            await memory_project_share.join(session, project, user_id)


async def _members(project: str = PROJECT) -> set[str]:
    async with get_memory_sessionmaker()() as session:
        return set(await memory_project_share.list_members(session, project))


async def _switch(actor: api.MemoryActor, state: str, project: str = PROJECT) -> dict[str, Any]:
    body = {"project": project, "state": state}
    return (await api.memory_admin_call("projects.share", actor, body=body)).body


async def _fan_out(actor: api.MemoryActor, old: str = ALIAS, new: str = PROJECT) -> bool:
    body = {"oldProject": old, "newProject": new}
    result = await api.memory_admin_call("projects.share_fan_out", actor, body=body)
    return result.body["joined"]


async def _seed_one_row_each(db_session) -> None:
    await _seed(
        db_session,
        _row("aye", user_id=ANN, session_id="s-a"),
        _row("bee", user_id=BOB, session_id="s-b"),
    )


async def _recalled(user_id: str) -> tuple[str, str]:
    """What the recall route and the MCP tool give *user_id*."""
    route = await _recall(user_id=user_id, query_text=QUESTION)
    tool = await recall_injection.execute_mcp_recall(
        user_id=user_id, query=QUESTION, project=PROJECT
    )
    await recall_injection.drain_pending_writes()
    return route.block or "", tool["formatted"]


@pytest.mark.parametrize(
    "left, right, same",
    [
        ("org-1", "org-1", True),
        ("org-1", "org-2", False),
        ("org-1", None, False),
        (None, None, False),
        ("", "", False),
    ],
)
def test_only_two_equal_organizations_match(left, right, same):
    assert same_organization(left, right) is same


@pytest.mark.parametrize(
    "ann_org, bob_org, pooled",
    [
        (None, None, False),
        ("org-1", None, False),
        (None, "org-1", False),
        ("org-1", "org-2", False),
        ("org-1", "org-1", True),
    ],
)
@pytest.mark.parametrize("max_ms", ["0", "60000"], ids=["no limit", "limit"])
async def test_recall_pools_only_members_of_one_organization(
    db_session, monkeypatch, ann_org, bob_org, pooled, max_ms
):
    monkeypatch.setenv("MEMORY_RECALL_MAX_MS", max_ms)
    get_memory_settings.cache_clear()
    await _people(ann=ann_org, bob=bob_org)
    await _stored_rows(ANN, BOB)
    await _seed_one_row_each(db_session)

    for user_id, own, other in ((ANN, "aye", "bee"), (BOB, "bee", "aye")):
        for text in await _recalled(user_id):
            assert _found(text, {own})
            assert bool(_found(text, {other})) is pooled
    assert await _members() == {ANN, BOB}


async def test_a_person_who_loses_the_organization_leaves_every_pooled_recall(db_session):
    await _people(ann="org-1", bob="org-1")
    await _stored_rows(ANN, BOB)
    await _seed_one_row_each(db_session)
    assert all(_found(text, {"bee"}) for text in await _recalled(ANN))

    await _people(bob=None)

    assert not any(_found(text, {"bee"}) for text in await _recalled(ANN))
    assert not any(_found(text, {"aye"}) for text in await _recalled(BOB))


@pytest.mark.parametrize("already_stored", [True, False])
async def test_a_person_without_an_organization_cannot_join_and_can_leave(already_stored):
    await _people(ann=None)
    if already_stored:
        await _stored_rows(ANN)

    with pytest.raises(api.MemoryAdminError) as raised:
        await _switch(_actor(ANN, None), "on")

    assert (raised.value.status_code, raised.value.detail) == (400, SHARE_NEEDS_ORGANIZATION)
    assert await _members() == ({ANN} if already_stored else set())
    assert await _switch(_actor(ANN, None), "off") == {"project": PROJECT, "shared": False}
    assert await _members() == set()


async def test_a_person_without_an_organization_is_never_joined_automatically():
    await _people(ann=None)
    await _stored_rows(ANN, project=ALIAS)

    assert await _fan_out(_actor(ANN, None)) is False
    assert await _members() == set()


async def test_the_stored_row_of_a_person_without_an_organization_blocks_nobody():
    await _people(ann=None, bob="org-1")
    await _stored_rows(ANN)

    assert (await _switch(_actor(BOB, "org-1"), "on"))["shared"] is True
    assert await _members() == {ANN, BOB}


async def _join_answer(how: str) -> str:
    """Everything that one join of BOB to PROJECT returns, as bytes would show it."""
    actor = _actor(BOB, "org-1")
    if how == "manual":
        body = {"project": PROJECT, "state": "on"}
        result = await api.memory_admin_call("projects.share", actor, body=body)
    else:
        body = {"oldProject": ALIAS, "newProject": PROJECT}
        result = await api.memory_admin_call("projects.share_fan_out", actor, body=body)
    events = [(e.action, e.before, e.after) for e in result.audit]
    return json.dumps([result.body, events], sort_keys=True)


@pytest.mark.parametrize("other_org", ["org-2", None, "no-principal"])
@pytest.mark.parametrize("how", ["manual", "automatic"])
async def test_the_answer_to_a_join_depends_on_the_caller_alone(how, other_org):
    await _people(bob="org-1")
    await _stored_rows(BOB, project=ALIAS)
    alone = await _join_answer(how)
    async with get_memory_sessionmaker()() as session, session.begin():
        await memory_project_share.remove(session, PROJECT, BOB)
    if other_org != "no-principal":
        await _people(ann=other_org)
    await _stored_rows(ANN)

    assert await _join_answer(how) == alone
    assert await _members() == {ANN, BOB}


async def test_the_automatic_join_carries_a_membership_to_the_other_project_key():
    await _people(ann="org-1")
    await _switch(_actor(ANN, "org-1"), "on", ALIAS)

    assert await _fan_out(_actor(ANN, "org-1")) is True
    assert await _members() == {ANN}


async def test_a_manual_leave_lasts_until_the_next_manual_join():
    ann = _actor(ANN, "org-1")
    await _people(ann="org-1")
    await _switch(ann, "on", ALIAS)
    assert await _fan_out(ann) is True

    for _ in range(2):  # a repeated leave changes nothing
        await _switch(ann, "off")
    assert [await _fan_out(ann), await _fan_out(ann)] == [False, False]
    assert await _members() == set()
    assert await _members(ALIAS) == {ANN}

    await _switch(ann, "on")
    assert await _members() == {ANN}
    async with get_memory_sessionmaker()() as session, session.begin():
        await memory_project_share.remove(session, PROJECT, ANN)
    assert await _fan_out(ann) is True


async def test_a_project_delete_keeps_a_manual_leave():
    ann = _actor(ANN, "org-1")
    await _people(ann="org-1")
    await _switch(ann, "on", ALIAS)
    await _switch(ann, "off")

    await api.memory_admin_call("projects.delete", ann, body={"project": PROJECT})

    assert await _fan_out(ann) is False


async def test_a_project_delete_is_no_manual_leave():
    ann = _actor(ANN, "org-1")
    await _people(ann="org-1")
    for project in (ALIAS, PROJECT):
        await _switch(ann, "on", project)

    await api.memory_admin_call("projects.delete", ann, body={"project": PROJECT})

    assert await _members() == set()
    assert await _fan_out(ann) is True


async def test_each_leave_mark_has_a_key_of_its_own():
    for user_id in (ANN, BOB):
        await _switch(_actor(user_id, None), "off")
    async with get_memory_sessionmaker()() as session:
        rows = (await session.scalars(select(MemoryProjectShare))).all()
    assert {row.userId for row in rows} == {ANN, BOB}
    assert len({row.project for row in rows}) == 2


async def test_a_leave_shows_up_nowhere_as_a_membership():
    ann = _actor(ANN, "org-1")
    await _people(ann="org-1")
    await _switch(ann, "off")
    async with get_memory_sessionmaker()() as session:
        mark = memory_project_share._left_key(PROJECT, ANN)
        assert await memory_project_share.has_left(session, PROJECT, ANN) is True
        assert await memory_project_share.list_shared_projects_for_user(session, ANN) == []
        assert await memory_project_share.list_members(session, mark) == []
        assert await memory_project_share.is_member(session, mark, ANN) is False


async def test_a_purge_of_the_user_erases_the_leave():
    await _people(ann="org-1")
    await _switch(_actor(ANN, "org-1"), "off")

    await purge_repo.purge_user(get_memory_sessionmaker(), ANN)

    async with get_memory_sessionmaker()() as session:
        assert await memory_project_share.has_left(session, PROJECT, ANN) is False


@pytest.mark.parametrize(
    "ann_org, actor, listed",
    [
        ("org-1", {}, {"same"}),
        (None, {}, set()),
        ("org-1", {"can_read_all": True}, {"same", "moved", "none", "unknown"}),
    ],
)
async def test_the_member_list_follows_the_sharing_rule(ann_org, actor, listed):
    await _people(ann=ann_org, same="org-1", moved="org-2", none=None)
    await _stored_rows(ANN, "same", "moved", "none", "unknown")

    reader = _actor(ANN, ann_org, **actor)
    body = (await api.memory_admin_call("reads.overview", reader, body=OVERVIEW)).body

    assert body["sharedProjects"] == [PROJECT]
    assert {key: set(ids) for key, ids in body["projectShareMemberIds"].items()} == {
        PROJECT: listed
    }


@pytest.mark.parametrize("mirrored", [True, False])
async def test_local_mode_recalls_its_own_memory(db_session, monkeypatch, mirrored):
    assert get_memory_settings().auth_enabled is False
    if mirrored:
        await _people(ann=None)
    await _stored_rows(ANN)
    await _seed(db_session, _row("aye", user_id=ANN, session_id="s-a"))

    assert all(_found(text, {"aye"}) for text in await _recalled(ANN))


async def test_the_admin_switch_still_answers_first():
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})

    with pytest.raises(api.MemoryAdminError) as raised:
        await _switch(_actor(ANN, None), "on")

    assert "disabled by your administrator" in str(raised.value.detail)


async def test_stored_pool_rows_wait_for_the_switch_and_a_leave_works_without_it(db_session):
    await _people(ann="org-1", bob="org-1")
    await _stored_rows(ANN, BOB)
    await _seed_one_row_each(db_session)
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})

    assert not any(_found(text, {"bee"}) for text in await _recalled(ANN))
    assert await _members() == {ANN, BOB}

    await knob_store.set_knobs({"memoryProjectSharingEnabled": True})
    assert all(_found(text, {"bee"}) for text in await _recalled(ANN))

    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    assert (await _switch(_actor(ANN, "org-1"), "off"))["shared"] is False
    assert await _members() == {BOB}


async def test_an_install_without_a_stored_switch_shares_nothing(db_session):
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(
            delete(MemorySetting).where(MemorySetting.key == "memoryProjectSharingEnabled")
        )
    await knob_store.reload()
    await _people(ann="org-1", bob="org-1")
    await _stored_rows(ANN, BOB)
    await _seed_one_row_each(db_session)

    assert not any(_found(text, {"bee"}) for text in await _recalled(ANN))
    with pytest.raises(api.MemoryAdminError):
        await _switch(_actor(ANN, "org-1"), "on", ALIAS)


async def test_the_call_of_the_upgrade_notes_keeps_sharing_on(
    db_session, make_service: ServiceFactory
):
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    client = await make_service()
    operator = {
        "user_id": "op",
        "role": "master_admin",
        "auth_enabled": False,
        "can_read_all": True,
        "is_master_admin": True,
        "read_only": False,
        "impersonating": False,
    }

    response = await client.put(
        "/v1/admin/settings",
        headers=AUTH | {"X-Memory-Actor": json.dumps(operator)},
        json={"updates": {"memoryProjectSharingEnabled": True}},
    )

    assert response.status_code == 200
    assert bool_setting("memoryProjectSharingEnabled") is True


CAM, DEE = "cam", "dee"
GROUPS = {ANN: "org-1", BOB: "org-1", CAM: "org-2", DEE: "org-2"}


async def _everything_of(user_id: str) -> str:
    """Each use of the shared memory for *user_id*: recall, replay, side request and hop."""
    pin = f"pin-{user_id}"
    first = await _recall(user_id=user_id, query_text=QUESTION, pin_key=pin)
    replay = await _recall(user_id=user_id, query_text=QUESTION, pin_key=pin)
    side = await _recall(user_id=user_id, query_text=QUESTION, pin_key=pin, is_side_request=True)
    values = first.loop | {"query": QUESTION, "seen_ids": [], "ledger": None}
    hop = await execute_service_hop(HopServiceRequest.from_wire_dict(values))
    tool = await recall_injection.execute_mcp_recall(
        user_id=user_id, query=QUESTION, project=PROJECT
    )
    await recall_injection.drain_pending_writes()
    replies = (first, replay, side)
    texts = [reply.block or "" for reply in replies]
    texts += [entry["text"] for reply in replies for entry in reply.replay]
    return "".join([*texts, hop.rendered or "", tool["formatted"]])


async def _assert_groups(groups: dict[str, str]) -> None:
    for user_id, org_id in groups.items():
        group = {other for other, org in groups.items() if org == org_id}
        text = await _everything_of(user_id)
        assert _found(text, {f"of-{other}" for other in groups}) == {f"of-{m}" for m in group}
        reader = _actor(user_id, org_id)
        body = (await api.memory_admin_call("reads.overview", reader, body=OVERVIEW)).body
        assert set(body["projectShareMemberIds"][PROJECT]) == group - {user_id}


async def test_two_organizations_on_one_project_key_each_share_in_their_own_group(db_session):
    await _configure(memoryProjectSharingEnabled=True, memoryLedgerEnabled=True)
    await _people(**GROUPS)
    for user_id, org_id in GROUPS.items():
        assert await _switch(_actor(user_id, org_id), "on", ALIAS) is not None
        assert await _fan_out(_actor(user_id, org_id)) is True
    await _seed(
        db_session,
        *(_row(f"of-{user_id}", user_id=user_id, session_id=f"s-{user_id}") for user_id in GROUPS),
    )
    await _assert_groups(GROUPS)

    for moved in ({BOB: "org-2"}, {BOB: "org-1", CAM: "org-1"}):
        groups = GROUPS | moved
        await _people(**groups)
        await _assert_groups(groups)
