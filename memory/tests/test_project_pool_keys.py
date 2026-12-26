"""The pool that a request asks, the linked keys of a project and a pool with a third member.

Two keys name one project here: a path and a git identity. Members, principals and memory rows are
real database rows.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory import api
from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import loop_reading, recall_injection
from memtrunk_memory.injection.ledger_erase import RowSources, erase_number
from memtrunk_memory.repositories import memory_project_share, principals
from memtrunk_memory.shared import knob_store, settings_store
from memtrunk_memory.shared.memory_service_wire import HopServiceRequest, WireFormatError
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.project_pool_support import (
    ANN,
    BOB,
    FIRST,
    GIT,
    ask,
    hop,
    leave,
    link_keys,
    mine,
    remove,
    saved,
    sent,
    setup,
    theirs,
    tool_recall,
    tool_text,
    write_principal,
)
from tests.settings_support import enable_auth
from tests.test_ledger_erase_forms import _Gate, _principal
from tests.test_recall_loop_scope import (  # noqa: F401
    PROJECT,
    QUESTION,
    _configure,
    _row,
    _seed,
    providers,
)

CAT = "cat"
CLONE = "/work/alpha-clone"
BOTH_PATHS = {PROJECT: GIT, CLONE: GIT}
KEYS = (PROJECT, GIT, CLONE)
LATE = "zq-theirs late"


async def _linked(db: Any, **knobs: Any) -> None:
    await setup(db, **knobs)
    await link_keys(db)


async def _hold_a_hop_block() -> Any:
    """A ledger of BOB whose only shared text is from a hop of a request for the git key."""
    first = await ask(query_text="", project=GIT)
    assert theirs((await hop(first)).rendered or "")
    assert theirs(saved())
    return first


def _child(**request: Any) -> Any:
    return ask(pin="child", parent_pin_key="pin", agent_id="agent-x", **request)


# The pool of the request decides. A row in the pool of the other key changes nothing.
@pytest.mark.parametrize(
    "removed, held", [(GIT, False), (PROJECT, True)], ids=["asked-pool", "other-pool"]
)
async def test_a_hop_block_follows_the_pool_that_its_request_asked(db_session, removed, held):
    await _linked(db_session, memorySubagentRecallMode="seed")
    first = await _hold_a_hop_block()

    await remove(ANN, removed)

    again = {"query_text": "", "project": GIT}
    assert theirs(sent(await ask(later=True, is_side_request=True, **again))) is held
    assert theirs(sent(await _child(**again))) is held
    assert theirs(sent(await ask(later=True, **again))) is held
    assert theirs((await hop(first, pin=None)).rendered or "") is held


async def test_the_loop_context_names_the_pool_only_while_it_holds_members(db_session):
    await _linked(db_session)

    assert (await ask(project=GIT)).loop["pool_project"] == GIT
    await leave(BOB, GIT)
    await leave(BOB, PROJECT)
    assert "pool_project" not in (await ask(pin="alone", project=GIT)).loop


async def test_a_hop_without_the_pool_of_its_request_shows_the_own_rows(db_session, monkeypatch):
    await _linked(db_session)
    first = await ask(pin="loop", project=GIT)
    searched: list[Any] = []
    real = loop_reading.recall

    async def spy(*args: Any, **kwargs: Any) -> Any:
        searched.append(kwargs["user_id"])
        return await real(*args, **kwargs)

    monkeypatch.setattr(loop_reading, "recall", spy)

    result = await hop(first, pool_project=None)

    assert searched == [[BOB]]
    assert mine(result.rendered or "") and not theirs(result.rendered or "")
    assert not theirs(saved().replace(sent(first), ""))


@pytest.mark.parametrize("pool_project", [PROJECT, None])
async def test_a_host_that_runs_a_hop_names_the_pool(db_session, pool_project):
    await setup(db_session)

    rendered = await loop_reading.run_hop(
        get_memory_sessionmaker(),
        user_id=[BOB, ANN],
        query=QUESTION,
        project=PROJECT,
        now=None,
        seen_ids=set(),
        share_authorized_projects={BOB: [PROJECT], ANN: [PROJECT]},
        cross_project=False,
        **({"pool_project": pool_project} if pool_project else {}),
    )

    assert mine(rendered or "")
    assert theirs(rendered or "") is (pool_project is not None)


def test_the_pool_of_a_hop_travels_only_with_more_than_one_user():
    alone = HopServiceRequest(user_id=BOB, query="q", pool_project=GIT)
    one = HopServiceRequest(user_id=[BOB], query="q", pool_project=GIT)
    pooled = HopServiceRequest(user_id=[BOB, ANN], query="q", pool_project=GIT)

    assert "pool_project" not in alone.to_wire_dict() | one.to_wire_dict()
    assert HopServiceRequest.from_wire_dict(pooled.to_wire_dict()).pool_project == GIT
    with pytest.raises(WireFormatError, match="pool_project"):
        HopServiceRequest.from_wire_dict({"user_id": BOB, "query": "q", "pool_project": 7})


def _actor(user_id: str) -> api.MemoryActor:
    return api.MemoryActor(
        user_id=user_id,
        role="member",
        org_id="org-1",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


async def _switch(user_id: str, state: str, project: str) -> dict[str, Any]:
    body = {"project": project, "state": state}
    return (await api.memory_admin_call("projects.share", _actor(user_id), body=body)).body


async def _fan_out(user_id: str, old: str, new: str) -> bool:
    body = {"oldProject": old, "newProject": new}
    actor = _actor(user_id)
    return (await api.memory_admin_call("projects.share_fan_out", actor, body=body)).body["joined"]


async def _pools_of(user_id: str) -> set[str]:
    async with get_memory_sessionmaker()() as session:
        return set(await memory_project_share.list_shared_projects_for_user(session, user_id))


async def _left(user_id: str) -> set[str]:
    async with get_memory_sessionmaker()() as session:
        return {k for k in KEYS if await memory_project_share.has_left(session, k, user_id)}


@pytest.mark.parametrize("named", KEYS)
async def test_a_leave_covers_each_linked_key_of_the_project(db_session, named):
    await setup(db_session)
    await link_keys(db_session, BOTH_PATHS)

    assert await _switch(ANN, "off", named) == {"project": named, "shared": False}

    assert await _pools_of(ANN) == set()
    assert await _left(ANN) == set(KEYS)
    assert await _pools_of(BOB) == {PROJECT, GIT}
    assert not any([await _fan_out(ANN, old, new) for old in KEYS for new in KEYS])
    assert await _pools_of(ANN) == set()


async def test_the_audit_event_of_a_leave_names_each_key(db_session):
    await _linked(db_session)
    call = AdminCall(body={"project": PROJECT, "state": "off"})

    result = await admin_projects.share(_actor(ANN), call)

    assert result.body == {"project": PROJECT, "shared": False}
    assert result.audit[0].after == {
        "project": PROJECT,
        "shared": False,
        "leftProjects": sorted([PROJECT, GIT]),
    }


async def test_a_hop_of_a_disabled_reader_shows_no_shared_row(db_session):
    await _linked(db_session)
    first = await ask(query_text="", project=GIT)
    await write_principal(BOB, enabled=False, links={PROJECT: GIT})

    rendered = (await hop(first)).rendered or ""

    assert not theirs(rendered)
    assert mine(rendered)


async def test_a_join_after_a_leave_adds_the_named_key_only(db_session):
    await setup(db_session)
    await link_keys(db_session, BOTH_PATHS)
    await _switch(ANN, "off", PROJECT)

    await _switch(ANN, "on", GIT)

    assert await _pools_of(ANN) == {GIT}
    assert await _left(ANN) == {PROJECT, CLONE}


async def test_a_leave_without_a_mirrored_principal_covers_the_named_key(db_session):
    for key in (PROJECT, GIT):
        await memory_project_share.join(db_session, key, "ghost")
    await db_session.commit()

    await _switch("ghost", "off", GIT)

    assert await _pools_of("ghost") == {PROJECT}


@pytest.mark.parametrize("auth", [True, False], ids=["auth", "local"])
async def test_an_older_record_does_not_cover_a_later_save_without_one(
    db_session, monkeypatch, auth
):
    await setup(db_session)
    enable_auth(monkeypatch, auth)
    await ask(proxy_memory_enabled=True)
    assert ledger_module.append_hop_entry(
        user_id=BOB,
        pin_key="pin",
        turn_index=0,
        messages=[FIRST],
        text=LATE,
        sources=RowSources({ANN}, erase_number()),
    )

    side = sent(await ask(later=True, is_side_request=True, proxy_memory_enabled=True))
    reply = sent(await ask(later=True, proxy_memory_enabled=True))

    # Without auth there is one user, so an unknown owner is that user.
    assert (LATE in side, LATE in reply) == (not auth, not auth)


@pytest.mark.parametrize("stored_only", [False, True], ids=["cache", "stored"])
async def test_cross_project_recall_sends_no_shared_block(db_session, stored_only):
    await setup(db_session)
    await ask()
    loop_reply = await ask(pin="loop")
    if stored_only:
        async with get_memory_sessionmaker()() as session, session.begin():
            await settings_store.upsert_key(session, "memoryCrossProject", True)
    else:
        await knob_store.set_knobs({"memoryCrossProject": True})

    assert not theirs(sent(await ask(later=True, is_side_request=True)))
    assert not theirs((await hop(loop_reply, pin=None)).rendered or "")
    reply = sent(await ask(later=True))
    assert not theirs(reply + saved().replace(sent(loop_reply), "")) and mine(reply)
    assert not theirs(tool_text(await tool_recall()))


async def _add_cat(db: Any) -> None:
    await principals.upsert_principal(db, _principal(CAT))
    await memory_project_share.join(db, PROJECT, CAT)
    await db.commit()
    await _seed(db, _row("cats", user_id=CAT, session_id="s-cat"))


def _cats(text: str) -> bool:
    return "zq-cats" in text


@pytest.mark.parametrize("use", ["replay", "side", "child", "hop"])
async def test_one_of_two_members_who_leaves_takes_the_rows_along(db_session, use):
    await setup(db_session, memorySubagentRecallMode="seed")
    await _add_cat(db_session)
    first = await ask()
    assert theirs(sent(first)) and _cats(sent(first))

    await leave(ANN)
    if use == "replay":
        text = sent(await ask(later=True))
    elif use == "side":
        text = sent(await ask(later=True, is_side_request=True))
    elif use == "child":
        text = sent(await _child())
    else:
        text = (await hop(first, pin=None)).rendered or ""

    assert not theirs(text)
    # A side request runs no recall, so it sends nothing after a failed check.
    assert _cats(text) is (use != "side")


@pytest.mark.parametrize("use", ["recall", "hop", "tool"])
async def test_one_of_two_members_leaves_during_a_search(install_session, monkeypatch, use):
    await setup(install_session)
    await _add_cat(install_session)
    first = await ask(pin="loop")
    module = loop_reading if use == "hop" else recall_injection
    gate = _Gate(monkeypatch, module, "recall")

    if use == "recall":
        text = sent(await gate.run(ask(), lambda: leave(ANN)))
    elif use == "hop":
        text = (await gate.run(hop(first, pin=None), lambda: leave(ANN))).rendered or ""
    else:
        text = tool_text(await gate.run(tool_recall(), lambda: leave(ANN)))

    assert not theirs(text)
    # A hop shows the own rows after a failed check. A new block is dropped as a whole.
    assert mine(text) is (use == "hop")


@pytest.mark.parametrize("removed", [None, GIT, PROJECT], ids=["none", "git", "path"])
async def test_a_block_with_rows_of_two_pools_needs_both(db_session, removed):
    await _linked(db_session)
    await _hold_a_hop_block()
    other = await ask(pin="other", query_text="", project=PROJECT)
    assert theirs((await hop(other)).rendered or "")
    if removed:
        await remove(ANN, removed)

    side = sent(await ask(later=True, is_side_request=True, project=GIT))

    assert theirs(side) is (removed is None)


async def test_a_member_is_read_within_the_organization_of_the_caller(db_session):
    await setup(db_session)
    await write_principal(ANN, orgId="org-2")
    await memory_project_share.join(db_session, PROJECT, "ghost")
    await db_session.commit()

    async with get_memory_sessionmaker()() as session:
        members = await memory_project_share.org_members(session, PROJECT, BOB)

    assert [member.userId for member in members] == [BOB]


async def test_two_members_with_an_empty_organization_id_do_not_share(db_session):
    await setup(db_session)
    for user_id in (ANN, BOB):
        await write_principal(user_id, orgId="")

    reply = sent(await ask())

    assert mine(reply) and not theirs(reply)
