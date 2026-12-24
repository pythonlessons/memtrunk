"""An erase of a user clears each saved recall block that holds rows of that user.

Each test stores real rows, runs real recalls with the ledger on and then runs one erase. Recall
project sharing is on, so the block of one pool member can hold rows of another member.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin import purge as admin_purge
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import loop_reading, recall_injection
from memtrunk_memory.repositories import memory_project_share, principals
from memtrunk_memory.repositories import purge as purge_repo
from memtrunk_memory.shared.memory_service_wire import (
    HopServiceRequest,
    HopServiceResponse,
    RecallServiceResponse,
)
from memtrunk_memory.shared.platform.clock import now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, PrincipalSnapshot
from tests.service_support import AUTH, ServiceFactory
from tests.test_recall_loop_scope import (  # noqa: F401
    OTHER_PROJECT,
    PROJECT,
    QUESTION,
    _configure,
    _found,
    _recall,
    _row,
    _seed,
    providers,
)

ERASED, READER, BYSTANDER = "user-b", "user-a", "user-c"
ORG = "org-1"
FIRST = {"role": "user", "content": QUESTION}
LATER = [FIRST, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]


def _principal(user_id: str) -> PrincipalSnapshot:
    return PrincipalSnapshot(
        userId=user_id,
        enabled=True,
        approvedAt=now_iso(),
        role="user",
        orgId=ORG,
        memoryEnabled=True,
        memorySelfEnabled=True,
        memoryAdminEnabled=True,
        sessionContentOptIn=True,
        captureUnattributedEnabled=True,
        agentMemoryOptInAt=None,
        usefulnessJudgeOptInAt=None,
        usefulnessJudgeEnabledAt=None,
        usefulnessCrosscheckOptInAt=None,
        usefulnessJudgeEnabled=False,
    )


def _actor(user_id: str) -> MemoryActor:
    return MemoryActor(
        user_id=user_id,
        role="user",
        org_id=ORG,
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


async def _setup(db: Any, *, pooled: bool = True, **knobs: Any) -> None:
    """ERASED and READER share PROJECT. READER and BYSTANDER also have own rows elsewhere."""
    await _configure(memoryLedgerEnabled=True, memoryProjectSharingEnabled=True, **knobs)
    await principals.upsert_org(db, OrgSnapshot(orgId=ORG, memoryEnabled=True, active=True))
    for user in (ERASED, READER, BYSTANDER):
        await principals.upsert_principal(db, _principal(user))
        if pooled and user != BYSTANDER:
            await memory_project_share.join(db, PROJECT, user)
    await db.commit()
    await _seed(
        db,
        _row("bee", user_id=ERASED, session_id="s-b"),
        _row("aye", user_id=READER, session_id="s-a", project=OTHER_PROJECT),
        _row("cee", user_id=BYSTANDER, session_id="s-c", project=OTHER_PROJECT),
    )


def _text(reply: RecallServiceResponse) -> str:
    return (reply.block or "") + "".join(entry["text"] for entry in reply.replay)


async def _ask(
    user: str, pin: str, *, project: str | None = PROJECT, later: bool = False
) -> RecallServiceResponse:
    return await _recall(
        user_id=user,
        project=project,
        pin_key=pin,
        session_id=pin,
        attribution_session_id=pin,
        query_text="next" if later else QUESTION,
        messages=LATER if later else [FIRST],
    )


def _held() -> set[tuple[str, str]]:
    return set(ledger_module._ledgers)


def _saved_text(user: str, pin: str) -> str:
    ledger = ledger_module.peek_ledger(user_id=user, pin_key=pin)
    return "" if ledger is None else "".join(entry.text for entry in ledger.entries)


async def _hold_pooled() -> None:
    """READER saves a block that holds a row of ERASED."""
    assert _found(_text(await _ask(READER, "pooled")), {"bee"})


async def _erase_sessions() -> None:
    body = {"project": PROJECT, "sessionIds": ["s-b"]}
    await admin_sessions.erase_sessions(_actor(ERASED), AdminCall(body=body))


async def _delete_project() -> None:
    await admin_projects.delete_project(_actor(ERASED), AdminCall(body={"project": PROJECT}))


async def _admin_purge(*, dry_run: bool = False) -> Any:
    call = AdminCall(path={"user_id": ERASED}, body={"dryRun": dry_run})
    return await admin_purge.purge_user(_actor(ERASED), call)


async def _facade_purge() -> None:
    await api.purge_user(ERASED)


async def _principal_delete() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await api.delete_principal(session, ERASED)


async def _principal_prune() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await api.prune_principals(session, user_ids=[READER, BYSTANDER], org_ids=[ORG])


async def _remove_session_memory() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await api.remove_session_memory(
            session, user_id=ERASED, project=PROJECT, session_ids=["s-b"]
        )


async def _facade_delete_project() -> None:
    async with get_memory_sessionmaker()() as session:
        await api.session_memory_delete_by_project(session, user_id=ERASED, project=PROJECT)
        await session.commit()


async def _facade_delete_null_project() -> None:
    async with get_memory_sessionmaker()() as session:
        await api.session_memory_delete_null_project(session, user_id=ERASED)
        await session.commit()


async def _organization_loss() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await api.upsert_principal(session, replace(_principal(ERASED), orgId=None))


ERASES: dict[str, Callable[[], Awaitable[Any]]] = {
    "erase_sessions": _erase_sessions,
    "delete_project": _delete_project,
    "admin_purge": _admin_purge,
    "facade_purge": _facade_purge,
    "principal_delete": _principal_delete,
    "principal_prune": _principal_prune,
    "organization_loss": _organization_loss,
    "remove_session_memory": _remove_session_memory,
    "session_memory_delete_by_project": _facade_delete_project,
    "session_memory_delete_null_project": _facade_delete_null_project,
}


@pytest.mark.parametrize("form", ERASES)
async def test_an_erase_clears_each_ledger_that_holds_rows_of_the_user(db_session, form):
    await _setup(db_session)
    await _hold_pooled()
    await _ask(ERASED, "mine")
    await _ask(READER, "other", project=OTHER_PROJECT)
    await _ask(BYSTANDER, "pooled", project=OTHER_PROJECT)
    assert len(_held()) == 4

    await ERASES[form]()

    assert _held() == {(READER, "other"), (BYSTANDER, "pooled")}
    assert _found(_saved_text(READER, "other"), {"aye"})


async def test_the_next_turn_after_an_erase_replays_nothing_of_the_user(db_session):
    await _setup(db_session)
    await _hold_pooled()

    await _delete_project()

    assert not _found(_text(await _ask(READER, "pooled", later=True)), {"bee"})


@pytest.mark.parametrize("org_id, kept", [(ORG, True), ("org-2", False), (None, False)])
async def test_a_principal_push_clears_only_when_the_organization_changes(db_session, org_id, kept):
    await _setup(db_session)
    await _hold_pooled()

    async with get_memory_sessionmaker()() as session, session.begin():
        pushed = replace(_principal(READER), orgId=org_id, role="other")
        assert await api.upsert_principal(session, pushed) is True

    reply = _text(await _ask(READER, "pooled", later=True))
    assert bool(_found(reply, {"bee"})) is kept


async def test_an_equal_pin_key_under_two_users_keeps_the_other_ledger(db_session):
    await _setup(db_session, pooled=False)
    await _ask(ERASED, "pin")
    await _ask(READER, "pin", project=OTHER_PROJECT)

    await _delete_project()

    assert _held() == {(READER, "pin")}


async def test_a_delete_of_the_none_project_clears_the_ledger(db_session):
    await _setup(db_session)
    await _seed(db_session, _row("nil", user_id=ERASED, project=None))
    assert _found(_text(await _ask(ERASED, "nil", project=None)), {"nil"})

    await admin_projects.delete_project(_actor(ERASED), AdminCall(body={"project": "(none)"}))

    assert _held() == set()


async def test_a_seeded_child_is_cleared_with_its_parent(db_session):
    await _setup(db_session)
    await _hold_pooled()
    child = ledger_module.seed_from_parent(
        user_id=READER, pin_key="child", parent_pin_key="pooled", turn_index=0, messages=[FIRST]
    )
    assert child is not None

    await _delete_project()

    assert _held() == set()


async def test_a_held_ledger_reference_is_emptied(db_session):
    await _setup(db_session)
    await _hold_pooled()
    held = ledger_module.get_ledger(user_id=READER, pin_key="pooled")
    assert held is not None and held.entries and held.seen_ids

    await _delete_project()

    assert (held.entries, held.seen_ids, held.eager_recall_done) == ([], set(), False)


class _Gate:
    """Stops one call of a patched coroutine after its real body, until the test releases it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> None:
        self.reached, self.release = asyncio.Event(), asyncio.Event()
        real = getattr(module, name)

        async def gated(*args: Any, **kwargs: Any) -> Any:
            result = await real(*args, **kwargs)
            self.reached.set()
            await self.release.wait()
            return result

        monkeypatch.setattr(module, name, gated)

    async def run(self, call: Awaitable[Any], meanwhile: Callable[[], Awaitable[Any]]) -> Any:
        """Run *call*, run *meanwhile* while the call waits and return the result of the call."""
        task = asyncio.ensure_future(call)
        await asyncio.wait_for(self.reached.wait(), 30)
        await meanwhile()
        self.release.set()
        return await task


@pytest.mark.parametrize("ledger", [True, False], ids=["ledger", "no-ledger"])
@pytest.mark.parametrize("runner", [ERASED, READER], ids=["own-recall", "teammate-recall"])
async def test_a_recall_in_flight_saves_and_sends_nothing_of_the_erased_user(
    db_session, monkeypatch, runner, ledger
):
    await _setup(db_session)
    await _configure(memoryLedgerEnabled=ledger, memoryProjectSharingEnabled=True)
    gate = _Gate(monkeypatch, recall_injection, "recall")

    reply = await gate.run(_ask(runner, "p"), _delete_project)

    assert not _found(_text(reply), {"bee"})
    assert not _found(_saved_text(runner, "p"), {"bee"})
    saved = ledger_module.peek_ledger(user_id=runner, pin_key="p")
    assert saved is None or not saved.eager_recall_done


async def test_an_erase_of_another_user_keeps_a_recall_in_flight(db_session, monkeypatch):
    await _setup(db_session)
    gate = _Gate(monkeypatch, recall_injection, "recall")

    reply = await gate.run(_ask(READER, "p"), lambda: api.purge_user(BYSTANDER))

    assert _found(_text(reply), {"bee"})
    assert _found(_saved_text(READER, "p"), {"bee"})


async def _hop(*, pin: str, ledger: bool = True) -> HopServiceResponse:
    """A hop of READER over the pool, which saves its evidence in the ledger *pin*."""
    target = {
        "user_id": READER,
        "pin_key": pin,
        "turn_index": 0,
        "turn_hash": ledger_module.canonical_turn_hash(FIRST),
        "anchor_hash": ledger_module.canonical_turn_hash(FIRST),
        "messages_len": 1,
    }
    return await loop_reading.execute_service_hop(
        HopServiceRequest(
            user_id=[READER, ERASED],
            query=QUESTION,
            project=PROJECT,
            now=now_iso(),
            cross_project=False,
            share_authorized_projects={READER: [PROJECT], ERASED: [PROJECT]},
            pool_project=PROJECT,
            ledger=target if ledger else None,
        )
    )


async def test_a_saved_hop_result_is_cleared(db_session):
    await _setup(db_session)
    await _ask(READER, "p", project=OTHER_PROJECT)
    assert _found((await _hop(pin="p")).rendered or "", {"bee"})
    assert _found(_saved_text(READER, "p"), {"bee"})

    await _delete_project()

    assert _held() == set()


async def test_a_hop_in_flight_returns_and_saves_nothing(db_session, monkeypatch):
    await _setup(db_session)
    gate = _Gate(monkeypatch, loop_reading, "recall")

    hop = await gate.run(_hop(pin="p"), _delete_project)

    assert (hop.rendered, hop.new_ids) == (None, [])
    assert _held() == set()


@pytest.mark.parametrize("evicted", [False, True], ids=["stored", "evicted"])
async def test_a_request_that_holds_a_ledger_replays_nothing_after_the_erase(
    db_session, monkeypatch, evicted
):
    await _setup(db_session)
    await _hold_pooled()
    gate = _Gate(monkeypatch, recall_injection, "_recall_scope")

    async def erase() -> None:
        if evicted:
            ledger_module.reset_ledger(user_id=READER, pin_key="pooled")
        await _delete_project()

    reply = await gate.run(_ask(READER, "pooled", later=True), erase)

    assert not _found(_text(reply), {"bee"})


_BLOCKING_POINTS = {
    "erase_sessions": (admin_sessions, "other_project_sessions"),
    "delete_project": (admin_projects, "recall_query_delete_by_project"),
    "admin_purge": (purge_repo, "count_by_user"),
    "facade_purge": (purge_repo, "count_by_user"),
}


@pytest.mark.parametrize("form", _BLOCKING_POINTS)
async def test_a_cancelled_erase_still_clears_the_ledgers(db_session, monkeypatch, form):
    await _setup(db_session)
    await _hold_pooled()
    gate = _Gate(monkeypatch, *_BLOCKING_POINTS[form])
    task = asyncio.ensure_future(ERASES[form]())
    await asyncio.wait_for(gate.reached.wait(), 30)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert _held() == set()


async def test_a_partly_failed_purge_still_clears_the_ledgers(db_session, monkeypatch):
    await _setup(db_session)
    await _hold_pooled()
    drain = purge_repo._drain

    async def failing(sm: Any, model: Any, user_id: str, batch: int) -> int:
        if model.__tablename__ == "memory_relation":
            raise RuntimeError("down")
        return await drain(sm, model, user_id, batch)

    monkeypatch.setattr(purge_repo, "_drain", failing)

    result = await _admin_purge()

    assert result.body["failedTable"] == "memory_relation"
    assert _held() == set()


async def test_a_dry_run_clears_nothing(db_session):
    await _setup(db_session)
    await _hold_pooled()

    await _admin_purge(dry_run=True)
    await api.purge_user(ERASED, dry_run=True)

    assert _held() == {(READER, "pooled")}


async def test_a_rollback_clears_nothing_and_a_later_commit_clears_nothing(db_session):
    await _setup(db_session)
    await _hold_pooled()

    async with get_memory_sessionmaker()() as session:
        await api.session_memory_delete_by_project(session, user_id=ERASED, project=PROJECT)
        await session.rollback()
        await session.execute(select(1))
        await session.commit()

    assert _held() == {(READER, "pooled")}


async def test_the_clear_waits_for_the_outer_commit(db_session):
    await _setup(db_session)
    await _hold_pooled()

    async with get_memory_sessionmaker()() as session:
        async with session.begin():
            async with session.begin_nested():
                await api.session_memory_delete_by_project(session, user_id=ERASED, project=PROJECT)
            assert _held() == {(READER, "pooled")}

    assert _held() == set()


async def test_a_commit_with_an_unknown_result_clears_the_ledgers(
    db_session, db_engine, monkeypatch
):
    await _setup(db_session)
    await _hold_pooled()

    def lost(_connection: Any) -> None:
        raise ConnectionError("lost")

    with pytest.raises(Exception, match="lost"):
        async with get_memory_sessionmaker()() as session, session.begin():
            await api.session_memory_delete_by_project(session, user_id=ERASED, project=PROJECT)
            monkeypatch.setattr(db_engine.sync_engine.dialect, "do_commit", lost)

    assert _held() == set()


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("DELETE", f"/v1/principals/{ERASED}", None),
        ("POST", "/v1/principals/prune", {"user_ids": [READER, BYSTANDER], "org_ids": [ORG]}),
    ],
    ids=["delete", "prune"],
)
async def test_a_principal_route_clears_the_ledgers(
    db_session, make_service: ServiceFactory, method, path, body
):
    await _setup(db_session)
    client = await make_service()
    await _hold_pooled()

    response = await client.request(method, path, headers=AUTH, json=body)

    assert response.status_code == 200
    assert _held() == set()
