"""A principal delete or prune does not release the held text of a user with memory off.

The rows come from the mirror writers of the gateway (``upsert_principal``, ``upsert_org``). The
embeddings go through the real router over ``httpx.MockTransport``.
"""

from __future__ import annotations

from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import func, select

from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import principals, session_memory, session_memory_archive
from memtrunk_memory.repositories.enrichment_backlog import off_user_ids
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    MemoryPrincipal,
    MemoryPrincipalProject,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, PrincipalSnapshot, ProjectStateSnapshot
from tests.capture_support import insert_capture_turns
from tests.send_gate_support import Embedders
from tests.settings_support import reset_settings_caches

_TS = "2026-08-18T00:00:00.000Z"
_PROJECT = "/p"
# The stored mark of a kept row. A change of the value needs a data migration.
_MARK = "memtrunk:deleted"
_ON: dict[str, Any] = {
    "enabled": True,
    "approvedAt": None,
    "role": "member",
    "orgId": None,
    "memoryEnabled": True,
    "memorySelfEnabled": True,
    "memoryAdminEnabled": True,
    "sessionContentOptIn": False,
    "captureUnattributedEnabled": False,
    "agentMemoryOptInAt": None,
    "usefulnessJudgeOptInAt": None,
    "usefulnessJudgeEnabledAt": None,
    "usefulnessCrosscheckOptInAt": None,
    "usefulnessJudgeEnabled": False,
}


@pytest.fixture(autouse=True)
def _signed_in(db_engine: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", "0")
    reset_settings_caches()


@pytest_asyncio.fixture
async def embedders(monkeypatch: pytest.MonkeyPatch) -> Embedders:
    found = Embedders(monkeypatch)
    monkeypatch.setattr(enrichment, "get_embedder", lambda: found.router)
    return found


def _sign_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "false")
    reset_settings_caches()


async def _push(user_id: str, **changes: Any) -> bool:
    snapshot = PrincipalSnapshot(userId=user_id, **_ON | changes)
    async with get_memory_sessionmaker()() as session, session.begin():
        return await principals.upsert_principal(session, snapshot)


async def _org(org_id: str, *, memory: bool) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.upsert_org(session, OrgSnapshot(org_id, memoryEnabled=memory, active=True))


def _texts(*users: str) -> list[str]:
    return sorted(f"{kind} of {user}" for user in users for kind in ("memory", "turn"))


async def _hold(*users: str) -> None:
    """One captured turn and one memory row that waits for a vector, for each user."""
    rows = {"ts": _TS, "sessionId": "s1", "project": _PROJECT, "role": "user"}
    async with get_memory_sessionmaker()() as session, session.begin():
        await insert_capture_turns(
            session, [{**rows, "userId": u, "content": f"turn of {u}"} for u in users]
        )
        await session_memory.insert_memories(
            session,
            [{**rows, "userId": u, "content": f"memory of {u}", "enrichedAt": _TS} for u in users],
        )


async def _send_held(embedders: Embedders) -> list[str]:
    """Run the enrichment and the re-embed, and return each text that reached the embedder."""
    sm = get_memory_sessionmaker()
    await enrichment.enrich_batch(sm)
    await enrichment.reembed_batch(sm, chunk_backfill=False)
    return sorted(text for _url, texts in embedders.requests for text in texts)


async def _delete(user_id: str) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.delete_principal(session, user_id)


async def _prune(*live_users: str, live_orgs: tuple[str, ...] = ()) -> tuple[int, set[str]]:
    removed: set[str] = set()
    async with get_memory_sessionmaker()() as session, session.begin():
        count = await principals.prune_orphans(
            session, user_ids=live_users, org_ids=live_orgs, removed_users=removed
        )
    return count, removed


async def _rows() -> dict[str, dict[str, Any]]:
    """Each stored principal row by user id, as its columns."""
    async with get_memory_sessionmaker()() as session:
        rows = await session.execute(select(MemoryPrincipal.__table__))
        return {row.userId: dict(row._mapping) for row in rows}


async def _stored(model: type) -> int:
    async with get_memory_sessionmaker()() as session:
        return await session.scalar(select(func.count()).select_from(model))


@pytest.mark.parametrize("how", ["delete", "prune", "prune_with_org"])
async def test_the_held_text_of_an_off_user_reaches_no_embedder(embedders, how: str):
    if how == "prune_with_org":  # The user is off through the org alone.
        await _org("closed", memory=False)
        await _push("off", orgId="closed")
    else:
        await _push("off", memorySelfEnabled=False)
    await _push("on")
    await _push("bystander", memorySelfEnabled=False)
    await _hold("off", "on")

    if how == "delete":
        await _delete("off")
    else:
        count, removed = await _prune("on", "bystander")
        assert (count, removed) == (2 if how == "prune_with_org" else 1, {"off"})

    assert await _send_held(embedders) == _texts("on")
    assert await _stored(MemoryCaptureTurn) == 2  # The held turns stay stored.
    assert await _stored(SessionMemory) == 3  # Both held rows, and the new one of "on".
    rows = await _rows()
    assert (rows["off"]["role"], rows["off"]["orgId"]) == (_MARK, None)
    assert (rows["bystander"]["role"], rows["on"]["role"]) == ("member", "member")


async def test_a_prune_keeps_the_off_users_of_every_batch(monkeypatch):
    monkeypatch.setattr(principals, "_CHUNK", 1)
    await _push("off-1", memorySelfEnabled=False)
    await _push("off-2", memorySelfEnabled=False)

    assert await _prune() == (2, {"off-1", "off-2"})

    roles = {user_id: row["role"] for user_id, row in (await _rows()).items()}
    assert roles == {"off-1": _MARK, "off-2": _MARK}


@pytest.mark.parametrize("how", ["delete", "prune", "prune_with_org"])
async def test_a_user_with_memory_on_is_removed_as_before(embedders, how: str):
    if how == "prune_with_org":  # The org goes in the same prune. It was on until then.
        await _org("open", memory=True)
        await _push("gone", orgId="open")
    else:
        await _push("gone")
    await _push("other")
    await _hold("gone")

    if how == "delete":
        await _delete("gone")
    else:
        await _prune("other")

    assert list(await _rows()) == ["other"]
    assert await _send_held(embedders) == _texts("gone")


@pytest.mark.parametrize("how", ["delete", "prune"])
async def test_with_auth_off_the_row_of_an_off_user_is_removed(how: str, monkeypatch):
    await _push("off", memorySelfEnabled=False)
    _sign_out(monkeypatch)

    if how == "delete":
        await _delete("off")
    else:
        await _prune()

    assert await _rows() == {}


async def test_the_kept_row_holds_closed_values_only():
    await _org("acme", memory=True)
    switches = ProjectStateSnapshot(_PROJECT, True, False, True, True, False)
    personal: dict[str, Any] = dict.fromkeys(
        [name for name in _ON if name.endswith("At")], _TS
    ) | dict.fromkeys([name for name, value in _ON.items() if value is False], True)
    pushed = personal | {
        "role": "master_admin",
        "orgId": "acme",
        "memorySelfEnabled": False,
        "summarizerFallbackAllowed": True,
        "links": {"/p": "git:host/repo"},
        "memoryGrants": {"judge": {"state": "on"}},
        "memorySelf": {"judge": {"state": "off"}},
    }
    await _push("off", projects=(switches,), **pushed)
    await _push("other", projects=(switches,))

    async with get_memory_sessionmaker()() as session, session.begin():
        # The gateway session can already hold the row that the delete changes in place.
        held = await principals.get_principal(session, "off")
        await principals.delete_principal(session, "off")
        assert held is not None and held.role == _MARK

    row = (await _rows())["off"]
    assert row.pop("syncedAt") > _TS
    assert row == {
        "userId": "off",
        "version": 2,
        "role": _MARK,
        "orgId": None,
        "enabled": False,
        "memoryEnabled": False,
        "memorySelfEnabled": False,
        "memoryAdminEnabled": False,
        "sessionContentOptIn": False,
        "captureUnattributedEnabled": False,
        "usefulnessJudgeEnabled": False,
        "summarizerFallbackAllowed": False,
        "approvedAt": None,
        "agentMemoryOptInAt": None,
        "usefulnessJudgeOptInAt": None,
        "usefulnessJudgeEnabledAt": None,
        "usefulnessCrosscheckOptInAt": None,
        "links": {},
        "memoryGrants": {},
        "memorySelf": {},
    }
    async with get_memory_sessionmaker()() as session:
        owners = list(await session.scalars(select(MemoryPrincipalProject.userId)))
    assert owners == ["other"]


async def test_a_second_delete_and_prune_leave_the_kept_row():
    await _push("off", memorySelfEnabled=False)
    await _delete("off")
    kept = await _rows()

    await _delete("off")
    assert await _prune() == (0, set())

    assert await _rows() == kept


async def test_no_read_of_a_live_principal_shows_the_kept_row(monkeypatch):
    await _push("off", memorySelfEnabled=False)
    await _delete("off")
    sm = get_memory_sessionmaker()

    async with sm() as session:
        assert await principals.get_principal(session, "off") is None
        assert await principals.get_principal_dict(session, "off") is None
        assert await principals.load_view(session, "off") is None
        assert await principals.get_principals_by_ids(session, ["off"]) == {}
        # The predicates that decide "off" still read the row.
        assert await off_user_ids(session, ["off"]) == {"off"}
        assert await principals.hard_off_user_ids(session, ["off"]) == {"off"}
    _sign_out(monkeypatch)
    async with sm() as session:  # With auth off, a user with no mirror row consents.
        assert await session_memory_archive.consenting_owners(session, ["off"]) == {"off"}


async def test_a_push_with_memory_on_releases_the_held_text(embedders):
    await _push("back", memorySelfEnabled=False)
    await _hold("back")
    await _delete("back")

    assert await _push("back") is True

    assert await _send_held(embedders) == _texts("back")


async def test_a_push_of_a_closed_user_makes_the_kept_row_live():
    await _push("back", memorySelfEnabled=False)
    await _delete("back")
    closed = {name: False for name, value in _ON.items() if isinstance(value, bool)}

    assert await _push("back", **closed) is True

    async with get_memory_sessionmaker()() as session:
        assert await principals.get_principal(session, "back") is not None


@pytest.mark.parametrize("how", ["delete", "prune"])
@pytest.mark.parametrize("registration", ["same", "changed", "missing"])
async def test_a_project_opt_out_holds_turns_until_a_new_snapshot(embedders, how, registration):
    blocked = ProjectStateSnapshot(_PROJECT, False, True, True, False, False)
    other = ProjectStateSnapshot("/other", True, False, True, False, False)
    await _push("back", projects=(other, blocked), links={_PROJECT: "git:example/repo"})
    await _push("allowed", projects=(other,))
    await _hold("back", "allowed")
    sm = get_memory_sessionmaker()
    if how == "delete":
        await _delete("back")
        await _delete("allowed")
    else:
        assert await _prune() == (2, {"back", "allowed"})

    assert await enrichment.enrich_batch(sm) == 1
    assert [texts for _, texts in embedders.requests] == [["turn of allowed"]]
    kept = await _rows()
    assert list(kept) == ["back"]
    row = kept["back"]
    assert row["role"] == _MARK
    assert row["links"] == row["memorySelf"] == row["memoryGrants"] == {}
    assert await _stored(MemoryPrincipalProject) == 0
    assert await _stored(MemoryCaptureTurn) == 2
    await _delete("back")
    assert await _prune() == (0, set())
    assert await _rows() == kept

    embedders.requests.clear()
    if registration == "same":
        await _push("back", projects=(blocked,))
        assert await enrichment.enrich_batch(sm) == 0
        assert embedders.requests == []
        assert await _stored(MemoryCaptureTurn) == 2
    if registration == "changed":
        enabled = ProjectStateSnapshot(_PROJECT, True, False, True, False, False)
        await _push("back", projects=(enabled,))
    else:
        await _push("back")
    assert await enrichment.enrich_batch(sm) == 1
    assert [texts for _, texts in embedders.requests] == [["turn of back"]]
    assert (await _rows())["back"]["links"] == {}


@pytest.mark.parametrize("how", ["delete", "prune"])
async def test_project_rows_alone_can_hold_waiting_turns(embedders, how):
    sm = get_memory_sessionmaker()
    async with sm() as session, session.begin():
        for owner in ("first", "last"):
            session.add(MemoryPrincipalProject(userId=owner, project=_PROJECT, injectDisabled=True))
    await _hold("first", "last", "allowed")
    if how == "delete":
        await _delete("first")
        await _delete("last")
    else:
        assert await _prune() == (0, {"first", "last"})

    await enrichment.enrich_batch(sm)
    assert [texts for _, texts in embedders.requests] == [["turn of allowed"]]
    assert await _stored(MemoryPrincipalProject) == 0
    assert await _prune() == (0, set())
    await _push("first")
    embedders.requests.clear()
    assert await enrichment.enrich_batch(sm) == 1
    assert [texts for _, texts in embedders.requests] == [["turn of first"]]


async def test_a_push_cannot_write_the_mark_of_a_kept_row():
    await _push("forger", role=_MARK)

    assert (await _rows())["forger"]["role"] == "member"
    assert await _push("forger", role=_MARK) is False
