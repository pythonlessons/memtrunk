"""Live capture stores no turn of a user with memory off, and the documented repair of an old
delete closes a user (``docs/upgrading.md``)."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select, text

from memtrunk_memory._facade.capture import capture_turns
from memtrunk_memory.repositories import capture_inbox, enrichment_backlog
from memtrunk_memory.shared.capture import CaptureResult, CaptureTurn
from memtrunk_memory.shared.models import MemoryCaptureTurn, SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import ProjectStateSnapshot
from tests.service_support import AUTH, make_service  # noqa: F401
from tests.settings_support import reset_settings_caches
from tests.test_enrichment_memory_off import _DEEP_FORBID, _OFF_STATES, _closed_orgs
from tests.test_principal_delete_memory_off import (
    _ON,
    _PROJECT,
    _delete,
    _hold,
    _push,
    _rows,
    _send_held,
    _texts,
    embedders,  # noqa: F401
)


def _sign_in(monkeypatch: pytest.MonkeyPatch, *, on: bool = True) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true" if on else "false")
    reset_settings_caches()


def _turn(user_id: str, **changes: Any) -> CaptureTurn:
    fields: dict[str, Any] = {
        "capture_key": f"k-{user_id}",
        "ts": "2026-08-18T00:00:00.000Z",
        "user_id": user_id,
        "role": "user",
        "content": f"turn of {user_id}",
        "session_id": "s1",
    }
    return CaptureTurn(**fields | changes)


async def _stored_users() -> list[str]:
    async with get_memory_sessionmaker()() as session:
        return sorted(await session.scalars(select(MemoryCaptureTurn.userId)))


@pytest.mark.parametrize("state", _OFF_STATES)
async def test_no_turn_of_a_user_with_memory_off_is_stored(db_engine, monkeypatch, state):
    _sign_in(monkeypatch)
    await _closed_orgs()
    await _push("u", **_OFF_STATES[state])

    assert await capture_turns([_turn("u")]) == CaptureResult(0, 0, 1)
    assert await _stored_users() == []


async def test_a_kept_row_of_a_deleted_off_user_stores_no_turn(db_engine, monkeypatch):
    _sign_in(monkeypatch)
    await _push("u", memorySelfEnabled=False)
    await _delete("u")

    assert await capture_turns([_turn("u")]) == CaptureResult(0, 0, 1)
    assert await _stored_users() == []


@pytest.mark.parametrize(
    "restriction",
    [
        {"projects": (ProjectStateSnapshot(_PROJECT, False, True, True, False, False),)},
        _DEEP_FORBID,
    ],
    ids=["project_off", "deep_forbid"],
)
async def test_a_kept_row_stores_no_turn_in_any_project_until_the_next_push(
    db_engine, monkeypatch, restriction
):
    _sign_in(monkeypatch)
    await _push("u", **restriction)
    before = _turn("u", capture_key="before", project="/other")
    assert await capture_turns([before]) == CaptureResult(1, 0, 0)

    await _delete("u")
    turns = [_turn("u", capture_key=f"k-{p}", project=p) for p in (_PROJECT, "/other", None)]
    assert await capture_turns(turns) == CaptureResult(0, 0, 3)

    await _push("u")
    assert await capture_turns(turns) == CaptureResult(3, 0, 0)


async def test_a_deep_memory_forbid_alone_still_stores_the_turn(db_engine, monkeypatch):
    _sign_in(monkeypatch)
    await _push("u", **_DEEP_FORBID)

    assert await capture_turns([_turn("u")]) == CaptureResult(1, 0, 0)
    assert await _stored_users() == ["u"]


async def test_a_mixed_batch_drops_only_the_turns_of_the_off_user(db_engine, monkeypatch):
    _sign_in(monkeypatch)
    await _push("off", memorySelfEnabled=False)
    await _push("on")
    batch = [_turn("off"), _turn("on"), _turn("nobody"), _turn("on", role="system")]

    assert await capture_turns(batch) == CaptureResult(2, 0, 2)
    assert await _stored_users() == ["nobody", "on"]
    assert await capture_turns(batch) == CaptureResult(0, 2, 2)


async def test_the_state_is_read_once_in_the_write_transaction(db_engine, monkeypatch):
    _sign_in(monkeypatch)
    await _push("on")
    calls = []
    read, insert = enrichment_backlog.off_user_ids, capture_inbox.insert_turns

    async def record_read(session, user_ids):
        calls.append(("read", session.sync_session.get_transaction()))
        return await read(session, user_ids)

    async def record_insert(session, turns):
        calls.append(("insert", session.sync_session.get_transaction()))
        return await insert(session, turns)

    monkeypatch.setattr(enrichment_backlog, "off_user_ids", record_read)
    monkeypatch.setattr(capture_inbox, "insert_turns", record_insert)

    assert await capture_turns([_turn("on"), _turn("nobody")]) == CaptureResult(2, 0, 0)
    assert [name for name, _ in calls] == ["read", "insert"]
    assert calls[0][1] is calls[1][1] is not None


async def test_a_failed_state_read_stores_nothing_and_a_retry_stores(db_engine, monkeypatch):
    _sign_in(monkeypatch)
    await _push("on")

    async def fail(*_args: Any) -> set[str]:
        raise OSError("stub read failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(enrichment_backlog, "off_user_ids", fail)

        assert await capture_turns([_turn("on")]) is None

    assert await _stored_users() == []
    assert await capture_turns([_turn("on")]) == CaptureResult(1, 0, 0)


async def test_with_auth_off_the_state_is_not_read(db_engine, monkeypatch):
    _sign_in(monkeypatch, on=False)
    await _push("off", memorySelfEnabled=False)

    async def fail(*_args: Any) -> set[str]:
        raise AssertionError("auth is off")

    monkeypatch.setattr(enrichment_backlog, "off_user_ids", fail)

    assert await capture_turns([_turn("off")]) == CaptureResult(1, 0, 0)
    assert await _stored_users() == ["off"]


# What the operator can send back. ``enabled`` is False in each of them, as the steps say.
_RESTRICTIONS: dict[str, dict[str, Any]] = {
    "unknown": {},
    "memory_off": {"memorySelfEnabled": False},
    "deep_forbid": _DEEP_FORBID,
    "project_off": {
        "projects": [
            {
                "project": _PROJECT,
                "enabled": False,
                "injectDisabled": True,
                "captureEnabled": True,
                "deepMemoryEnabled": False,
                "deepMemoryDisabled": False,
            }
        ]
    },
}


@pytest.mark.parametrize("restriction", _RESTRICTIONS)
async def test_the_documented_repair_closes_a_user_that_an_older_delete_removed(
    make_service, embedders, monkeypatch, restriction
):
    _sign_in(monkeypatch)
    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", "0")
    client = await make_service()
    # An older delete removed the row and kept the stored text, so nothing holds it.
    await _push("other")
    await _hold("gone", "other")
    async with get_memory_sessionmaker()() as session:
        assert await enrichment_backlog.off_user_ids(session, {"gone"}) == set()

    body = _ON | {"enabled": False} | _RESTRICTIONS[restriction]
    pushed = await client.put("/v1/principals/gone", headers=AUTH, json=body)
    deleted = await client.delete("/v1/principals/gone", headers=AUTH)

    assert (pushed.json(), deleted.json()) == ({"changed": True}, {"deleted": True})
    check = text('SELECT "role" FROM memory_principal WHERE "userId" = \'gone\'')
    async with get_memory_sessionmaker()() as session:
        assert await session.scalar(check) == "memtrunk:deleted"
    assert sorted(await _rows()) == ["gone", "other"]
    assert await _send_held(embedders) == _texts("other")
    async with get_memory_sessionmaker()() as session:
        for model in (MemoryCaptureTurn, SessionMemory):
            kept = select(model.content).where(model.userId == "gone")
            assert list(await session.scalars(kept)), model
