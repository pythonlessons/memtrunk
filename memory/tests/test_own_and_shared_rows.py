"""A host that stores recall results can tell which rows are the caller's own.

``memory_recall`` marks each item of another pool member, and ``reads.owned`` answers which ids the
caller owns now.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import delete, event, select

from memtrunk_memory import api
from memtrunk_memory.admin.registry import ADMIN_OPERATIONS
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_engine
from tests.project_pool_support import ANN, BOB, MINE, THEIRS, ids_of, leave, setup, tool_recall
from tests.service_support import AUTH, ServiceFactory
from tests.test_recall_loop_scope import PROJECT, _row, providers  # noqa: F401


def _shared_by_marker(result: dict[str, Any]) -> dict[str, bool]:
    return {item["content"].rsplit("zq-", 1)[1]: item["shared"] for item in result["items"]}


@pytest.mark.parametrize("max_chars", [None, 4000], ids=["all-items", "shown-items"])
async def test_each_item_says_whether_it_is_of_another_member(db_session, max_chars):
    await setup(db_session)

    result = await tool_recall(max_chars=max_chars)

    assert _shared_by_marker(result) == {MINE: False, THEIRS: True}
    assert not any(ANN == value for item in result["items"] for value in item.values())


@pytest.mark.parametrize("max_chars", [None, 4000], ids=["all-items", "shown-items"])
async def test_a_shared_item_names_no_session(db_session, max_chars):
    await setup(db_session)

    result = await tool_recall(max_chars=max_chars)

    sessions = {item["content"].rsplit("zq-", 1)[1]: item["sessionId"] for item in result["items"]}
    assert sessions == {MINE: "s-bob", THEIRS: None}


async def test_no_item_is_shared_outside_a_pool(db_session):
    await setup(db_session)
    await leave(BOB)

    assert _shared_by_marker(await tool_recall()) == {MINE: False}


@pytest.mark.parametrize("pooled", [True, False])
async def test_an_item_without_an_owner_counts_as_shared_in_a_pool_only(
    db_session, monkeypatch, pooled
):
    await setup(db_session)
    if not pooled:
        await leave(BOB)

    async def ownerless(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "id": 999_999,
                "ts": "2026-01-01T00:00:00.000Z",
                "role": "user",
                "tier": "episodic",
                "content": "zq-nobody",
                "project": PROJECT,
                "score": 1.0,
            }
        ]

    monkeypatch.setattr(recall_injection, "recall", ownerless)

    assert _shared_by_marker(await tool_recall()) == {"nobody": pooled}


def _actor(user_id: str, **over: Any) -> api.MemoryActor:
    fields: dict[str, Any] = {
        "user_id": user_id,
        "role": "member",
        "org_id": "org-1",
        "auth_enabled": True,
        "can_read_all": False,
        "is_master_admin": False,
        "read_only": False,
        "impersonating": False,
    }
    return api.MemoryActor(**(fields | over))


async def _owned(ids: Any, actor: api.MemoryActor | None = None) -> list[int]:
    result = await api.memory_admin_call("reads.owned", actor or _actor(BOB), body={"ids": ids})
    assert result.audit == ()
    return result.body["ids"]


async def _two_owners(db_session) -> tuple[int, int]:
    await setup(db_session)
    (own,), (foreign,) = await ids_of(BOB), await ids_of(ANN)
    return own, foreign


async def test_only_the_ids_of_the_caller_come_back(db_session):
    own, foreign = await _two_owners(db_session)
    await insert_memories(
        db_session,
        [_row("gone", user_id=BOB), _row("next", user_id=BOB)],
    )
    await db_session.commit()
    gone, kept = sorted(await ids_of(BOB) - {own})
    await db_session.execute(delete(SessionMemory).where(SessionMemory.id == gone))
    await db_session.commit()

    assert await _owned([own]) == [own]
    for refused in (foreign, gone, 2_000_000):
        assert await _owned([refused]) == []
    assert await _owned([kept, foreign, gone, own, own, 2_000_000]) == sorted([own, kept])


@pytest.mark.parametrize(
    "over",
    [
        {"role": "master_admin", "can_read_all": True, "is_master_admin": True},
        {"auth_enabled": False},
        {"read_only": True, "impersonating": True},
    ],
    ids=["master-admin", "no-auth", "read-only"],
)
async def test_the_answer_is_for_the_actor_alone(db_session, over):
    own, foreign = await _two_owners(db_session)

    assert await _owned([own, foreign], _actor(BOB, **over)) == [own]


async def test_a_hidden_row_is_left_out(db_session):
    own, _ = await _two_owners(db_session)
    hidden = _row("hidden", user_id=BOB) | {
        "tier": "semantic",
        "originClass": "agent",
        "sessionKind": "subagent",
        "isLatest": False,
    }
    await insert_memories(db_session, [hidden])
    await db_session.commit()
    every = list(await db_session.scalars(select(SessionMemory.id)))
    assert len(every) == 3

    assert await _owned(every) == [own]


async def test_the_read_is_one_statement(db_session):
    own, foreign = await _two_owners(db_session)
    seen: list[str] = []

    def record(_conn: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        seen.append(statement)

    event.listen(get_memory_engine().sync_engine, "before_cursor_execute", record)
    await _owned([own, foreign])
    event.remove(get_memory_engine().sync_engine, "before_cursor_execute", record)

    assert len(seen) == 1


@pytest.mark.parametrize(
    "ids",
    [list(range(1, 202)), [], [0], [-1], ["1"], [True], [1.5], [2**31], None, 1],
    ids=["201", "none", "zero", "negative", "text", "bool", "float", "large", "null", "scalar"],
)
async def test_a_list_outside_the_limits_is_refused(db_session, ids):
    with pytest.raises(api.MemoryAdminError) as raised:
        await _owned(ids)

    assert raised.value.status_code == 422


async def test_a_full_list_is_accepted(db_session):
    own, _ = await _two_owners(db_session)

    assert await _owned([own, *range(1000, 1199)]) == [own]


async def test_the_service_route_answers(db_session, make_service: ServiceFactory):
    own, foreign = await _two_owners(db_session)
    client = await make_service()
    actor = _actor(BOB).model_dump()

    response = await client.post(
        "/v1/admin/memories/owned",
        headers=AUTH,
        json={"actor": actor, "body": {"ids": [own, foreign]}},
    )

    assert (response.status_code, response.json()["result"]) == (200, {"ids": [own]})
    assert ADMIN_OPERATIONS["reads.owned"].path == "/v1/admin/memories/owned"
