"""Shared setup for the tests of the pool check.

BOB reads. ANN is the other member of the pool of PROJECT. Members, principals and memory rows are
real database rows. Each change writes through the repositories, as another process does, so no
event of this process clears a saved block.

With the ``layout`` fixture, a test also runs where two keys name one project. BOB then asks for the
git key, and both members are in the pool of each key.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import loop_reading, recall_injection
from memtrunk_memory.repositories import memory_project_share, principals
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.memory_service_wire import (
    HopServiceRequest,
    HopServiceResponse,
    RecallServiceResponse,
)
from memtrunk_memory.shared.models import (
    MemoryInjectionEvent,
    MemoryInjectionQuery,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, ProjectStateSnapshot
from tests.test_ledger_erase_forms import _principal
from tests.test_recall_loop_scope import (
    PROJECT,
    QUESTION,
    _configure,
    _found,
    _recall,
    _row,
    _seed,
)

ANN, BOB = "ann", "bob"
ORG, OTHER_ORG = "org-1", "org-2"
THEIRS, MINE = "theirs", "mine"
FIRST = {"role": "user", "content": QUESTION}
LATER = [FIRST, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
# A git key sorts after the path key of the same project.
GIT = "git:example.org/alpha"
LINKS = {PROJECT: GIT}

# The project key that BOB asks for.
_asked = {"project": PROJECT}


@pytest.fixture(params=[PROJECT, GIT], ids=["one-key", "linked-keys"])
def layout(request: pytest.FixtureRequest) -> Iterator[str]:
    _asked["project"] = request.param
    yield request.param
    _asked["project"] = PROJECT


async def link_keys(db: Any, links: dict[str, str] = LINKS, *users: str) -> None:
    """Join the pool of the git key too, and link the paths of *links* to it."""
    for user_id in users or (ANN, BOB):
        await write_principal(user_id, links=links)
        await memory_project_share.join(db, GIT, user_id)
        # The next principal is written in another session, which needs the write lock.
        await db.commit()


async def setup(db: Any, *, rows: bool = True, **knobs: Any) -> None:
    await _configure(memoryLedgerEnabled=True, memoryProjectSharingEnabled=True, **knobs)
    for org_id in (ORG, OTHER_ORG):
        await principals.upsert_org(db, OrgSnapshot(org_id, True, True))
    for user_id in (ANN, BOB):
        await principals.upsert_principal(db, _principal(user_id))
        await memory_project_share.join(db, PROJECT, user_id)
    await db.commit()
    if _asked["project"] == GIT:
        await link_keys(db)
    if rows:
        await _seed(
            db,
            _row(THEIRS, user_id=ANN, session_id="s-ann"),
            _row(MINE, user_id=BOB, session_id="s-bob"),
        )


async def write_principal(user_id: str, **over: Any) -> None:
    if _asked["project"] == GIT:
        over = {"links": LINKS} | over
    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.upsert_principal(session, replace(_principal(user_id), **over))


async def leave(user_id: str, project: str = PROJECT) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await memory_project_share.leave(session, project, user_id)


async def remove(user_id: str, project: str | None = None) -> None:
    """Remove one pool row, as a project delete does."""
    async with get_memory_sessionmaker()() as session, session.begin():
        await memory_project_share.remove(session, project or _asked["project"], user_id)


async def _member_principal_removed() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.delete_principal(session, ANN)


_WITHDRAWN = (ProjectStateSnapshot(PROJECT, False, True, False, False, False),)

CHANGES: dict[str, Callable[[], Awaitable[Any]]] = {
    "member_leaves": lambda: leave(ANN, _asked["project"]),
    "reader_leaves": lambda: leave(BOB, _asked["project"]),
    "member_removed_from_pool": lambda: remove(ANN),
    "member_disabled": lambda: write_principal(ANN, enabled=False),
    "member_changes_org": lambda: write_principal(ANN, orgId=OTHER_ORG),
    "member_loses_org": lambda: write_principal(ANN, orgId=None),
    "reader_changes_org": lambda: write_principal(BOB, orgId=OTHER_ORG),
    "reader_loses_org": lambda: write_principal(BOB, orgId=None),
    "member_withdraws_project": lambda: write_principal(ANN, projects=_WITHDRAWN),
    "member_memory_off": lambda: write_principal(ANN, memorySelfEnabled=False),
    "member_principal_removed": _member_principal_removed,
    "sharing_off": lambda: knob_store.set_knobs({"memoryProjectSharingEnabled": False}),
}


async def ask(
    user_id: str = BOB, pin: str = "pin", *, later: bool = False, **request: Any
) -> RecallServiceResponse:
    values = {
        "user_id": user_id,
        "project": _asked["project"],
        "pin_key": pin,
        "session_id": pin,
        "attribution_session_id": pin,
        "query_text": QUESTION,
        "messages": LATER if later else [FIRST],
    }
    return await _recall(**(values | request))


def sent(reply: RecallServiceResponse) -> str:
    return (reply.block or "") + "".join(entry["text"] for entry in reply.replay)


def saved(user_id: str = BOB) -> str:
    """The text of each saved block of *user_id*."""
    return "".join(
        entry.text
        for (owner, _), ledger in ledger_module._ledgers.items()
        if owner == user_id
        for entry in ledger.entries
    )


def theirs(text: str) -> bool:
    return bool(_found(text, {THEIRS}))


def mine(text: str) -> bool:
    return bool(_found(text, {MINE}))


async def hop(
    reply: RecallServiceResponse, *, pin: str | None = "pin", **over: Any
) -> HopServiceResponse:
    """One hop with the loop context of *reply*, which saves its evidence in the ledger *pin*. It
    forwards the loop fields as a host does."""
    assert reply.loop is not None
    target = {
        "user_id": BOB,
        "pin_key": pin,
        "turn_index": 0,
        "turn_hash": ledger_module.canonical_turn_hash(FIRST),
        "anchor_hash": ledger_module.canonical_turn_hash(FIRST),
        "messages_len": 1,
    }
    values = reply.loop | {"query": QUESTION, "seen_ids": [], "ledger": target if pin else None}
    return await loop_reading.execute_service_hop(HopServiceRequest.from_wire_dict(values | over))


async def tool_recall(user_id: str = BOB, **request: Any) -> dict[str, Any]:
    result = await recall_injection.execute_mcp_recall(
        **({"user_id": user_id, "query": QUESTION, "project": _asked["project"]} | request)
    )
    await recall_injection.drain_pending_writes()
    return result


def tool_text(result: dict[str, Any]) -> str:
    return result["formatted"] + "".join(item["content"] for item in result["items"])


async def ids_of(user_id: str) -> set[int]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(
            select(SessionMemory.id).where(SessionMemory.userId == user_id)
        )
        return set(rows)


async def stored_ids(user_id: str = BOB) -> set[int]:
    """Each memory id that an injection event of *user_id* holds."""
    async with get_memory_sessionmaker()() as session:
        events = await session.scalars(
            select(MemoryInjectionEvent).where(MemoryInjectionEvent.userId == user_id)
        )
        return {
            int(memory_id)
            for event in events
            for column in (event.candidateIds, event.renderedIds, event.poolIds)
            for memory_id in column or ()
        }


async def stored_queries(user_id: str = BOB) -> int:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(
            select(MemoryInjectionQuery.id).where(MemoryInjectionQuery.userId == user_id)
        )
        return len(rows.all())
