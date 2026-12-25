"""Which saved blocks a request uses, with and without ``own_rows_only``.

A request with the option never uses blocks that a search over the pool wrote. A request without it
never uses blocks that a recall with the option wrote.

In ``_pool`` the caller's row ranks first and the block holds one row. So a saved block of the pool
shows only the caller's row, while the ids of the search hold the row of the other member too.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import loop_reading, recall_injection
from memtrunk_memory.injection.hop_render import wrap_hop_block
from memtrunk_memory.injection.ledger_erase import RowSources
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.memory_service_wire import RecallServiceResponse
from memtrunk_memory.shared.models import MemoryInjectionEvent
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.project_pool_support import (
    ANN,
    BOB,
    FIRST,
    LATER,
    MINE,
    THEIRS,
    ask,
    hop,
    ids_of,
    mine,
    saved,
    sent,
    setup,
    theirs,
)
from tests.test_recall_loop_scope import PROJECT, QUESTION, _row, _seed, providers  # noqa: F401


def _ranked(marker: str, user_id: str, match: int) -> dict[str, Any]:
    # The newer row with more matches ranks first in each run.
    age = -60 if user_id == BOB else -86400
    row = _row(marker, user_id=user_id, session_id=f"s-{user_id}", age_seconds=age)
    return row | {"content": f"{f'{QUESTION} ' * match}note zq-{marker}"}


async def _pool(db: Any, *, rows: bool = True, **knobs: Any) -> None:
    await setup(db, rows=False, **({"memoryInjectionMaxRows": 1} | knobs))
    if rows:
        await _seed(db, _ranked(MINE, BOB, 4), _ranked(THEIRS, ANN, 1))


async def _assert_own(reply: RecallServiceResponse) -> None:
    assert not theirs(sent(reply))
    assert reply.loop is None or reply.loop["user_id"] == BOB
    assert not set(reply.loop["seen_ids"] if reply.loop else ()) & await ids_of(ANN)


async def _pooled_block_of_own_rows(**request: Any) -> RecallServiceResponse:
    reply = await ask(**request)
    assert mine(sent(reply)) and not theirs(sent(reply))
    assert reply.loop is not None and set(reply.loop["seen_ids"]) >= await ids_of(ANN)
    return reply


async def _events() -> list[MemoryInjectionEvent]:
    async with get_memory_sessionmaker()() as session:
        events = select(MemoryInjectionEvent).where(MemoryInjectionEvent.userId == BOB)
        return list(await session.scalars(events))


_CHILD = {"pin": "child", "parent_pin_key": "pin", "agent_id": "agent-x"}
_SIDE = {"later": True, "is_side_request": True}


@pytest.mark.parametrize("request_over", [{"later": True}, _CHILD], ids=["main", "subagent"])
async def test_a_pooled_block_of_own_rows_is_not_used_with_the_option(db_session, request_over):
    await _pool(db_session, memorySubagentRecallMode="seed")
    await _pooled_block_of_own_rows()
    last = max(event.id for event in await _events())

    own = await ask(**request_over, own_rows_only=True)

    assert mine(sent(own))
    await _assert_own(own)
    # The caller has one row, so no count and no id of a new event holds another one.
    newer = [event for event in await _events() if event.id > last]
    assert newer and all(event.rowCount <= 1 for event in newer)
    stored = {
        int(memory_id)
        for event in newer
        for column in (event.candidateIds, event.renderedIds, event.poolIds)
        for memory_id in column or ()
    }
    assert not stored & await ids_of(ANN)


async def test_a_side_request_with_the_option_sends_no_pooled_block(db_session):
    await _pool(db_session)
    await _pooled_block_of_own_rows()

    own = await ask(**_SIDE, own_rows_only=True)

    assert sent(own) == "" and own.loop is None
    assert mine(sent(await ask(**_SIDE)))


@pytest.mark.parametrize("loop", [True, False], ids=["loop", "no-loop"])
async def test_an_empty_pooled_recall_does_not_stop_an_own_recall(db_session, loop):
    await _pool(
        db_session, rows=False, memoryLoopReadingEnabled=loop, memoryMechanismNoteInSystem=loop
    )
    assert sent(await ask()) == ""
    await _seed(db_session, _ranked(MINE, BOB, 1))

    own = await ask(later=True, own_rows_only=True)

    assert mine(sent(own))


async def test_a_subagent_does_not_copy_an_empty_pooled_recall(db_session):
    # With the note outside the system zone, the empty recall still saves the directive.
    await _pool(
        db_session,
        rows=False,
        memoryMechanismNoteInSystem=False,
        memorySubagentRecallMode="seed",
    )
    await ask()
    await _seed(db_session, _ranked(MINE, BOB, 1))

    child = await ask(**_CHILD, own_rows_only=True)

    assert mine(sent(child))


def _carrier() -> Any:
    return SimpleNamespace(state=SimpleNamespace(proxy_memory_enabled=True))


async def _build_later() -> Any:
    """One request of the session without the option, from a host in the same process."""
    built = await api.build_recalled_memory_deadlined(
        _carrier(),
        lambda: QUESTION,
        BOB,
        PROJECT,
        deadline_ms=0,
        pin_key="pin",
        messages=LATER,
        attribution_session_id="pin",
    )
    await recall_injection.drain_pending_writes()
    assert built is not None and built.loop is not None
    return built


async def _run_hop(loop: Any, seen_ids: set[Any], sources: RowSources | None = None) -> str:
    rendered = await loop_reading.run_hop(
        get_memory_sessionmaker(),
        user_id=loop.user_id,
        query=QUESTION,
        project=loop.project,
        now=loop.now,
        seen_ids=seen_ids,
        share_authorized_projects=loop.share_authorized_projects,
        pool_project=loop.pool_project,
        sources=sources,
    )
    assert rendered
    return rendered


async def test_the_ids_of_a_hop_that_saves_nothing_do_not_reach_an_own_request(db_session):
    await _pool(db_session)
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    await ask()
    await knob_store.set_knobs({"memoryProjectSharingEnabled": True})
    # It sends the saved block again and runs no recall. Its hop grows the set of the ledger.
    loop = (await _build_later()).loop
    assert loop.user_id == [BOB, ANN]
    await _run_hop(loop, loop.seen_ids)
    assert loop.seen_ids >= await ids_of(ANN)

    await _assert_own(await ask(later=True, own_rows_only=True))


async def _service_hop(seen_ids: set[int]) -> str:
    pooled = await ask(pin="other")
    rendered = (await hop(pooled, seen_ids=sorted(seen_ids))).rendered
    assert rendered
    return rendered


async def _process_hop(seen_ids: set[int]) -> str:
    loop = (await _build_later()).loop
    # The set of the host, so that only the save writes into the ledger.
    sources = RowSources()
    rendered = await _run_hop(loop, set(seen_ids), sources)
    assert ledger_module.append_hop_entry(
        user_id=BOB,
        pin_key="saved",
        turn_index=0,
        messages=[FIRST],
        text=wrap_hop_block(rendered),
        sources=sources,
    )
    return rendered


@pytest.mark.parametrize("run", [_service_hop, _process_hop], ids=["service", "in-process"])
async def test_a_saved_pooled_hop_is_not_used_with_the_option(db_session, run):
    await _pool(db_session)
    pin = "pin" if run is _service_hop else "saved"
    await ask(pin=pin, own_rows_only=True)

    # The other member's row is seen already, so the hop shows only the caller's row.
    rendered = await run(await ids_of(ANN))
    assert mine(rendered) and not theirs(rendered)
    own = await ask(pin=pin, later=True, own_rows_only=True)

    assert mine(sent(own)) and wrap_hop_block(rendered) not in sent(own)


async def test_the_ids_of_a_refused_pooled_hop_do_not_reach_an_own_request(db_session):
    await _pool(db_session, memoryLedgerMaxEntries=1)
    await ask(own_rows_only=True)
    await _service_hop(set())
    assert len(ledger_module.peek_ledger(user_id=BOB, pin_key="pin").entries) == 1

    await _assert_own(await ask(later=True, own_rows_only=True))


async def test_an_own_hop_does_not_clear_the_mark_of_a_pooled_block(db_session):
    await _pool(db_session)
    await _pooled_block_of_own_rows()
    other = await ask(pin="other", own_rows_only=True)

    assert (await hop(other)).rendered is not None

    await _assert_own(await ask(later=True, own_rows_only=True))


async def test_a_pooled_block_saved_meanwhile_is_not_used_with_the_option(db_session, monkeypatch):
    await _pool(db_session)
    real = recall_injection.recall
    pooled: list[RecallServiceResponse] = []

    async def meanwhile(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(recall_injection, "recall", real)
        rows = await real(*args, **kwargs)
        pooled.append(await _pooled_block_of_own_rows())
        return rows

    monkeypatch.setattr(recall_injection, "recall", meanwhile)
    own = await ask(own_rows_only=True)

    # A failed precondition of the pooled request does not reach the test through the recall.
    assert pooled and mine(sent(own))
    await _assert_own(own)


async def test_an_own_hop_keeps_the_saved_blocks_for_an_own_request(db_session, monkeypatch):
    await _pool(db_session)
    first = await ask(own_rows_only=True)
    await _seed(db_session, _ranked("later", BOB, 1))
    rendered = (await hop(first, seen_ids=first.loop["seen_ids"])).rendered

    monkeypatch.setattr(recall_injection, "recall", _no_search)
    own = await ask(later=True, own_rows_only=True)

    assert mine(sent(own)) and wrap_hop_block(rendered) in sent(own)


async def test_an_own_directive_is_kept_for_an_own_request(db_session):
    await _pool(db_session, memoryMechanismNoteInSystem=False)
    await ask(query_text="", own_rows_only=True)

    own = await ask(later=True, own_rows_only=True)

    # The directive of the first request and the block of this one.
    assert len(own.replay) == 2


# The other direction: a request without the option after one with it.


@pytest.mark.parametrize("empty", [False, True], ids=["block", "empty"])
@pytest.mark.parametrize("request_over", [{"later": True}, _CHILD], ids=["main", "subagent"])
async def test_a_request_without_the_option_reads_the_pool_after_an_own_request(
    db_session, request_over, empty
):
    # With the note outside the system zone, an empty recall saves the directive.
    await setup(
        db_session,
        rows=False,
        memoryMechanismNoteInSystem=False,
        memorySubagentRecallMode="seed",
    )
    if not empty:
        await _seed(db_session, _ranked(MINE, BOB, 1))
    await ask(own_rows_only=True)
    await _seed(db_session, _ranked(THEIRS, ANN, 1))

    reply = await ask(**request_over)

    assert theirs(sent(reply))
    assert reply.loop is not None and reply.loop["user_id"] == [BOB, ANN]


async def test_a_side_request_without_the_option_sends_no_block_of_an_own_request(db_session):
    await setup(db_session)
    await ask(own_rows_only=True)
    before = saved()

    assert sent(await ask(**_SIDE)) == ""
    # It wrote nothing.
    assert saved() == before
    assert mine(sent(await ask(**_SIDE, own_rows_only=True)))


async def _no_search(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("the saved blocks are sent again")


@pytest.mark.parametrize("sharing", [True, False], ids=["pool", "no-pool"])
@pytest.mark.parametrize("own_rows_only", [True, False], ids=["option", "no-option"])
async def test_two_requests_of_one_kind_keep_the_saved_block(
    db_session, monkeypatch, own_rows_only, sharing
):
    await setup(db_session)
    await knob_store.set_knobs({"memoryProjectSharingEnabled": sharing})
    first = await ask(own_rows_only=own_rows_only)
    monkeypatch.setattr(recall_injection, "recall", _no_search)

    second = await ask(later=True, own_rows_only=own_rows_only)

    assert first.replay and second.replay == first.replay


async def test_a_block_saved_without_a_pool_is_used_with_the_option(db_session, monkeypatch):
    await setup(db_session)
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    first = await ask()
    monkeypatch.setattr(recall_injection, "recall", _no_search)

    assert (await ask(later=True, own_rows_only=True)).replay == first.replay != []


async def test_an_own_request_with_no_recall_keeps_the_block_for_the_next_one(
    db_session, monkeypatch
):
    await setup(db_session)
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    first = await ask()
    monkeypatch.setattr(recall_injection, "recall", _no_search)
    await ask(later=True, own_rows_only=True)

    assert (await ask(later=True)).replay == first.replay != []


async def test_a_block_of_an_own_hop_alone_is_sent_with_a_new_recall(db_session):
    await setup(db_session)
    # No query, so no recall saves anything before the hop.
    first = await ask(query_text="", own_rows_only=True)
    rendered = (await hop(first)).rendered

    reply = await ask(later=True)

    assert wrap_hop_block(rendered) in sent(reply) and theirs(sent(reply))
