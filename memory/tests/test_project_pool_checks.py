"""Each use of shared memory checks the pool at that moment.

The uses are a saved recall block, a side request, the copy to a subagent, a hop, a recall that is
still running and ``memory_recall``. Members, principals and memory rows are real database rows.
"""

from __future__ import annotations

import pytest

from memtrunk_memory.injection import loop_reading, recall_injection
from tests.project_pool_support import (
    ANN,
    CHANGES,
    FIRST,
    ask,
    hop,
    ids_of,
    layout,  # noqa: F401
    mine,
    saved,
    sent,
    setup,
    stored_ids,
    theirs,
    tool_recall,
    tool_text,
)
from tests.test_ledger_erase_forms import _Gate
from tests.test_recall_loop_scope import providers  # noqa: F401

# Each test runs with one project key and with two linked keys.
pytestmark = pytest.mark.usefixtures("layout")

ALL_CHANGES = list(CHANGES)


@pytest.mark.parametrize("change", ALL_CHANGES)
async def test_a_saved_block_is_not_replayed_after_a_pool_change(db_session, change):
    await setup(db_session)
    assert theirs(sent(await ask()))
    assert theirs(sent(await ask(later=True)))

    await CHANGES[change]()
    reply = await ask(later=True)

    assert not theirs(sent(reply) + saved())
    # The request ran its own recall and saved it.
    assert mine(sent(reply)) and mine(saved())


@pytest.mark.parametrize("change", ALL_CHANGES)
async def test_a_side_request_replays_nothing_after_a_pool_change(db_session, change):
    await setup(db_session)
    await ask()
    assert theirs(sent(await ask(later=True, is_side_request=True)))

    await CHANGES[change]()

    assert not theirs(sent(await ask(later=True, is_side_request=True)))


async def _child(**request):
    return await ask(pin="child", parent_pin_key="pin", agent_id="agent-x", **request)


@pytest.mark.parametrize("change", ALL_CHANGES)
async def test_a_subagent_copies_no_block_after_a_pool_change(db_session, change):
    await setup(db_session, memorySubagentRecallMode="seed")
    await ask()

    await CHANGES[change]()
    reply = await _child()

    assert not theirs(sent(reply))
    assert mine(sent(reply))
    assert saved().count("zq-theirs") <= 1  # the parent keeps its block until its own next turn


async def test_a_subagent_copies_the_shared_block_while_the_pool_holds(db_session, monkeypatch):
    await setup(db_session, memorySubagentRecallMode="seed")
    await ask()

    async def no_search(*_args, **_kwargs):
        raise AssertionError("a copy needs no recall of its own")

    monkeypatch.setattr(recall_injection, "recall", no_search)

    assert theirs(sent(await _child()))


@pytest.mark.parametrize("change", ALL_CHANGES)
async def test_a_hop_reads_the_pool_again(db_session, change):
    await setup(db_session)
    loop_reply = await ask(pin="loop")

    assert theirs((await hop(loop_reply, pin=None)).rendered or "")
    await CHANGES[change]()
    result = await hop(loop_reply)

    assert not theirs((result.rendered or "") + saved().replace(sent(loop_reply), ""))
    assert mine(result.rendered or "")
    assert not set(result.new_ids) & await ids_of(ANN)


@pytest.mark.parametrize("change", ALL_CHANGES)
async def test_a_change_during_a_hop_keeps_only_the_own_rows(install_session, monkeypatch, change):
    await setup(install_session)
    loop_reply = await ask(pin="loop")
    gate = _Gate(monkeypatch, loop_reading, "recall")

    result = await gate.run(hop(loop_reply), CHANGES[change])

    assert not theirs((result.rendered or "") + saved().replace(sent(loop_reply), ""))
    assert mine(result.rendered or "")
    assert not set(result.new_ids) & await ids_of(ANN)


@pytest.mark.parametrize("ledger", [True, False], ids=["ledger", "no-ledger"])
@pytest.mark.parametrize("change", ALL_CHANGES)
async def test_a_change_during_a_recall_drops_the_block(
    install_session, monkeypatch, change, ledger
):
    await setup(install_session)
    if not ledger:
        await setup_without_ledger()
    gate = _Gate(monkeypatch, recall_injection, "recall")

    reply = await gate.run(ask(), CHANGES[change])

    assert not theirs(sent(reply) + saved())
    assert not await stored_ids() & await ids_of(ANN)


async def setup_without_ledger() -> None:
    from tests.test_recall_loop_scope import _configure

    await _configure(memoryLedgerEnabled=False, memoryProjectSharingEnabled=True)


@pytest.mark.parametrize("max_chars", [None, 4000], ids=["all-items", "shown-items"])
@pytest.mark.parametrize("change", ALL_CHANGES)
async def test_a_change_during_a_tool_recall_returns_nothing_of_the_member(
    install_session, monkeypatch, change, max_chars
):
    await setup(install_session)
    gate = _Gate(monkeypatch, recall_injection, "recall")

    result = await gate.run(tool_recall(max_chars=max_chars), CHANGES[change])

    assert not theirs(tool_text(result))
    assert not await stored_ids() & await ids_of(ANN)


async def test_each_use_shows_the_shared_row_while_the_pool_holds(db_session):
    await setup(db_session)
    reply = await ask()

    assert theirs(sent(reply)) and theirs(saved())
    assert theirs(sent(await ask(later=True)))
    assert theirs(tool_text(await tool_recall()))
    assert theirs((await hop(reply, pin=None)).rendered or "")
    assert await stored_ids() & await ids_of(ANN)
    assert FIRST
