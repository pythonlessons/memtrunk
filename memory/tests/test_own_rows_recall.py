"""A recall with ``own_rows_only`` reads the rows of the caller alone.

The option is part of the recall request and of the tool ``memory_recall``. Members, principals and
memory rows are real database rows, see ``project_pool_support.py``. ``test_own_rows_wire.py``
covers the wire.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import event

from memtrunk_memory import api, mcp_server
from memtrunk_memory.admin import mcp
from memtrunk_memory.injection import erase_marks, recall_injection
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.memory_service_wire import RecallServiceResponse
from tests import own_rows_scenarios
from tests.project_pool_support import (
    ANN,
    BOB,
    FIRST,
    ask,
    hop,
    ids_of,
    layout,  # noqa: F401
    mine,
    saved,
    sent,
    setup,
    theirs,
    tool_recall,
    tool_text,
)
from tests.test_ledger_erase_forms import _Gate
from tests.test_recall_loop_scope import PROJECT, QUESTION, providers  # noqa: F401

# A test with this mark runs with one project key and with two linked keys.
linked = pytest.mark.usefixtures("layout")


@linked
async def test_an_own_rows_recall_equals_one_outside_a_pool(db_session, monkeypatch):
    await setup(db_session)

    await own_rows_scenarios.an_own_rows_recall_equals_one_outside_a_pool(monkeypatch)


async def test_the_reply_shows_that_the_option_was_applied(db_session):
    await setup(db_session)

    assert (await ask(own_rows_only=True)).to_wire_dict()["own_rows_only"] is True
    assert "own_rows_only" not in (await ask(pin="other")).to_wire_dict()


async def test_a_reply_with_no_recall_shows_the_option_too(db_session):
    await setup(db_session)
    await knob_store.set_knobs({"memoryInjectionEnabled": False})

    reply = await ask(own_rows_only=True)

    assert reply.block is None and reply.replay == [] and reply.own_rows_only is True


@linked
async def test_a_saved_shared_block_is_not_sent_with_the_option(db_session):
    await setup(db_session)
    assert theirs(sent(await ask()))

    own = await ask(later=True, own_rows_only=True)

    assert mine(sent(own)) and mine(saved())
    assert not theirs(sent(own) + saved())
    # A later request without the option drops the block of own rows and reads the pool again.
    after = await ask(later=True)
    assert theirs(sent(after))


async def _no_search(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("the saved block of own rows is sent again")


async def test_a_saved_block_of_own_rows_is_sent_again(db_session, monkeypatch):
    await setup(db_session)
    first = await ask(own_rows_only=True)
    monkeypatch.setattr(recall_injection, "recall", _no_search)

    assert sent(await ask(later=True, own_rows_only=True)) == sent(first) != ""


async def test_a_block_with_unknown_owners_is_not_sent_with_the_option(db_session):
    await setup(db_session)
    # Without a pool, the block of this request is open to a request with the option.
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    await ask()
    assert ledger_module.append_hop_entry(
        user_id=BOB, pin_key="pin", turn_index=0, messages=[FIRST], text="zq-theirs"
    )
    assert theirs(sent(await ask(later=True, is_side_request=True)))

    assert sent(await ask(later=True, is_side_request=True, own_rows_only=True)) == ""
    reply = await ask(later=True, own_rows_only=True)

    assert mine(sent(reply)) and not theirs(sent(reply) + saved())


@linked
async def test_a_side_request_with_the_option_sends_no_shared_block(db_session):
    await setup(db_session)
    await ask()
    before = saved()

    assert sent(await ask(later=True, is_side_request=True, own_rows_only=True)) == ""
    # It wrote nothing.
    assert saved() == before
    assert theirs(sent(await ask(later=True, is_side_request=True)))


async def test_a_side_request_with_the_option_sends_no_shared_block_of_a_parent(db_session):
    await setup(db_session)
    await ask()
    fork = {"pin": "fork", "parent_pin_key": "pin", "later": True, "is_side_request": True}

    assert sent(await ask(**fork, own_rows_only=True)) == ""
    assert theirs(sent(await ask(**fork)))


async def test_a_side_request_sends_a_saved_block_of_own_rows(db_session):
    await setup(db_session)
    first = await ask(own_rows_only=True)

    reply = await ask(later=True, is_side_request=True, own_rows_only=True)

    assert sent(reply) == sent(first) != ""


@linked
async def test_a_subagent_copies_no_shared_block_with_the_option(db_session):
    await setup(db_session, memorySubagentRecallMode="seed")
    await ask()

    child = await ask(pin="child", parent_pin_key="pin", agent_id="agent-x", own_rows_only=True)

    assert mine(sent(child)) and not theirs(sent(child))


async def test_a_shared_block_saved_meanwhile_is_not_sent_with_the_option(
    install_session, monkeypatch
):
    # The directive is in the block of a message only with the note outside the system zone.
    await setup(install_session, memoryMechanismNoteInSystem=False)
    await ask(query_text="")
    real = recall_injection.recall
    other: list[RecallServiceResponse] = []

    async def meanwhile(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(recall_injection, "recall", real)
        rows = await real(*args, **kwargs)
        other.append(await asyncio.create_task(ask()))
        return rows

    monkeypatch.setattr(recall_injection, "recall", meanwhile)
    reply = await ask(own_rows_only=True)

    assert theirs(sent(other[0]))
    assert mine(sent(reply)) and not theirs(sent(reply) + saved())


@linked
async def test_a_hop_of_an_own_rows_recall_reads_own_rows_only(db_session):
    await setup(db_session)
    pooled = await ask(pin="pooled")

    own = await ask(own_rows_only=True)

    assert own.loop is not None and pooled.loop is not None
    assert own.loop["user_id"] == BOB and "pool_project" not in own.loop
    rendered = (await hop(own)).rendered or ""
    assert mine(rendered) and not theirs(rendered)
    # The pool is open: a hop of a recall without the option reads the other member.
    assert theirs((await hop(pooled, pin=None)).rendered or "")


async def _build(carrier: Any, **options: Any) -> Any:
    built = await api.build_recalled_memory_deadlined(
        carrier,
        lambda: QUESTION,
        BOB,
        PROJECT,
        deadline_ms=0,
        messages=[FIRST],
        attribution_session_id="pin",
        **options,
    )
    await recall_injection.drain_pending_writes()
    assert built is not None
    return built


def _carrier() -> Any:
    return SimpleNamespace(state=SimpleNamespace(proxy_memory_enabled=True))


# A host can pass a truthy value. It counts in the search, as it does in the result.
@pytest.mark.parametrize("value", [True, 1])
async def test_an_in_process_host_gets_the_option(db_session, value):
    await setup(db_session)

    own = await _build(_carrier(), own_rows_only=value)

    assert mine(own.block) and not theirs(own.block)
    assert own.loop.user_id == BOB and own.loop.pool_project is None
    result = await api.execute_mcp_recall(
        user_id=BOB, query=QUESTION, project=PROJECT, own_rows_only=value
    )
    await recall_injection.drain_pending_writes()
    assert result["ownRowsOnly"] is True and not theirs(tool_text(result))


async def test_a_second_build_of_one_request_drops_the_option(db_session):
    await setup(db_session)
    carrier = _carrier()
    await _build(carrier, own_rows_only=True)

    pooled = await _build(carrier)

    assert theirs(pooled.block)
    assert pooled.loop.pool_project == PROJECT and pooled.loop.user_id == [BOB, ANN]


@linked
async def test_the_tool_reads_own_rows_only(db_session):
    await setup(db_session)

    own = await tool_recall(own_rows_only=True)
    pooled = await tool_recall()

    assert own["ownRowsOnly"] is True
    assert mine(tool_text(own)) and not theirs(tool_text(own))
    assert [item["shared"] for item in own["items"]] == [False]
    assert "ownRowsOnly" not in pooled and theirs(tool_text(pooled))


async def test_an_empty_or_blocked_tool_result_shows_the_option(db_session):
    await setup(db_session)

    empty = await tool_recall(query=" ", own_rows_only=True)
    assert empty["items"] == [] and empty["ownRowsOnly"] is True

    await knob_store.set_knobs({"memoryInjectionEnabled": True})
    await _switch_project_off()
    blocked = await tool_recall(own_rows_only=True)
    assert blocked["scopeBlocked"] is True and blocked["ownRowsOnly"] is True
    assert "ownRowsOnly" not in await tool_recall()


async def _switch_project_off() -> None:
    from memtrunk_memory.shared.principal import ProjectStateSnapshot
    from tests.project_pool_support import write_principal

    off = ProjectStateSnapshot(PROJECT, False, True, False, False, False)
    await write_principal(BOB, projects=(off,))


async def test_a_tool_result_at_the_time_limit_shows_the_option(db_session, monkeypatch):
    await setup(db_session)
    await knob_store.set_knobs({"memoryRecallMaxMs": 50})

    async def never(*_args: Any, **_kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(recall_injection, "recall", never)

    result = await tool_recall(own_rows_only=True)

    assert result["items"] == [] and result["ownRowsOnly"] is True


async def _mcp_recall(arguments: dict[str, Any]) -> dict[str, Any]:
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "memory_recall",
            "arguments": {"query": QUESTION, "project": PROJECT} | arguments,
        },
    }
    status, reply = await mcp_server.handle_payload(mcp_server.mcp_actor(BOB), "key-1", message)
    assert status == 200 and "result" in reply, reply
    await recall_injection.drain_pending_writes()
    return reply["result"]["structuredContent"]


async def test_a_tool_call_over_mcp_passes_the_option(db_session):
    await setup(db_session)

    own = await _mcp_recall({"own_rows_only": True})
    other = await _mcp_recall({"own_rows": True})

    assert own["ownRowsOnly"] is True and not theirs(tool_text(own))
    # The tool ignores an argument that it does not know.
    assert "ownRowsOnly" not in other and theirs(tool_text(other))


def test_the_tool_lists_the_option():
    (recall,) = [tool for tool in mcp.tool_definitions() if tool["name"] == "memory_recall"]

    assert recall["inputSchema"]["properties"]["own_rows_only"]["type"] == "boolean"


# Two builds of one request.


def _text(built: Any) -> str:
    return (built.block or "") + "".join(entry.text for entry in built.replay)


# Where the first build waits. Without a pin there is no ledger. With one, the first build must
# already hold its ledger context, or the second one finds the saved block of the first.
_HOLDS = {
    "no-ledger": (None, recall_injection, "_check_recall_gates_and_fork_replay"),
    "ledger": ("pin", erase_marks, "read"),
}


@pytest.mark.parametrize("own_first", [True, False], ids=["own_waits", "pooled_waits"])
@pytest.mark.parametrize("hold", _HOLDS)
async def test_two_builds_of_one_request_keep_their_own_option(
    install_session, monkeypatch, hold, own_first
):
    await setup(install_session)
    pin_key, module, name = _HOLDS[hold]
    real = getattr(module, name)
    gate = _Gate(monkeypatch, module, name)
    carrier, second = _carrier(), []

    async def run_second() -> None:
        monkeypatch.setattr(module, name, real)
        second.append(await _build(carrier, pin_key=pin_key, own_rows_only=not own_first))

    first = await gate.run(_build(carrier, pin_key=pin_key, own_rows_only=own_first), run_second)
    own, pooled = (first, second[0]) if own_first else (second[0], first)

    assert mine(_text(own)) and not theirs(_text(own))
    assert own.loop.user_id == BOB and own.loop.pool_project is None
    assert own.loop.seen_ids and not own.loop.seen_ids & await ids_of(ANN)
    assert theirs(_text(pooled))
    assert pooled.loop.user_id == [BOB, ANN] and pooled.loop.pool_project == PROJECT


async def test_only_a_pooled_build_shares_the_seen_ids_of_the_ledger(db_session):
    await setup(db_session)

    own = await _build(_carrier(), pin_key="own", own_rows_only=True)
    pooled = await _build(_carrier(), pin_key="pooled")

    # A hop of an in-process host records its ids by growing this set.
    assert pooled.loop.seen_ids is ledger_module.peek_ledger(user_id=BOB, pin_key="pooled").seen_ids
    stored = ledger_module.peek_ledger(user_id=BOB, pin_key="own").seen_ids
    assert own.loop.seen_ids == stored and own.loop.seen_ids is not stored


@pytest.mark.parametrize("request_over", [{}, {"pin_key": None}], ids=["ledger", "no-ledger"])
async def test_a_request_with_no_search_keeps_the_hop_of_its_own_rows(db_session, request_over):
    await setup(db_session)

    own = await ask(query_text="", own_rows_only=True, **request_over)
    pooled = await ask(pin="other", query_text="", **request_over)

    assert own.loop is not None and pooled.loop is not None
    assert own.loop["user_id"] == BOB and "pool_project" not in own.loop
    assert pooled.loop["user_id"] == [BOB, ANN]
    rendered = (await hop(own, pin=None)).rendered or ""
    assert mine(rendered) and not theirs(rendered)


# The database statements.

# The statements of one recall without the option, as recorded before the option existed. Each key
# names the verb and each table of one statement.
_STATEMENTS = {
    "INSERT memory_injection_event": 1,
    "INSERT memory_recall_stat": 4,
    "SELECT memory_concept": 1,
    "SELECT memory_fallback_summarizer": 1,
    "SELECT memory_principal": 1,
    "SELECT memory_principal memory_project_share memory_principal": 2,
    "SELECT memory_principal_org": 3,
    "SELECT memory_principal_project": 3,
    "SELECT memory_setting": 1,
    "SELECT project_memory_source": 1,
    "SELECT session_memory": 2,
    "SELECT session_memory session_memory": 1,
    "SELECT session_memory_chunk session_memory": 1,
    "SELECT session_memory_fts session_memory": 1,
    "SELECT session_memory_fts session_memory_fts": 1,
    "SELECT user_summarizer_config": 1,
    "UPDATE session_memory": 1,
}


@pytest.fixture
def statements(db_engine):
    seen: Counter[str] = Counter()

    def record(_conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        tables = re.findall(r'(?:FROM|JOIN|INTO|UPDATE)\s+"?([a-z_]+)', statement)
        seen[f"{statement.split()[0]} {' '.join(tables)}"] += 1

    event.listen(db_engine.sync_engine, "before_cursor_execute", record)
    yield seen
    event.remove(db_engine.sync_engine, "before_cursor_execute", record)


def _pool_reads(statements: Counter[str]) -> int:
    return sum(n for key, n in statements.items() if "memory_project_share" in key)


async def test_a_recall_without_the_option_runs_the_same_statements(db_session, statements):
    await setup(db_session)
    statements.clear()

    await ask()

    assert dict(sorted(statements.items())) == _STATEMENTS


async def test_an_own_rows_recall_reads_no_pool_row(db_session, statements):
    await setup(db_session)
    statements.clear()
    await ask(pin="pooled")
    assert _pool_reads(statements)
    statements.clear()

    await ask(own_rows_only=True)
    await ask(later=True, own_rows_only=True)
    await tool_recall(own_rows_only=True)

    assert statements and _pool_reads(statements) == 0
