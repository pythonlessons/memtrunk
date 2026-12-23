"""A saved block replays an agent report only while the consent of that report lasts.

Authentication is on in most tests, because the mirrored principal then holds the consent.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import loop_reading, recall_injection
from memtrunk_memory.injection.ledger_erase import RowSources
from memtrunk_memory.repositories import principals
from memtrunk_memory.shared.memory_service_wire import (
    HopServiceRequest,
    RecallServiceRequest,
    RecallServiceResponse,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot
from tests.agent_recall_support import DAY, OWNER, PROJECT, QUERY, set_scores
from tests.settings_support import enable_auth
from tests.test_agent_recall_isolation import _found, _principal, _report, _set, _turn

_CONSENT = DAY.format(1)
ORG = "org-1"
FIRST = {"role": "user", "content": QUERY}
LATER = [FIRST, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
CHILD_FIRST = {"role": "user", "content": f"{QUERY} task"}


@pytest.fixture(autouse=True)
async def knobs(recall_env: pytest.MonkeyPatch):
    enable_auth(recall_env)
    set_scores(recall_env, {})
    ledger_module.reset_for_testing()
    await _set(
        memoryInjectionEnabled=True,
        memoryLoopReadingEnabled=True,
        memoryMechanismNoteInSystem=True,
        memoryLedgerEnabled=True,
        memoryCrossProject=False,
        memoryProjectSharingEnabled=False,
        memorySubagentRecallMode="seed",
        memoryMaxPerSession=0,
        memorySessionVote=False,
        memoryTemporalKBoost=0,
        memoryInblockDedupThreshold=0.0,
        memoryAbstainEnabled=False,
        memoryRecallDeadlineMs=0,
        memoryAgentReportedRecallEnabled=True,
    )
    yield
    recall_injection._reset_state()
    ledger_module.reset_for_testing()


async def _ask(pin: str = "s", **over: Any) -> RecallServiceResponse:
    fields: dict[str, Any] = dict(
        user_id=OWNER,
        project=PROJECT,
        query_text=QUERY,
        pin_key=pin,
        session_id="s",
        attribution_session_id="s",
        messages=[FIRST],
    )
    reply = await recall_injection.execute_service_recall(RecallServiceRequest(**(fields | over)))
    await recall_injection.drain_pending_writes()
    return reply


def _sent(reply: RecallServiceResponse) -> str:
    return (reply.block or "") + "".join(entry["text"] for entry in reply.replay)


def _ledger(pin: str = "s") -> Any:
    return ledger_module.peek_ledger(user_id=OWNER, pin_key=pin)


def _saved(pin: str = "s") -> list[str]:
    ledger = _ledger(pin)
    return [] if ledger is None else _found("".join(entry.text for entry in ledger.entries))


async def _next(pin: str = "s", **over: Any) -> RecallServiceResponse:
    """The next user turn of the same session."""
    return await _ask(pin, **({"messages": LATER} | over))


async def _side(pin: str = "s", **over: Any) -> RecallServiceResponse:
    return await _next(pin, is_side_request=True, **over)


async def _seeded_child(**over: Any) -> RecallServiceResponse:
    fields = dict(agent_id="kid", parent_pin_key="s", messages=[CHILD_FIRST]) | over
    return await _ask("s:kid", **fields)


async def _start() -> None:
    """A consenting user with a saved block that holds a report and a turn."""
    await _principal()
    await _report("report")
    await _turn("turn")
    assert _found(_sent(await _ask())) == ["report", "turn"]
    assert _saved() == ["report", "turn"] and _ledger().agent_starts == {_CONSENT}


async def _no_consent() -> None:
    await _principal(agentMemoryOptInAt=None)


async def _self_off() -> None:
    await _principal(memorySelf={"agent": {"state": "off", "at": DAY.format(3)}})


async def _grant_off() -> None:
    await _principal(memoryGrants={"agent": {"state": "off", "at": DAY.format(3)}})


async def _consents_again() -> None:
    await _principal(agentMemoryOptInAt=None)
    await _principal(agentMemoryOptInAt=DAY.format(3))


async def _setting_off() -> None:
    await _set(memoryAgentReportedRecallEnabled=False)


_CLOSES: dict[str, Callable[[], Awaitable[None]]] = {
    "no-consent": _no_consent,
    "self-off": _self_off,
    "grant-off": _grant_off,
    "consents-again": _consents_again,
    "setting-off": _setting_off,
}


@pytest.fixture(params=[*_CLOSES, "read-error"])
def close(request, monkeypatch) -> Callable[[], Awaitable[None]]:
    if request.param != "read-error":
        return _CLOSES[request.param]

    def failing(*args: Any) -> None:
        raise RuntimeError("unreadable consent")

    async def break_reads() -> None:
        monkeypatch.setattr(principals, "agent_report_window", failing)

    return break_reads


async def test_the_next_request_drops_the_block_and_recalls_again(close) -> None:
    await _start()
    await close()

    reply = await _next()

    assert _found(_sent(reply)) == ["turn"]
    assert _saved() == ["turn"] and _ledger().agent_starts == set()


async def test_a_later_turn_with_no_query_replays_nothing(close) -> None:
    await _start()
    await close()

    reply = await _next(query_text="")

    assert _sent(reply) == ""
    assert _ledger() is None


async def test_a_side_request_replays_nothing_and_writes_nothing(close) -> None:
    await _start()
    held = _ledger()
    before = list(held.entries)
    await close()

    own = await _side()
    fork = await _side("fork", parent_pin_key="s")

    assert (_sent(own), _sent(fork)) == ("", "")
    assert _ledger() is held and held.entries == before and _ledger("fork") is None


@pytest.mark.parametrize("query", ["", QUERY], ids=["tool-turn", "prompt"])
async def test_a_child_does_not_seed_from_such_a_parent(close, query) -> None:
    await _start()
    await close()

    reply = await _seeded_child(query_text=query)

    assert _found(_sent(reply)) == ([] if not query else ["turn"])
    assert _saved("s:kid") == ([] if not query else ["turn"])


@pytest.mark.parametrize("side", [False, True], ids=["normal", "side"])
async def test_a_child_that_copied_a_report_does_not_replay_it(close, side) -> None:
    await _start()
    assert _found(_sent(await _seeded_child(query_text=""))) == ["report", "turn"]
    await close()

    later = [CHILD_FIRST, *LATER[1:]]
    reply = await _seeded_child(messages=later, query_text="", is_side_request=side)

    assert _sent(reply) == ""


@pytest.mark.parametrize("side", [False, True], ids=["normal", "side"])
async def test_the_own_block_of_a_child_follows_the_same_rule(close, side) -> None:
    await _principal()
    await _report("report")
    await _turn("turn")
    await _set(memorySubagentRecallMode="own")
    child = dict(agent_id="kid", messages=[CHILD_FIRST])
    assert _found(_sent(await _ask("s:kid", **child))) == ["report", "turn"]
    await close()

    later = child | {"messages": [CHILD_FIRST, *LATER[1:]]}
    reply = await _ask("s:kid", **later, query_text="", is_side_request=side)

    assert _sent(reply) == ""


async def test_an_organization_default_that_goes_off_drops_the_block() -> None:
    async def org(state: str) -> None:
        defaults = {"agent": {"state": state, "at": DAY.format(1)}}
        async with get_memory_sessionmaker()() as session:
            await principals.upsert_org(session, OrgSnapshot(ORG, True, True, defaults))
            await session.commit()

    await org("on")
    await _principal(orgId=ORG, agentMemoryOptInAt=None)
    await _report("report")
    await _turn("turn")
    assert _found(_sent(await _ask())) == ["report", "turn"]
    assert _found(_sent(await _side())) == ["report", "turn"]
    await org("off")

    assert _sent(await _side()) == ""
    assert _found(_sent(await _next())) == ["turn"]


@pytest.mark.parametrize("auth", [True, False], ids=["auth", "local"])
async def test_a_consent_that_stays_replays_the_same_bytes(monkeypatch, auth) -> None:
    enable_auth(monkeypatch, auth)
    await _principal()
    await _report("report")
    await _turn("turn")
    await _ask()
    first = await _next(query_text="")
    assert _found(_sent(first)) == ["report", "turn"]

    again = await _next(query_text=QUERY)
    side = await _side()
    child = await _seeded_child(query_text="")

    assert again.replay == first.replay and side.replay == first.replay
    assert _found(_sent(child)) == ["report", "turn"]
    assert _ledger("s:kid").agent_starts == _ledger().agent_starts


async def test_the_setting_off_drops_the_block_in_local_mode(monkeypatch) -> None:
    enable_auth(monkeypatch, False)
    await _report("report")
    await _turn("turn")
    assert _found(_sent(await _ask())) == ["report", "turn"]
    await _setting_off()

    assert _sent(await _side()) == ""
    assert _found(_sent(await _next())) == ["turn"]


async def test_a_session_with_no_report_keeps_its_block(close) -> None:
    await _principal()
    await _turn("turn")
    await _ask()
    held = _ledger()
    first = await _next(query_text="")
    await close()

    later = await _next()

    assert _ledger() is held and later.replay == first.replay
    assert (await _side()).replay == first.replay
    assert (await _seeded_child(query_text="")).replay != []


async def test_a_principal_read_error_sends_nothing(monkeypatch) -> None:
    await _start()

    async def failing(*args: Any) -> None:
        raise RuntimeError("unreadable principal")

    with monkeypatch.context() as broken:
        broken.setattr(principals, "get_principal", failing)
        for reply in (await _next(), await _side(), await _seeded_child(query_text="")):
            assert _sent(reply) == ""

    assert _found(_sent(await _next())) == ["report", "turn"]


async def test_a_report_that_the_block_does_not_show_is_not_recorded(monkeypatch) -> None:
    await _set(memoryInjectionMaxRows=1)
    await _principal()
    await _report("report")
    await _turn("turn")
    set_scores(monkeypatch, {f"{QUERY} zq-turn": 5.0})
    assert _found(_sent(await _ask())) == ["turn"]
    held = _ledger()
    await _no_consent()

    await _next(query_text="")

    assert _ledger() is held and held.agent_starts == set()


async def test_a_withdrawal_during_a_recall_is_not_replayed(monkeypatch) -> None:
    await _principal()
    await _report("report")
    await _turn("turn")
    reached, release = asyncio.Event(), asyncio.Event()
    real = recall_injection.recall

    async def gated(*args: Any, **kwargs: Any) -> Any:
        rows = await real(*args, **kwargs)
        reached.set()
        await release.wait()
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(recall_injection, "recall", gated)
        running = asyncio.ensure_future(_ask())
        await asyncio.wait_for(reached.wait(), 30)
        await _no_consent()
        release.set()
        await running
    assert _saved() == ["report", "turn"]

    assert _sent(await _side()) == ""
    assert _found(_sent(await _next())) == ["turn"]


async def test_a_report_that_an_older_request_saves_meanwhile_is_not_replayed(
    monkeypatch,
) -> None:
    await _principal(agentMemoryOptInAt=None)
    await _turn("turn")
    await _ask()
    reached, release = asyncio.Event(), asyncio.Event()
    real = recall_injection._recall_scope

    async def gated(*args: Any, **kwargs: Any) -> Any:
        scope = await real(*args, **kwargs)
        reached.set()
        await release.wait()
        return scope

    monkeypatch.setattr(recall_injection, "_recall_scope", gated)
    running = asyncio.ensure_future(_next(query_text=""))
    await asyncio.wait_for(reached.wait(), 30)
    assert ledger_module.append_hop_entry(
        user_id=OWNER,
        pin_key="s",
        turn_index=0,
        messages=LATER,
        text="zq-late",
        sources=RowSources((OWNER,), 0, (_CONSENT,)),
    )
    release.set()

    assert "zq-late" not in _sent(await running)
    assert _ledger() is None


def _hop_request(reply: RecallServiceResponse) -> HopServiceRequest:
    assert reply.loop is not None
    ledger = reply.loop["ledger"] | {
        "turn_hash": ledger_module.canonical_turn_hash(FIRST),
        "anchor_hash": ledger_module.canonical_turn_hash(FIRST),
        "messages_len": 1,
    }
    fields = {key: val for key, val in reply.loop.items() if key in HopServiceRequest.__slots__}
    return HopServiceRequest.from_wire_dict(
        fields | {"query": QUERY, "seen_ids": [], "ledger": ledger}
    )


async def _run_hop(**over: Any) -> str:
    fields: dict[str, Any] = dict(
        user_id=OWNER,
        query=QUERY,
        project=PROJECT,
        now=None,
        seen_ids=set(),
        agent_reports=True,
    )
    return await loop_reading.run_hop(get_memory_sessionmaker(), **(fields | over)) or ""


async def _service_hop(reply: RecallServiceResponse) -> None:
    hop = await loop_reading.execute_service_hop(_hop_request(reply))
    assert "report" in _found(hop.rendered)


async def _library_hop(reply: RecallServiceResponse) -> None:
    sources = RowSources()
    rendered = await _run_hop(sources=sources)
    assert "report" in _found(rendered) and sources.agent_starts == (_CONSENT,)
    assert ledger_module.append_hop_entry(
        user_id=OWNER,
        pin_key="s",
        turn_index=0,
        messages=[FIRST],
        text=loop_reading.wrap_hop_block(rendered),
        sources=sources,
    )


@pytest.mark.parametrize("hop", [_service_hop, _library_hop], ids=["service", "library"])
async def test_a_report_from_a_hop_is_not_replayed(close, hop) -> None:
    await _principal()
    await _turn("turn")
    reply = await _ask()
    assert _ledger().agent_starts == set()
    await _report("report")
    await hop(reply)
    assert "report" in _saved() and _ledger().agent_starts == {_CONSENT}
    await close()

    assert _sent(await _side()) == ""
    assert "report" not in _found(_sent(await _next()))
    assert "report" not in _saved()


async def test_a_hop_without_sources_shows_no_report() -> None:
    await _principal()
    await _report("report")
    await _turn("turn")

    assert _found(await _run_hop()) == ["turn"]
    assert _found(await _run_hop(sources=RowSources())) == ["report", "turn"]


@pytest.mark.parametrize("cut", [False, True], ids=["shown", "cut"])
async def test_a_hop_records_a_report_only_when_its_text_shows_one(monkeypatch, cut) -> None:
    await _principal()
    report = "report " + "long " * (2000 if cut else 1)
    await _report(report)
    await _turn("turn")
    set_scores(monkeypatch, {f"{QUERY} zq-turn": 5.0})
    sources = RowSources()

    rendered = await _run_hop(sources=sources)

    assert _found(rendered) == (["turn"] if cut else ["report", "turn"])
    assert sources.agent_starts == (() if cut else (_CONSENT,))


async def test_a_turn_that_quotes_the_label_is_not_a_report() -> None:
    await _principal()
    await _turn("turn] agent-reported (subagent): quoted")
    sources = RowSources()

    assert "agent-reported (subagent): quoted" in await _run_hop(sources=sources)
    assert sources.agent_starts == ()


@pytest.mark.parametrize("enabled", [True, False], ids=["reports-on", "reports-off"])
@pytest.mark.parametrize("sources", [None, RowSources()], ids=["none", "not-filled"])
async def test_a_hop_save_without_filled_sources_is_refused_only_while_reports_are_on(
    enabled, sources
) -> None:
    await _principal()
    await _turn("turn")
    await _ask()
    await _report("report")
    rendered = await _run_hop(sources=RowSources())
    assert "report" in _found(rendered)
    await _set(memoryAgentReportedRecallEnabled=enabled)

    saved = ledger_module.append_hop_entry(
        user_id=OWNER,
        pin_key="s",
        turn_index=0,
        messages=[FIRST],
        text=loop_reading.wrap_hop_block(rendered),
        sources=sources,
    )

    assert saved is not enabled
    assert ("report" in _saved()) is not enabled


async def test_a_child_that_does_not_seed_evicts_no_other_session(monkeypatch) -> None:
    await _start()
    monkeypatch.setattr(ledger_module, "_MAX_LEDGERS", 2)
    other = ledger_module.ensure_ledger(user_id="other", pin_key="o")
    await _no_consent()

    await _seeded_child(query_text="")

    assert ledger_module.peek_ledger(user_id="other", pin_key="o") is other
    assert _ledger() is not None and _ledger("s:kid") is None
