"""An erase of a user reaches the rows that the content settings add to a saved block.

The settings add agent reports, raw turns of a full summarizer setup and a section of typed rules.
Each test stores real rows, runs real recalls and hops with the ledger on and then runs an erase.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from sqlalchemy import delete

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import loop_reading, recall_injection
from memtrunk_memory.repositories import summarizer_config
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.memory_service_wire import HopServiceRequest, RecallServiceResponse
from memtrunk_memory.shared.models import MemoryPrincipal, SessionMemory
from memtrunk_memory.shared.platform.clock import iso_after_seconds, now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.agent_recall_support import add, set_scores
from tests.erase_gate_support import erase_and_check
from tests.test_ledger_erase_forms import (
    BYSTANDER,
    ERASED,
    ERASES,
    FIRST,
    LATER,
    READER,
    _ask,
    _Gate,
    _held,
    _saved_text,
    _setup,
    _text,
)
from tests.test_recall_loop_scope import (  # noqa: F401
    OTHER_PROJECT,
    PROJECT,
    QUESTION,
    _found,
    _recall,
    _row,
    _seed,
    providers,
)

ALL_ERASED = {"bee", "rep", "rule", "hoprow", "hoprep"}
_RULES = "Project rules in force"
_CANDIDATE = {
    "keySource": "raw",
    "provider": "anthropic",
    "model": "m",
    "maxTokens": 256,
    "apiKey": "",
}
_KNOBS = dict(
    memoryAgentReportedRecallEnabled=True,
    memoryRecallRawTurnsEnabled=True,
    memoryRenderDirectiveRulesEnabled=True,
    memoryRenderCurrencyEnabled=True,
    memoryInblockDedupThreshold=0.0,
    memorySessionVote=False,
    memoryTemporalKBoost=0,
)


async def _report(marker: str, user: str, session: str, project: str = PROJECT) -> int:
    return await add(
        f"{QUESTION} note zq-{marker}",
        tier="agent_reported",
        user=user,
        project=project,
        session=session,
        ts=iso_after_seconds(-60),
    )


def _rule(marker: str) -> dict[str, Any]:
    row = _row(marker, user_id=ERASED, session_id="s-b")
    return row | {"tier": "semantic", "role": "fact", "knowledgeType": "constraint"}


async def _prepare(db: Any, **knobs: Any) -> None:
    """ERASED has a raw turn, a typed rule and an agent report. Each user has a full summarizer
    setup, so only the raw-turns setting keeps a raw turn."""
    await _setup(db, **(_KNOBS | knobs))
    for user in (ERASED, READER, BYSTANDER):
        for task in ("digest", "facts", "adjudicator", "synthesis"):
            await summarizer_config.upsert_chain(db, user, task, [_CANDIDATE])
    await db.commit()
    await _seed(db, _rule("rule"))
    await _report("rep", ERASED, "s-b")


async def _request(user: str, pin: str, **over: Any) -> RecallServiceResponse:
    fields: dict[str, Any] = dict(
        user_id=user,
        project=PROJECT,
        pin_key=pin,
        session_id=pin,
        attribution_session_id=pin,
        query_text="",
        messages=LATER,
    )
    return await _recall(**(fields | over))


async def _tool_turn(user: str, pin: str, **over: Any) -> str:
    """A later turn with no query. It runs no eager recall, so it sends only saved text."""
    return _text(await _request(user, pin, **over))


async def _service_hop(
    reply: RecallServiceResponse, *, messages: list[dict[str, Any]] | None = None
) -> str:
    """One hop over the loop context of *reply*, saved in its ledger, as a gateway runs it."""
    assert reply.loop is not None and reply.loop["ledger"] is not None
    sent = messages or [FIRST]
    ledger = reply.loop["ledger"] | {
        "turn_hash": ledger_module.canonical_turn_hash(sent[0]),
        "anchor_hash": ledger_module.canonical_turn_hash(sent[0]),
        "messages_len": len(sent),
    }
    fields = {key: val for key, val in reply.loop.items() if key in HopServiceRequest.__slots__}
    request = HopServiceRequest.from_wire_dict(fields | {"query": QUESTION, "ledger": ledger})
    return (await loop_reading.execute_service_hop(request)).rendered or ""


def _all_saved() -> str:
    return "".join(e.text for led in ledger_module._ledgers.values() for e in led.entries)


async def _live_sessions(db: Any) -> None:
    """ERASED, READER and BYSTANDER each hold a block and a hop. READER also has a child that
    copied its ledger and a child that ran its own recall."""
    await _report("cee-rep", BYSTANDER, "s-c", OTHER_PROJECT)
    mine = await _ask(ERASED, "mine")
    pooled = await _ask(READER, "pooled")
    theirs = await _ask(BYSTANDER, "theirs", project=OTHER_PROJECT)
    await _seed(db, _row("hoprow", user_id=ERASED, session_id="s-b"))
    await _report("hoprep", ERASED, "s-b")
    await _report("cee-hop", BYSTANDER, "s-c", OTHER_PROJECT)
    for reply in (mine, pooled, theirs):
        assert await _service_hop(reply)

    await knob_store.set_knobs({"memorySubagentRecallMode": "seed"})
    await _request(
        READER,
        "pooled:copy",
        session_id="pooled",
        parent_pin_key="pooled",
        agent_id="copy",
        messages=[FIRST],
    )
    await knob_store.set_knobs({"memorySubagentRecallMode": "own"})
    await _request(
        READER,
        "namespace:pooled",
        session_id="pooled",
        agent_id="own",
        messages=[FIRST],
        query_text=QUESTION,
    )


@pytest.mark.parametrize("form", ERASES)
async def test_an_erase_reaches_each_row_that_the_settings_add(db_session, form):
    await _prepare(db_session)
    await _live_sessions(db_session)

    mine = ledger_module.peek_ledger(user_id=ERASED, pin_key="mine")
    assert mine is not None and len(mine.entries) == 2
    block, hop = (entry.text for entry in mine.entries)
    assert _found(block, ALL_ERASED) == {"bee", "rep", "rule"}
    assert "zq-rule" in block.split(_RULES)[1].split("\n\n")[0] and "(most recent)" in block
    assert _found(hop, ALL_ERASED) == {"hoprow", "hoprep"}
    for pin in ("pooled", "pooled:copy"):
        # A report of ERASED never enters the block of a pool member.
        assert _found(_saved_text(READER, pin), ALL_ERASED) == {"bee", "rule", "hoprow"}
    assert _found(_saved_text(READER, "pooled:own"), ALL_ERASED) == {"bee", "rule", "hoprow"}
    theirs = _saved_text(BYSTANDER, "theirs")
    assert _found(theirs, {"cee", "cee-rep", "cee-hop"}) == {"cee", "cee-rep", "cee-hop"}
    assert len(_held()) == 5

    await ERASES[form]()

    assert _held() == {(BYSTANDER, "theirs")}
    assert _found(_all_saved(), ALL_ERASED) == set()
    assert _saved_text(BYSTANDER, "theirs") == theirs
    for user, pin in ((ERASED, "mine"), (READER, "pooled"), (READER, "pooled:copy")):
        assert _found(await _tool_turn(user, pin), ALL_ERASED) == set()
    assert _found(await _tool_turn(READER, "pooled:own"), ALL_ERASED) == set()
    assert _found(_all_saved(), ALL_ERASED) == set()


async def _recall_call(runner: str) -> str:
    return _text(await _ask(runner, "p"))


async def _mcp_call(runner: str) -> str:
    result = await recall_injection.execute_mcp_recall(
        user_id=runner, query=QUESTION, project=PROJECT
    )
    await recall_injection.drain_pending_writes()
    return result["formatted"] + "".join(item["content"] for item in result["items"])


class _ReportSearchGate(_Gate):
    """Stops the lexical search of the agent reports, after its real body."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reached, self.release = asyncio.Event(), asyncio.Event()
        real = recall_mod.lexical_search

        async def gated(*args: Any, **kwargs: Any) -> Any:
            hits = await real(*args, **kwargs)
            if kwargs.get("tiers") == ["agent_reported"]:
                self.reached.set()
                await self.release.wait()
            return hits

        monkeypatch.setattr(recall_mod, "lexical_search", gated)


_STAGES = {
    "recall": (_recall_call, lambda patch: _Gate(patch, recall_injection, "recall")),
    "report-search": (_recall_call, _ReportSearchGate),
    "mcp": (_mcp_call, lambda patch: _Gate(patch, recall_injection, "recall")),
}


_OWN = SessionMemory.userId == ERASED
_IN_PROJECT = (_OWN, SessionMemory.project == PROJECT)
_IN_SESSION = (*_IN_PROJECT, SessionMemory.sessionId == "s-b")
_MIRROR = MemoryPrincipal.userId == ERASED
# What each form removes. A principal delete and the loss of an organization keep the memory rows.
_GONE = {
    "erase_sessions": _IN_SESSION,
    "delete_project": _IN_PROJECT,
    "admin_purge": (_OWN,),
    "facade_purge": (_OWN,),
    "principal_delete": (_MIRROR,),
    "principal_prune": (_MIRROR,),
    "organization_loss": (_MIRROR, MemoryPrincipal.orgId.is_not(None)),
    "remove_session_memory": _IN_SESSION,
    "session_memory_delete_by_project": _IN_PROJECT,
    "session_memory_delete_null_project": (_OWN, SessionMemory.project.is_(None)),
}


async def _checked_erase(form: str) -> None:
    if form == "session_memory_delete_null_project":
        async with get_memory_sessionmaker()() as db:
            await _seed(db, _row("no-project", user_id=ERASED, project=None))
    await erase_and_check(ERASES[form], *_GONE[form])


def _visible(runner: str) -> set[str]:
    return {"bee", "rep", "rule"} if runner == ERASED else {"bee", "rule"}


@pytest.mark.parametrize("form", ERASES)
@pytest.mark.parametrize("stage", _STAGES)
@pytest.mark.parametrize("runner", [ERASED, READER], ids=["own", "teammate"])
async def test_an_erase_during_a_recall_sends_and_saves_nothing(
    install_session, monkeypatch, form, stage, runner
):
    await _prepare(install_session)
    call, make_gate = _STAGES[stage]
    assert _found(await call(runner), ALL_ERASED) == _visible(runner)
    ledger_module.reset_for_testing()
    gate = make_gate(monkeypatch)

    sent = await gate.run(call(runner), lambda: _checked_erase(form))

    assert _found(sent, ALL_ERASED) == set()
    assert _found(_all_saved(), ALL_ERASED) == set()


@pytest.mark.parametrize("form", ERASES)
@pytest.mark.parametrize("runner", [ERASED, READER], ids=["own", "teammate"])
async def test_an_erase_during_a_hop_sends_and_saves_nothing(
    install_session, monkeypatch, form, runner
):
    await _prepare(install_session)
    reply = await _ask(runner, "p")
    await _seed(install_session, _row("hoprow", user_id=ERASED, session_id="s-b"))
    await _report("hoprep", ERASED, "s-b")
    expected = {"hoprow", "hoprep"} if runner == ERASED else {"hoprow"}
    assert _found(await _service_hop(reply), ALL_ERASED) == expected
    gate = _Gate(monkeypatch, loop_reading, "recall")

    sent = await gate.run(_service_hop(reply), lambda: _checked_erase(form))

    assert sent == ""
    assert _found(_all_saved(), ALL_ERASED) == set()


@pytest.mark.parametrize("weight", [1.0, 0.5], ids=["label", "label-and-weight"])
async def test_a_labelled_report_counts_for_its_owner_only(db_session, weight):
    await _prepare(db_session, memoryAgentReportedRecallWeight=weight)
    await db_session.execute(delete(SessionMemory).where(SessionMemory.userId == ERASED))
    await db_session.commit()
    await _report("own-rep", READER, "s-a")
    await _seed(db_session, _row("own-turn", user_id=READER, session_id="s-a"))

    reply = await _ask(READER, "p")

    assert reply.loop is not None and ERASED in reply.loop["user_id"]
    assert "agent-reported (subagent: explorer)" in _saved_text(READER, "p")
    assert ledger_module.peek_ledger(user_id=READER, pin_key="p").owners == {READER}


@pytest.mark.parametrize("first", ["own", "erased"])
async def test_a_row_that_the_cap_cuts_does_not_count(db_session, monkeypatch, first):
    await _prepare(db_session, memoryInjectionMaxRows=1)
    await _report("own-rep", READER, "s-a")
    top = "own-rep" if first == "own" else "bee"
    set_scores(monkeypatch, {f"{QUESTION} note zq-{top}": 5.0})
    await _ask(READER, "p")
    assert _found(_saved_text(READER, "p"), ALL_ERASED | {"own-rep"}) == {top}

    await ERASES["delete_project"]()

    assert _held() == ({(READER, "p")} if first == "own" else set())


async def test_a_hop_in_the_process_saves_the_owners_of_its_rows(db_session):
    await _prepare(db_session)
    await _ask(READER, "p")
    await _report("own-rep", READER, "s-a")
    sources = loop_reading.RowSources()
    rendered = await loop_reading.run_hop(
        get_memory_sessionmaker(),
        user_id=[READER, ERASED],
        query=QUESTION,
        project=PROJECT,
        now=now_iso(),
        seen_ids=set(),
        cross_project=False,
        share_authorized_projects={READER: [PROJECT], ERASED: [PROJECT]},
        agent_reports=True,
        sources=sources,
        pool_project=PROJECT,
    )
    assert rendered is not None and "zq-own-rep" in rendered and "zq-rep" not in rendered
    assert ledger_module.append_hop_entry(
        user_id=READER,
        pin_key="hop-only",
        turn_index=0,
        messages=[FIRST],
        text=loop_reading.wrap_hop_block(rendered),
        sources=sources,
    )

    await ERASES["delete_project"]()

    assert _held() == set()


async def _replace_rows_of_erased(db: Any, *rows: dict[str, Any]) -> None:
    await db.execute(delete(SessionMemory).where(SessionMemory.userId == ERASED))
    await db.commit()
    if rows:
        await _seed(db, *rows)


_LONE_ROWS = {
    "typed-rule": lambda: _rule("alone"),
    "raw-turn": lambda: _row("alone", user_id=ERASED, session_id="s-b"),
}


@pytest.mark.parametrize("kind", _LONE_ROWS)
async def test_the_only_row_of_a_teammate_names_its_owner(db_session, kind):
    await _prepare(db_session)
    await _replace_rows_of_erased(db_session, _LONE_ROWS[kind]())
    await _ask(READER, "p")
    assert _found(_saved_text(READER, "p"), ALL_ERASED | {"alone", "aye"}) == {"alone"}

    await ERASES["delete_project"]()

    assert _held() == set()


async def test_the_only_hop_row_of_a_teammate_names_its_owner(db_session):
    await _prepare(db_session)
    await _replace_rows_of_erased(db_session)
    await _seed(db_session, _row("mine", user_id=READER, session_id="s-a"))
    reply = await _ask(READER, "p")
    assert _found(_saved_text(READER, "p"), ALL_ERASED | {"mine"}) == {"mine"}
    await _seed(db_session, _row("alone", user_id=ERASED, session_id="s-b"))
    assert _found(await _service_hop(reply), {"alone", "mine"}) == {"alone"}

    await ERASES["delete_project"]()

    assert _held() == set()


async def test_the_only_report_of_a_user_names_its_owner(db_session):
    """The ledger key names this user too, so the owner list is checked here directly."""
    await _prepare(db_session)
    await _replace_rows_of_erased(db_session)
    await _report("alone", ERASED, "s-b")
    await _ask(ERASED, "p")
    assert _found(_saved_text(ERASED, "p"), ALL_ERASED | {"alone"}) == {"alone"}
    assert ledger_module.peek_ledger(user_id=ERASED, pin_key="p").owners == {ERASED}

    await ERASES["delete_project"]()

    assert _held() == set()
