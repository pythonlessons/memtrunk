"""Memory goes off during the mining stages and the report stages, so no further request leaves.

The paid report calls read the consent of their stage directly before they leave. The send gate
covers the other requests of those stages: the known-facts embedding and the plan of the write.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.ingestion import agent_report_facts as facts_stage
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion import subagent_turn_facts as turns_stage
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.repositories import session_memory
from tests import test_failed_digest_spend as spend_tests
from tests.erase_race_support import (
    AGENT,
    CONSENT,
    ERASED,
    PROJECT,
    TS,
    USER,
    Sessionmaker,
    add_row,
    during,
    seed_fact,
    seed_turns,
)
from tests.send_gate_support import (
    Embedders,
    add_person,
    after_off,
    cost,
    cut_short,
    derived,
    register_label_hook,
    serve_both,
    switch_memory,
)
from tests.test_failed_digest_spend import (
    FACT,
    PROCEDURE,
    SMALL_COST,
    VERDICT_REPLY,
    Server,
    _consent,
    _single_reply,
    answer,
    http_error,
    install,
    stored_candidate,
)

sm = spend_tests.sm  # The database of each case.


async def _digests(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, server: Server
) -> list[dict[str, Any]]:
    install(monkeypatch, server, "facts", "procedures", "adjudicator")
    await add_person(sm, monkeypatch)
    await add_row(sm, content="An earlier digest of the memory service.")
    return await session_memory.get_unconsumed_digests(sm)


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
async def test_the_fact_stage_sends_no_truncation_retry_with_memory_off(sm, monkeypatch, off):
    cut = cut_short(FACT, SMALL_COST)
    server = Server(
        facts=[after_off(sm, cut) if off else cut, answer(FACT, SMALL_COST)],
        adjudicator=[VERDICT_REPLY],
    )
    digests = await _digests(sm, monkeypatch, server)
    retry: set[int] = set()

    await consolidation.consolidate_episodic_to_semantic(sm, digests, retry=retry)

    if not off:
        assert server.calls == ["facts", "facts"]
        return
    assert server.calls == ["facts"]
    assert retry == {digests[0]["id"]}
    assert await cost(sm) == pytest.approx(SMALL_COST)
    assert await derived(sm) == ["summary"]


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
async def test_the_procedure_stage_sends_no_failover_request_with_memory_off(sm, monkeypatch, off):
    failed = http_error(500)
    # The server answers each system prompt that it does not know as a digest request.
    server = Server(
        digest=[after_off(sm, failed) if off else failed, answer(PROCEDURE, SMALL_COST)]
    )
    digests = await _digests(sm, monkeypatch, server)
    serve_both(monkeypatch, "procedures")
    retry: set[int] = set()

    await consolidation.consolidate_to_procedural(sm, digests, retry=retry)

    if not off:
        assert len(server.calls) == 2
        return
    assert len(server.calls) == 1
    assert retry == {digests[0]["id"]}
    assert await derived(sm) == ["summary"]


async def _eligible() -> bool:
    return True


async def _report_facts(sm: Sessionmaker, _turns: list[int]) -> str:
    job = facts_stage.ReportFactsJob(
        user_id=USER,
        project=PROJECT,
        session_id=ERASED,
        report_id=4242,
        content="The subagent split the memory database from the other database.",
        ts=TS,
        subject_key="subject",
        consent=CONSENT,
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )
    return await facts_stage.extract_report_facts(
        sm, job, summarizer=_single_reply(), eligible=_eligible, limiter=RateLimiter()
    )


def _turn_job(turn_ids: list[int]) -> turns_stage.TurnFactsJob:
    return turns_stage.TurnFactsJob(
        user_id=USER,
        project=PROJECT,
        session_id=ERASED,
        agent_id=AGENT,
        report_id=4242,
        turn_ids=turn_ids,
        ts=TS,
        consent=CONSENT,
        model="claude-haiku-4-5",
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )


async def _turn_facts(sm: Sessionmaker, turn_ids: list[int]) -> str:
    return await turns_stage.run_subagent_turn_facts(
        sm,
        _turn_job(turn_ids),
        summarizer=_single_reply(),
        eligible=_eligible,
        limiter=RateLimiter(),
    )


STAGES = {"report_facts": (facts_stage, _report_facts), "turn_facts": (turns_stage, _turn_facts)}


async def _report_stage(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, stage: Any) -> list[int]:
    """A report stage with consent, for a person with memory on. Return the ids of its turns."""
    install(monkeypatch, Server(adjudicator=[VERDICT_REPLY]), "adjudicator")
    await add_person(sm, monkeypatch)
    turn_ids = await seed_turns(sm, role="assistant")
    monkeypatch.setattr(facts_stage, "agent_report_facts_enabled", lambda: True)
    for name, value in (
        ("subagent_turn_facts_mode", "on"),
        ("subagent_turn_facts_user_ids", [USER]),
        ("subagent_turn_facts_on_share_pct", 100),
        ("subagent_turn_facts_spend_share_pct", 20),
    ):
        monkeypatch.setattr(turns_stage, name, lambda value=value: value)
    _consent(monkeypatch, stage, "commit")
    return turn_ids


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
@pytest.mark.parametrize("name", STAGES)
async def test_a_report_plan_sends_no_adjudicator_request_with_memory_off(
    sm, monkeypatch, name: str, off: bool
):
    stage, run = STAGES[name]
    turn_ids = await _report_stage(sm, monkeypatch, stage)
    await stored_candidate(sm, monkeypatch)
    server = Server(adjudicator=[VERDICT_REPLY])
    install(monkeypatch, server, "adjudicator")
    embedders = Embedders(monkeypatch)

    async def on_claims(_texts: list[str]) -> int:
        if off:
            await switch_memory(sm, on=False)
        return 200

    embedders.on_request = on_claims

    status = await run(sm, turn_ids)

    assert [texts for _url, texts in embedders.requests] == [[FACT]]
    if not off:
        assert (status, server.calls) == ("written", ["adjudicator"])
        return
    assert (status, server.calls) == ("ineligible", [])
    assert await derived(sm) == ["fact"]


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
@pytest.mark.parametrize("name", STAGES)
async def test_a_report_stage_embeds_no_known_facts_query_with_memory_off(
    sm, monkeypatch, name: str, off: bool
):
    stage, run = STAGES[name]
    turn_ids = await _report_stage(sm, monkeypatch, stage)
    await seed_fact(sm, "The memory database has its own schema history.")
    embedders = Embedders(monkeypatch)
    if off:
        await switch_memory(sm, on=False)

    status = await run(sm, turn_ids)

    if not off:
        # The known-facts query and then the claims of the plan.
        assert len(embedders.requests) == 2
        return
    assert (status, embedders.requests) == ("ineligible", [])


def _off_before_the_apply(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, stage: Any) -> None:
    async def turn_off() -> None:
        await switch_memory(sm, on=False)

    during(monkeypatch, stage, "apply_ingest_plan", turn_off, before=True)


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
@pytest.mark.parametrize("name", STAGES)
async def test_a_report_write_sends_no_label_request_with_memory_off(
    sm, monkeypatch, name: str, off: bool
):
    stage, run = STAGES[name]
    turn_ids = await _report_stage(sm, monkeypatch, stage)
    await stored_candidate(sm, monkeypatch)
    server = Server(adjudicator=[VERDICT_REPLY], digest=[answer("labelled", SMALL_COST)])
    install(monkeypatch, server, "adjudicator")
    register_label_hook(monkeypatch)
    if off:
        _off_before_the_apply(sm, monkeypatch, stage)

    status = await run(sm, turn_ids)

    # The server counts the unknown system prompt of the hook as a digest.
    if not off:
        assert (status, server.calls) == ("written", ["adjudicator", "digest"])
        assert await derived(sm) == ["fact", "fact"]
        return
    assert (status, server.calls) == ("ineligible", ["adjudicator"])
    assert await derived(sm) == ["fact"]
    charged = await cost(sm)
    # The one attempt of the fence is used, so a later run pays for no second report call.
    await switch_memory(sm, on=True)
    assert await run(sm, turn_ids) == "already_settled"
    assert (server.calls, await cost(sm)) == (["adjudicator"], charged)


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
async def test_the_fact_stage_write_sends_no_label_request_with_memory_off(sm, monkeypatch, off):
    server = Server(
        facts=[answer(FACT, SMALL_COST)],
        adjudicator=[VERDICT_REPLY],
        digest=[answer("labelled", SMALL_COST)],
    )
    digests = await _digests(sm, monkeypatch, server)
    await stored_candidate(sm, monkeypatch)
    register_label_hook(monkeypatch)
    if off:
        _off_before_the_apply(sm, monkeypatch, consolidation)
    retry: set[int] = set()

    await consolidation.consolidate_episodic_to_semantic(sm, digests, retry=retry)

    if not off:
        assert server.calls == ["facts", "adjudicator", "digest"]
        assert await derived(sm) == ["fact", "fact", "summary"]
        return
    assert server.calls == ["facts", "adjudicator"]
    assert retry == {digests[0]["id"]}
    assert await derived(sm) == ["fact", "summary"]


async def test_a_window_reads_the_consent_after_the_limiter_wait(sm, monkeypatch):
    turn_ids = await _report_stage(sm, monkeypatch, turns_stage)
    monkeypatch.setattr(turns_stage, "first_windows", lambda rows: [rows[:1], rows[1:]])
    consent = [True]
    waits: list[int] = []
    model = _single_reply()

    class Waits(RateLimiter):
        async def acquire(self) -> None:
            waits.append(len(waits))
            # The consent goes during the wait for the second window.
            consent[0] = len(waits) < 2

    async def eligible() -> bool:
        return consent[0]

    status = await turns_stage.run_subagent_turn_facts(
        sm, _turn_job(turn_ids), summarizer=model, eligible=eligible, limiter=Waits()
    )

    assert (status, len(waits)) == ("ineligible", 2)
    assert model.complete_single_attempt.await_count == 1
