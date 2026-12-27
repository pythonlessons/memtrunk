"""The report stages and the duplicate sweep store and prompt no secret.

The method is that of ``test_derived_row_scrub.py``: the real entry point over a fake transport,
then every column, each embedded text and each prompt.
"""

# A test names an imported fixture as its argument.
# ruff: noqa: F811

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest

from memtrunk_memory.ingestion import agent_report, dedup_sweep, summarizer
from memtrunk_memory.ingestion import agent_report_facts as report_facts
from memtrunk_memory.ingestion import subagent_turn_facts as turn_facts
from memtrunk_memory.ingestion import subagent_turn_windows as turn_windows
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.repositories.session_memory import AgentRunKey
from memtrunk_memory.shared import extensions, knob_store
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.text_scrub import REDACTED
from tests.capture_support import capture_turn
from tests.derived_scrub_support import (
    AKIA,
    ALL_FORMS,
    ASIA,
    KV_FORM,
    SENTENCES,
    SHORT_FORM,
    ReplyModel,
    _always,
    _assert_no_column_leaks,
    _by_role,
    _digest,
    _drop,
    _leaked,
    _seed_old_fact,
    _xml,
    adjudicated,  # noqa: F401
    embedded,  # noqa: F401
    sm,  # noqa: F401
)
from tests.erase_race_support import (
    ERASED,
    PROJECT,
    TS,
    USER,
    Sessionmaker,
    add_row,
)


async def _seed_report_run(sm: Sessionmaker) -> AgentRunKey:
    """The working rows of one finished subagent run, with their capture turns."""
    text = "The subagent traced the deploy path of the billing service. " * 8
    async with sm() as session, session.begin():
        turn = capture_turn(
            userId=USER,
            sessionId=ERASED,
            project=PROJECT,
            ts=TS,
            role="assistant",
            content=text,
            agentId="agent-1",
            sessionKind="subagent",
        )
        session.add(turn)
        await session.flush()
        session.add(
            SessionMemory(
                userId=USER,
                sessionContentId=turn.id,
                sessionId=ERASED,
                project=PROJECT,
                ts=TS,
                role="assistant",
                tier="working",
                content=text,
                agentId="agent-1",
                sessionKind="subagent",
                consolidatedAt=TS,
                enrichedAt=TS,
            )
        )
    return AgentRunKey(ERASED, "agent-1", PROJECT, TS, TS, 1)


async def _run_report(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, reply: str) -> list[str]:
    """The worker step of one run. Return the prompts that the report model got."""
    run = await _seed_report_run(sm)
    consent = "2019-01-01T00:00:00.000Z"
    cfg = {"id": "candidate-1"}
    prompts: list[str] = []

    async def reply_once(_self: Any, _system: str, prompt: str, **_: Any) -> str:
        prompts.append(prompt)
        return reply

    monkeypatch.setattr(summarizer.ApiSummarizer, "complete_single_attempt", reply_once)
    monkeypatch.setattr(agent_report, "_gates", lambda: True)
    monkeypatch.setattr(agent_report.repository, "enrollment", AsyncMock(return_value=consent))
    monkeypatch.setattr(
        agent_report.summarizer_config, "get_chain_raw", AsyncMock(return_value=[cfg])
    )
    candidate = agent_report._Candidate(
        cfg, "claude-haiku-4-5", "anthropic", "", "", {"input": 1.0, "output": 1.0}
    )
    assert (
        await agent_report._process(
            sm,
            user_id=USER,
            run=run,
            candidate=candidate,
            idle_before="2021-01-01T00:00:00.000Z",
            now=datetime(2021, 1, 1, tzinfo=UTC),
            limiter=RateLimiter(),
        )
        == agent_report.PAID
    )
    return prompts


def _report(title: str, summary: str, *decisions: str) -> str:
    items = "".join(f"<decision>{text}</decision>" for text in decisions)
    return (
        f"<report><title>{title}</title><summary>{summary}</summary>"
        f"<decisions>{items}</decisions></report>"
    )


async def test_the_agent_report_holds_no_secret(sm, monkeypatch, embedded) -> None:
    reply = _report(f"Deploy with {SHORT_FORM}", " ".join(SENTENCES[:4]), *SENTENCES[4:])

    assert await _run_report(sm, monkeypatch, reply)

    (stored,) = (await _by_role(sm))["agent_reported"]
    assert stored.count(REDACTED) >= len(SENTENCES)
    assert _leaked(embedded) == []
    await _assert_no_column_leaks(sm)


async def test_an_agent_report_that_is_only_a_secret_is_not_stored(sm, monkeypatch) -> None:
    assert await _run_report(sm, monkeypatch, _report(AKIA, ASIA))

    assert "agent_reported" not in await _by_role(sm)


async def test_the_report_facts_stage_holds_no_secret(
    sm, monkeypatch, embedded, adjudicated
) -> None:
    monkeypatch.setattr(report_facts, "agent_report_facts_enabled", lambda: True)
    consent = AsyncMock(return_value="c")
    monkeypatch.setattr(report_facts.report_repository, "enrollment", consent)
    monkeypatch.setattr(report_facts, "require_sources", AsyncMock())
    model = ReplyModel(
        _xml(
            _digest(
                facts=SENTENCES, procedures=[f"Repeat this step for a release. {ALL_FORMS[:200]}"]
            )
        )
    )
    job = report_facts.ReportFactsJob(
        user_id=USER,
        project=PROJECT,
        session_id=ERASED,
        report_id=1,
        content="The subagent traced the deploy path of the billing service.",
        ts=TS,
        subject_key="subject-1",
        consent="c",
        pricing={"input": 1.0, "output": 1.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )

    status = await report_facts.extract_report_facts(
        sm, job, summarizer=model, eligible=_always, limiter=RateLimiter()
    )

    assert status == "written"
    assert any(REDACTED in text for text in (await _by_role(sm))["fact"])
    assert _leaked([*embedded, *adjudicated, *model.prompts]) == []
    await _assert_no_column_leaks(sm)


async def _run_turn_facts(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, turns: Sequence[str], reply: str
) -> tuple[list[int], list[str]]:
    """The turn facts stage on the ``on`` arm. Return the turn ids and the prompts."""
    monkeypatch.setattr(
        knob_store,
        "knob_snapshot",
        lambda: {
            "memorySubagentTurnFactsMode": "on",
            "memorySubagentTurnFactsUserIds": [USER],
            "memorySubagentTurnFactsSpendSharePct": 100,
            "memorySubagentTurnFactsOnSharePct": 100,
        },
    )
    consent = AsyncMock(return_value="c")
    monkeypatch.setattr(turn_facts.report_repository, "enrollment", consent)
    monkeypatch.setattr(turn_facts, "require_sources", AsyncMock())
    ids = [await add_row(sm, role="assistant", tier="working", content=text) for text in turns]
    model = ReplyModel(reply)
    job = turn_facts.TurnFactsJob(
        user_id=USER,
        project=PROJECT,
        session_id=ERASED,
        agent_id="agent-1",
        report_id=1,
        turn_ids=ids,
        ts=TS,
        consent="c",
        model="claude-haiku-4-5",
        pricing={"input": 1.0, "output": 1.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )
    status = await turn_facts.run_subagent_turn_facts(
        sm, job, summarizer=model, eligible=_always, limiter=RateLimiter()
    )
    assert status == "written"
    return ids, model.prompts


async def test_the_turn_facts_stage_holds_no_secret(sm, monkeypatch, embedded, adjudicated) -> None:
    reply = _xml(_digest(facts=SENTENCES, procedures=["Run the deploy with this. " + KV_FORM]))

    ids, prompts = await _run_turn_facts(sm, monkeypatch, SENTENCES, reply)

    assert "billing service" in "".join(prompts)
    assert _leaked([*prompts, *embedded, *adjudicated]) == []
    await _drop(sm, *ids)
    await _assert_no_column_leaks(sm)


async def test_the_cut_of_a_long_turn_leaves_no_part_of_a_secret(sm, monkeypatch) -> None:
    turn = "x" * (turn_facts.MAX_TURN_CHARS - 10) + " " + AKIA
    reply = _xml(_digest(facts=["The importer worker reads the archive bucket each night."]))

    _ids, prompts = await _run_turn_facts(sm, monkeypatch, [turn], reply)

    assert AKIA[:8] not in "".join(prompts)


def test_the_scrub_of_a_long_turn_reads_a_bounded_start(monkeypatch) -> None:
    read: list[int] = []
    real = turn_windows.scrub_for_storage
    monkeypatch.setattr(
        turn_windows, "scrub_for_storage", lambda text: read.append(len(text)) or real(text)
    )
    content = "The importer reads the bucket. " * 40_000

    (turn,) = turn_facts.assistant_text_turns([{"role": "assistant", "content": content}])

    assert read == [turn_facts.MAX_TURN_CHARS + turn_windows._SCRUB_MARGIN]
    assert turn["content"] == content[: turn_facts.MAX_TURN_CHARS]


def test_a_secret_at_the_end_of_the_bounded_read_does_not_move_into_the_turn() -> None:
    # Many long secrets shorten the text, so the end of the read moves in front of the cut.
    filler = f"TOKEN={'aB3' * 80} " + "plain words " * 10
    read = turn_facts.MAX_TURN_CHARS + turn_windows._SCRUB_MARGIN
    head = (filler * (read // len(filler)))[: read - 20]
    content = head[: head.rindex(" ") + 1].ljust(read - 10, ".") + " " + AKIA + " tail"

    (turn,) = turn_facts.assistant_text_turns([{"role": "assistant", "content": content}])

    assert REDACTED in turn["content"]
    assert AKIA[:8] not in turn["content"]


async def test_the_sweep_prompt_and_its_labels_hold_no_secret_of_an_old_row(
    sm, monkeypatch, adjudicated
) -> None:
    claims: list[str] = []

    async def keep_labels(_session: Any, batch: Any) -> None:
        claims.extend(claim.text for claim in batch.claims)

    hooks = [extensions.MemoryExtension(dedup_labels=keep_labels)]
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    for name in ("Maria", "Priya"):
        claim = f"The primary on call engineer for the payments team is {name}"
        await _seed_old_fact(sm, claim, f"{claim}. {ALL_FORMS}")
    monkeypatch.setattr(extensions, "_registered", hooks)
    adjudicated.clear()

    await dedup_sweep.run_dedup_sweep(sm, user_id=USER, project=PROJECT, dry_run=True)

    assert adjudicated and claims
    assert _leaked([*adjudicated, *claims]) == []
