"""``subagent-turn-facts backfill``: the plan, the approval hash, the skips, the stops and the spend.

The stage is a stub in most tests, so the tests see only what the command decides and what it hands
to the stage. A few tests run the real stage with a stub summarizer. No test opens a network
connection or makes a model call.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.exc import OperationalError

from memtrunk_memory import __main__ as cli
from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import subagent_turn_facts_backfill as backfill
from memtrunk_memory.ingestion.summarizer import reset_summarizer_for_testing
from memtrunk_memory.repositories import agent_report as report_repository
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared import gateway_policy, knob_store, runtime_config
from memtrunk_memory.shared.models import (
    MemoryAgentReport,
    MemoryAttemptFence,
    SessionMemory,
    SubagentTurnFactRun,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

USER = "owner"
PROJECT = "/w/acme"
CONSENT = "2026-10-01T00:00:00.000Z"
TS = "2026-10-02T00:00:00.000Z"
CANDIDATE = SimpleNamespace(
    cfg={"id": "c1"},
    model="claude-haiku-4-5",
    provider="anthropic",
    base="http://relay.test",
    key="candidate-key",
    pricing={"input": 3.0, "output": 15.0},
)
REAL_STAGE = backfill.run_subagent_turn_facts
REPLY = (
    "<digest><title>Subagent notes</title><summary>The run produced durable notes.</summary>"
    '<fact type="architecture" confidence="0.8">The memory service keeps its own database so that '
    "its schema history stays separate.</fact></digest>"
)


class Stage:
    """The stage as a stub: it records each call, and it writes the run row of a mined run."""

    def __init__(self) -> None:
        self.calls: list[SimpleNamespace] = []
        self.outcomes: dict[int, str] = {}
        self.default = "written"

    async def __call__(self, sm, job, *, summarizer, eligible, limiter):
        self.calls.append(SimpleNamespace(job=job, eligible=eligible, limiter=limiter))
        status = self.outcomes.get(job.report_id, self.default)
        if status in ("written", "no_items"):
            await _store(_ledger(job.user_id, job.report_id, status="ok", cost=0.01))
        return status

    @property
    def reports(self) -> list[int]:
        return [call.job.report_id for call in self.calls]


def _set_knobs(mode: Any = "shadow", ids: Sequence[str] = (USER,), spend: int = 20) -> None:
    knob_store._cache = {
        "memorySubagentTurnFactsMode": mode,
        "memorySubagentTurnFactsUserIds": list(ids),
        "memorySubagentTurnFactsSpendSharePct": spend,
        "memorySubagentTurnFactsOnSharePct": 100,
    }
    knob_store._normalized_cache = None


@pytest.fixture(autouse=True)
def worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    reset_summarizer_for_testing()
    _set_knobs()
    stage = Stage()
    monkeypatch.setattr(backfill, "_gates", lambda: True)
    monkeypatch.setattr(backfill, "_resolve_candidate", AsyncMock(return_value=CANDIDATE))
    monkeypatch.setattr(backfill, "effective_daily_digest_cap_usd", lambda: 100.0)
    monkeypatch.setattr(backfill, "run_subagent_turn_facts", stage)
    monkeypatch.setattr(backfill, "ApiSummarizer", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(report_repository, "enrollment", AsyncMock(return_value=CONSENT))

    async def chain(*_, **__):
        return [CANDIDATE.cfg]

    monkeypatch.setattr(backfill.summarizer_config, "get_chain_raw", chain)
    yield stage
    knob_store._cache = None
    knob_store._normalized_cache = None
    gateway_policy.reset_for_testing()
    reset_models_for_testing()
    reset_summarizer_for_testing()
    reset_settings_caches()


def _ledger(user: str, report_id: int, *, mode: str = "shadow", status: str = "ok", cost=0.01):
    return SubagentTurnFactRun(
        userId=user,
        reportId=report_id,
        mode=mode,
        arm=mode,
        status=status,
        costUsd=cost,
        createdAt=TS,
    )


async def _store(*rows: Any) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()
        return [row.id for row in rows]


async def _run(
    user: str = USER,
    *,
    project: str | None = PROJECT,
    turns: int = 2,
    origin: str = "agent",
    session_id: str = "s1",
    agent: str = "agent-1",
    source_ids: list[int] | None = None,
) -> int:
    """Store the turns, the agent report row and its attribution row. Return the report id."""
    async with get_memory_sessionmaker()() as session:
        rows = [
            SessionMemory(
                userId=user,
                ts=TS,
                role="assistant",
                tier="working",
                content=f"Assistant turn {index} about the memory service.",
                enrichedAt=TS,
                originClass=origin,
                sessionKind="subagent",
            )
            for index in range(turns)
        ]
        session.add_all(rows)
        await session.flush()
        report = SessionMemory(
            userId=user,
            ts=TS,
            role="agent_reported",
            tier="agent_reported",
            content="Report text of the run.",
            enrichedAt=TS,
            project=project,
            sessionId=session_id,
            originClass="agent",
            sessionKind="subagent",
            sourceIds=[row.id for row in rows] if source_ids is None else source_ids,
        )
        session.add(report)
        await session.flush()
        session.add(
            MemoryAgentReport(
                userId=user,
                memoryId=report.id,
                sessionId=session_id,
                project=project or "",
                agentId=agent,
                selectionVersion="v",
                promptVersion="v",
                resolvedProvider="anthropic",
                resolvedModel="m",
                candidateId="c1",
                consentAt=CONSENT,
                attemptFenceId=report.id,
                createdAt=TS,
            )
        )
        await session.commit()
        return report.id


async def _count(model: Any) -> int:
    async with get_memory_sessionmaker()() as session:
        return await session.scalar(select(func.count()).select_from(model)) or 0


def _hash(output: str) -> str:
    return re.search(r"backfill_hash=(\w+)", output).group(1)


async def _dry(capsys, users=None, max_runs=None) -> tuple[str, str]:
    await backfill.run_backfill(
        get_memory_sessionmaker(), users=users, max_runs=max_runs, approve=None
    )
    output = capsys.readouterr().out
    return output, _hash(output)


async def _apply(capsys, users=None, max_runs=None) -> str:
    _, plan_hash = await _dry(capsys, users, max_runs)
    await backfill.run_backfill(
        get_memory_sessionmaker(), users=users, max_runs=max_runs, approve=plan_hash
    )
    return capsys.readouterr().out


def _summary(output: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=(\S+)", output.rstrip().splitlines()[-1]))


async def test_the_dry_run_prints_counts_the_estimate_and_the_hash_and_changes_nothing(
    db_engine, capsys, worker, monkeypatch
):
    await _run()
    await _run()
    monkeypatch.setattr(backfill, "ApiSummarizer", AsyncMock(side_effect=AssertionError))
    before = [await _count(SessionMemory), await _count(MemoryAttemptFence)]
    output, plan_hash = await _dry(capsys)
    assert (
        f"{USER} reports=2 with_ledger=0 eligible=2 estimated_usd=0.0096 basis=pilot skipped[]"
        in output
    )
    assert (
        "mode=shadow users=1 eligible=2 estimated_usd=0.0096 daily_share_usd_per_user=20.0000"
        in output
    )
    assert len(plan_hash) == 64
    assert output.rstrip().endswith("which spends real money")
    assert worker.calls == []
    assert [await _count(SessionMemory), await _count(MemoryAttemptFence)] == before
    assert await _count(SubagentTurnFactRun) == 0
    assert "Assistant turn" not in output and "Report text" not in output


async def test_the_estimate_is_the_pilot_cost_until_twenty_paid_run_rows_exist(db_engine, capsys):
    await _run()
    await _store(*(_ledger(USER, 900 + i, cost=0.5) for i in range(19)))
    assert "estimated_usd=0.0048 basis=pilot" in (await _dry(capsys))[0]
    await _store(_ledger(USER, 999, cost=0.5))
    assert "estimated_usd=0.5000 basis=ledger" in (await _dry(capsys))[0]


async def test_a_ledger_row_of_another_mode_or_user_does_not_count(db_engine, capsys):
    await _run()
    await _store(_ledger(USER, 900), _ledger("other", 1))
    assert "with_ledger=0 eligible=1" in (await _dry(capsys))[0]


async def _set_sources(report_id: int, ids: list[int]) -> None:
    async with get_memory_sessionmaker()() as session:
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == report_id).values(sourceIds=ids)
        )
        await session.commit()


async def _source_ids(report_id: int) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        return list(
            await session.scalar(
                select(SessionMemory.sourceIds).where(SessionMemory.id == report_id)
            )
        )


@pytest.mark.parametrize(
    "change",
    [
        "mode",
        "cap",
        "share",
        "added_report",
        "run_became_a_skip",
        "skip_reason",
        "run_set",
        "estimate",
        "max_runs",
        "users_filter",
    ],
)
async def test_every_input_of_the_plan_changes_the_approval_hash(
    db_engine, capsys, worker, monkeypatch, change
):
    """Each change leaves the plan otherwise alike, so the hash must carry that input alone."""
    both = [USER, "second"]
    _set_knobs(ids=both)
    first = await _run(turns=1)
    second = await _run(source_ids=[])
    await _run("second")
    old_users, old_max = (both, None) if change == "users_filter" else (None, None)
    old_max = 10 if change == "max_runs" else old_max
    _, old_hash = await _dry(capsys, old_users, old_max)
    assert (await _dry(capsys, old_users, old_max))[1] == old_hash
    new_users, new_max = (None, old_max) if change == "users_filter" else (old_users, old_max)
    new_max = 11 if change == "max_runs" else new_max
    match change:
        case "mode":
            _set_knobs(mode="on", ids=both)
        case "cap":
            monkeypatch.setattr(backfill, "effective_daily_digest_cap_usd", lambda: 50.0)
        case "share":
            _set_knobs(ids=both, spend=30)
        case "added_report":
            await _run()
        case "run_became_a_skip":
            await _set_sources(first, [])
        case "skip_reason":
            (untrusted,) = await _store(
                SessionMemory(
                    userId=USER,
                    ts=TS,
                    role="assistant",
                    tier="working",
                    content="x",
                    enrichedAt=TS,
                    originClass="untrusted",
                )
            )
            await _set_sources(second, [untrusted])
        case "run_set":
            moved = await _source_ids(first)
            await _set_sources(first, [])
            await _set_sources(second, moved)
        case "estimate":
            await _store(*(_ledger(USER, 900 + i, cost=0.5) for i in range(20)))
    with pytest.raises(backfill.BackfillError, match="does not equal the live plan hash"):
        await backfill.run_backfill(
            get_memory_sessionmaker(), users=new_users, max_runs=new_max, approve=old_hash
        )
    assert worker.calls == []


async def test_a_wrong_hash_changes_nothing_and_calls_nothing(db_engine, capsys, worker):
    await _run()
    with pytest.raises(backfill.BackfillError, match="does not equal the live plan hash"):
        await backfill.run_backfill(
            get_memory_sessionmaker(), users=None, max_runs=None, approve="wrong"
        )
    assert worker.calls == [] and await _count(SubagentTurnFactRun) == 0


async def test_an_approved_plan_mines_each_run_and_ends_with_the_counts(db_engine, capsys, worker):
    first, second = await _run(), await _run()
    output = await _apply(capsys)
    assert worker.reports == [first, second]
    assert _summary(output) == {
        "mined": "2",
        "failed": "0",
        "skipped": "0",
        "spent_estimate_usd": "0.0096",
    }
    assert f"{USER} {first} written" in output
    assert "Assistant turn" not in output and CANDIDATE.key not in output
    job = worker.calls[0].job
    assert (job.user_id, job.project, job.session_id, job.agent_id) == (
        USER,
        PROJECT,
        "s1",
        "agent-1",
    )
    assert (job.report_id, job.consent, job.model, job.pricing) == (
        first,
        CONSENT,
        CANDIDATE.model,
        CANDIDATE.pricing,
    )
    assert (job.ts, job.cap, job.source_origins) == (TS, 100.0, frozenset({"agent"}))
    assert len(job.turn_ids) == 2


async def test_a_second_apply_mines_nothing_for_runs_with_a_run_row(db_engine, capsys, worker):
    await _run()
    await _run()
    await _apply(capsys)
    assert len(worker.calls) == 2
    output = await _apply(capsys)
    assert len(worker.calls) == 2
    assert "with_ledger=2 eligible=0" in output
    assert _summary(output)["mined"] == "0"


@pytest.mark.parametrize(
    "reason",
    [
        "no_project",
        "gates_closed",
        "no_consent",
        "no_candidate",
        "no_cap",
        "no_source_turns",
        "untrusted_source",
    ],
)
async def test_a_run_that_fails_a_check_is_skipped_with_its_reason(
    db_engine, capsys, worker, monkeypatch, reason
):
    await _run(
        project=None if reason == "no_project" else PROJECT,
        origin="untrusted" if reason == "untrusted_source" else "agent",
        source_ids=[] if reason == "no_source_turns" else None,
    )
    match reason:
        case "gates_closed":
            monkeypatch.setattr(backfill, "_gates", lambda: False)
        case "no_consent":
            monkeypatch.setattr(report_repository, "enrollment", AsyncMock(return_value=None))
        case "no_candidate":
            monkeypatch.setattr(backfill, "_resolve_candidate", AsyncMock(return_value=None))
        case "no_cap":
            monkeypatch.setattr(backfill, "effective_daily_digest_cap_usd", lambda: 0.0)
    output = await _apply(capsys)
    assert f"eligible=0 estimated_usd=0.0000 basis=pilot skipped[{reason}=1]" in output
    assert worker.calls == [] and _summary(output)["mined"] == "0"


async def test_a_run_whose_source_turns_are_gone_is_skipped(db_engine, capsys, worker):
    await _run(source_ids=[987_654])
    assert "skipped[no_source_turns=1]" in (await _dry(capsys))[0]


async def test_the_plan_covers_only_the_users_on_the_allowlist(db_engine, capsys, worker):
    _set_knobs(ids=[USER, "second"])
    await _run(USER)
    await _run("second")
    await _run("outsider")
    output, _ = await _dry(capsys)
    assert f"{USER} reports=1" in output and "second reports=1" in output
    assert "outsider" not in output and "users=2" in output


async def test_user_id_narrows_the_plan_and_never_widens_it(db_engine, capsys, worker):
    _set_knobs(ids=[USER, "second"])
    await _run(USER)
    await _run("second")
    await _run("outsider")
    narrow, _ = await _dry(capsys, ["second"])
    assert "second reports=1" in narrow and f"{USER} reports" not in narrow
    outside, _ = await _dry(capsys, ["outsider"])
    assert "users=0 eligible=0" in outside and "outsider" not in outside
    await _apply(capsys, ["outsider"])
    assert worker.calls == []


async def test_with_the_mode_off_the_plan_is_empty_and_an_apply_is_refused(
    db_engine, capsys, worker
):
    await _run()
    _set_knobs(mode="off")
    output, plan_hash = await _dry(capsys)
    assert "users=0 eligible=0" in output and "Mode is off" in output
    with pytest.raises(backfill.BackfillError, match="is off"):
        await backfill.run_backfill(
            get_memory_sessionmaker(), users=None, max_runs=None, approve=plan_hash
        )
    assert worker.calls == []


async def test_max_runs_limits_the_plan_the_hash_and_the_calls(db_engine, capsys, worker):
    ids = [await _run() for _ in range(4)]
    _, full_hash = await _dry(capsys)
    output, capped_hash = await _dry(capsys, max_runs=3)
    assert "eligible=3 estimated_usd=0.0144" in output and capped_hash != full_hash
    assert _summary(await _apply(capsys, max_runs=3))["mined"] == "3"
    assert worker.reports == ids[:3]


async def test_max_runs_spreads_over_the_users_in_order(db_engine, capsys, worker):
    _set_knobs(ids=["a", "b"])
    a = [await _run("a") for _ in range(2)]
    b = [await _run("b") for _ in range(2)]
    await _apply(capsys, max_runs=3)
    assert worker.reports == [*a, b[0]]


@pytest.mark.parametrize("stop", ["over_budget", "no_spend_share", "not_allowed"])
async def test_a_refused_spend_stops_that_user_and_not_the_others(db_engine, capsys, worker, stop):
    _set_knobs(ids=["a", "b"])
    a = [await _run("a") for _ in range(3)]
    b = [await _run("b") for _ in range(2)]
    worker.outcomes[a[0]] = stop
    output = await _apply(capsys)
    assert worker.reports == [a[0], *b]
    assert f"stop user=a reason={stop}" in output
    assert _summary(output) == {
        "mined": "2",
        "failed": "0",
        "skipped": "3",
        "spent_estimate_usd": "0.0096",
    }


async def test_three_failed_runs_in_a_row_stop_all_work(db_engine, capsys, worker):
    ids = [await _run() for _ in range(6)]
    worker.outcomes = {ids[0]: "written", ids[1]: "failed", ids[2]: "unknown", ids[3]: "failed"}
    output = await _apply(capsys)
    assert worker.reports == ids[:4]
    assert "stop run reason=3 failures in a row" in output
    assert _summary(output)["failed"] == "3"


async def test_a_mined_run_resets_the_count_of_failures_in_a_row(db_engine, capsys, worker):
    ids = [await _run() for _ in range(6)]
    worker.outcomes = {ids[0]: "failed", ids[1]: "failed", ids[3]: "failed", ids[4]: "failed"}
    output = await _apply(capsys)
    assert worker.reports == ids and "stop run" not in output
    assert _summary(output)["failed"] == "4"


async def test_an_error_of_the_stage_counts_as_a_failure_and_shows_no_message(
    db_engine, capsys, monkeypatch
):
    ids = [await _run() for _ in range(2)]

    async def boom(*_, **__):
        raise RuntimeError("secret text of the model")

    monkeypatch.setattr(backfill, "run_subagent_turn_facts", boom)
    output = await _apply(capsys)
    assert f"{USER} {ids[0]} error:RuntimeError" in output and "secret text" not in output
    assert _summary(output)["failed"] == "2"


async def test_the_stage_is_off_stops_all_work(db_engine, capsys, worker):
    ids = [await _run() for _ in range(2)]
    worker.outcomes[ids[0]] = "off"
    output = await _apply(capsys)
    assert worker.reports == ids[:1] and "stop run reason=the stage is off" in output


async def test_every_other_status_counts_as_skipped_and_ends_no_work(db_engine, capsys, worker):
    ids = [await _run() for _ in range(3)]
    worker.outcomes = {ids[0]: "ineligible", ids[1]: "in_flight", ids[2]: "already_settled"}
    output = await _apply(capsys)
    assert worker.reports == ids
    assert _summary(output)["skipped"] == "3" and _summary(output)["failed"] == "0"


async def test_all_calls_share_one_limiter_of_five_requests_a_minute(db_engine, capsys, worker):
    for _ in range(3):
        await _run()
    await _apply(capsys)
    limiters = {id(call.limiter) for call in worker.calls}
    assert len(limiters) == 1
    assert worker.calls[0].limiter.min_interval_seconds == pytest.approx(12.0)


async def test_the_summarizer_comes_from_the_candidate(db_engine, capsys, worker, monkeypatch):
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(
        backfill, "ApiSummarizer", lambda **kw: built.append(kw) or SimpleNamespace()
    )
    await _run()
    await _apply(capsys)
    assert built == [
        {
            "base_url": CANDIDATE.base,
            "api_key": CANDIDATE.key,
            "model": CANDIDATE.model,
            "protocol": CANDIDATE.provider,
        }
    ]


async def test_a_consent_withdrawn_after_the_plan_skips_the_run_before_the_call(
    db_engine, capsys, worker, monkeypatch
):
    await _run()
    plan = await backfill.make_plan(get_memory_sessionmaker())
    assert len(plan.entries[0].runs) == 1
    monkeypatch.setattr(report_repository, "enrollment", AsyncMock(return_value=None))
    totals = await backfill._mine(get_memory_sessionmaker(), plan)
    assert (totals.mined, totals.skipped, worker.calls) == (0, 1, [])


async def test_the_check_before_each_call_repeats_the_gates_the_summarizer_and_the_consent(
    db_engine, capsys, worker, monkeypatch
):
    await _run()
    await _apply(capsys)
    eligible = worker.calls[0].eligible
    assert await eligible() is True
    monkeypatch.setattr(backfill, "_gates", lambda: False)
    assert await eligible() is False
    monkeypatch.setattr(backfill, "_gates", lambda: True)
    monkeypatch.setattr(report_repository, "enrollment", AsyncMock(return_value="2026-11-01"))
    assert await eligible() is False
    monkeypatch.setattr(report_repository, "enrollment", AsyncMock(return_value=CONSENT))
    assert await eligible() is True

    async def other_chain(*_, **__):
        return [{"id": "c2"}]

    monkeypatch.setattr(backfill.summarizer_config, "get_chain_raw", other_chain)
    assert await eligible() is False

    async def no_chain(*_, **__):
        return []

    monkeypatch.setattr(backfill.summarizer_config, "get_chain_raw", no_chain)
    assert await eligible() is False


async def test_a_run_is_read_in_id_windows(db_engine, capsys, worker, monkeypatch):
    monkeypatch.setattr(backfill, "_REPORT_PAGE", 2)
    ids = [await _run() for _ in range(5)]
    output, _ = await _dry(capsys)
    assert "reports=5 with_ledger=0 eligible=5" in output
    await _apply(capsys)
    assert worker.reports == ids


async def test_the_real_stage_mines_a_run_once_and_a_second_apply_finds_nothing(
    db_engine, capsys, monkeypatch
):
    monkeypatch.setattr(backfill, "run_subagent_turn_facts", REAL_STAGE)
    complete = AsyncMock(return_value=REPLY)
    monkeypatch.setattr(
        backfill, "ApiSummarizer", lambda **kw: SimpleNamespace(complete_single_attempt=complete)
    )
    await _run()
    output = await _apply(capsys)
    assert _summary(output)["mined"] == "1" and complete.await_count == 1
    assert await _count(SubagentTurnFactRun) == 1
    async with get_memory_sessionmaker()() as session:
        derived = (
            await session.scalars(
                select(SessionMemory).where(SessionMemory.tier.in_(("semantic", "procedural")))
            )
        ).all()
    assert derived and all(row.isLatest is False for row in derived)
    again = await _apply(capsys)
    assert "with_ledger=1 eligible=0" in again and complete.await_count == 1


async def test_the_real_stage_stops_before_the_call_when_the_consent_changes(
    db_engine, capsys, monkeypatch
):
    monkeypatch.setattr(backfill, "run_subagent_turn_facts", REAL_STAGE)
    complete = AsyncMock(return_value=REPLY)
    monkeypatch.setattr(
        backfill, "ApiSummarizer", lambda **kw: SimpleNamespace(complete_single_attempt=complete)
    )
    await _run()
    _, plan_hash = await _dry(capsys)
    # The apply reads the consent in its own check, then in the check before the call.
    monkeypatch.setattr(
        report_repository, "enrollment", AsyncMock(side_effect=[CONSENT, CONSENT, None])
    )
    await backfill.run_backfill(
        get_memory_sessionmaker(), users=None, max_runs=None, approve=plan_hash
    )
    output = capsys.readouterr().out
    assert f"{USER} " in output and " ineligible" in output
    assert complete.await_count == 0 and await _count(SubagentTurnFactRun) == 0


async def test_the_real_stage_refuses_a_spend_over_the_cap_and_the_command_stops_the_user(
    db_engine, capsys, monkeypatch
):
    monkeypatch.setattr(backfill, "run_subagent_turn_facts", REAL_STAGE)
    monkeypatch.setattr(backfill, "effective_daily_digest_cap_usd", lambda: 0.0001)
    complete = AsyncMock(return_value=REPLY)
    monkeypatch.setattr(
        backfill, "ApiSummarizer", lambda **kw: SimpleNamespace(complete_single_attempt=complete)
    )
    for _ in range(3):
        await _run()
    output = await _apply(capsys)
    assert "stop user=owner reason=over_budget" in output
    assert complete.await_count == 0 and _summary(output)["mined"] == "0"
    assert output.count(" over_budget\n") == 1


async def test_the_page_reader_returns_agent_reports_in_id_windows(db_engine):
    first, second, third = [await _run(agent=f"agent-{i}") for i in range(3)]
    await _run("other")
    await _store(
        SessionMemory(
            userId=USER, ts=TS, role="assistant", tier="working", content="x", enrichedAt=TS
        )
    )
    async with get_memory_sessionmaker()() as session:
        page = await report_repository.reported_runs_page(
            session, user_id=USER, after_id=0, limit=2
        )
        rest = await report_repository.reported_runs_page(
            session, user_id=USER, after_id=page[-1].report_id, limit=2
        )
    assert [run.report_id for run in page] == [first, second]
    assert [run.report_id for run in rest] == [third]
    assert (page[0].agent_id, page[0].session_id, page[0].project, page[0].ts) == (
        "agent-0",
        "s1",
        PROJECT,
        TS,
    )
    assert len(page[0].source_ids) == 2


async def test_the_turn_readers_return_only_the_owner_working_turns(db_engine):
    mine = await _store(
        SessionMemory(
            userId=USER,
            ts=TS,
            role="assistant",
            tier="working",
            content="a",
            enrichedAt=TS,
            originClass="agent",
        ),
        SessionMemory(
            userId=USER,
            ts=TS,
            role="user",
            tier="working",
            content="b",
            enrichedAt=TS,
            originClass="untrusted",
        ),
        SessionMemory(
            userId=USER,
            ts=TS,
            role="assistant",
            tier="episodic",
            content="c",
            enrichedAt=TS,
            originClass="other",
        ),
        SessionMemory(
            userId="x",
            ts=TS,
            role="assistant",
            tier="working",
            content="d",
            enrichedAt=TS,
            originClass="third",
        ),
    )
    async with get_memory_sessionmaker()() as session:
        assert await repo.existing_assistant_turn_ids(session, user_id=USER, ids=mine) == {mine[0]}
        assert await repo.existing_assistant_turn_ids(session, user_id=USER, ids=[]) == set()
        assert await repo.turn_origin_classes(session, user_id=USER, ids=mine) == {
            "agent",
            "untrusted",
        }


async def test_the_caches_load_before_the_gates_are_read(db_engine):
    knob_store._cache = None
    await knob_store.set_knobs({"memorySubagentTurnFactsMode": "on"})
    knob_store._cache = None
    knob_store._normalized_cache = None
    assert runtime_config.subagent_turn_facts_mode() == "off"
    await backfill.warm_caches()
    assert runtime_config.subagent_turn_facts_mode() == "on"


async def test_unreadable_knobs_stop_the_command(db_engine, monkeypatch):
    knob_store._cache = None
    monkeypatch.setattr(knob_store, "reload", AsyncMock())
    with pytest.raises(backfill.BackfillError, match="knobs could not be read"):
        await backfill.warm_caches()


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    return file


def _main(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


def test_main_runs_the_dry_run_with_the_caches_loaded_from_the_database(database, capsys):
    assert _main("db", "upgrade") == 0
    capsys.readouterr()
    assert _main("subagent-turn-facts", "backfill") == 0
    captured = capsys.readouterr()
    assert "mode=off users=0 eligible=0" in captured.out
    assert "dry run only" in captured.out


def test_main_maps_a_refused_hash_to_exit_code_two(database, capsys):
    assert _main("db", "upgrade") == 0
    capsys.readouterr()
    assert _main("subagent-turn-facts", "backfill", "--approve", "wrong") == 2
    captured = capsys.readouterr()
    assert "approved hash does not equal the live plan hash" in captured.err
    assert "backfill_hash=" in captured.out


def test_main_maps_a_database_error_to_exit_code_two_without_the_url(database, capsys, monkeypatch):
    url = "postgresql://user:hunter2@db.internal:5432/memory"

    async def broken(*_, **__):
        raise OperationalError("select 1", {}, Exception(url))

    assert _main("db", "upgrade") == 0
    capsys.readouterr()
    monkeypatch.setattr(cli, "run_backfill", broken)
    assert _main("subagent-turn-facts", "backfill") == 2
    err = capsys.readouterr().err
    assert "OperationalError" in err and "hunter2" not in err and "db.internal" not in err


@pytest.mark.parametrize("value", ["0", "-3", "many"])
def test_max_runs_must_be_a_positive_whole_number(value, capsys):
    assert _main("subagent-turn-facts", "backfill", "--max-runs", value) == 2
    assert "--max-runs" in capsys.readouterr().err
