"""The agent-report worker calls the subagent turn-facts stage after the report row committed.

The worker's collaborators are stubs, so the test sees only the wiring: when the stage runs, what
job it gets, and that no failure of the stage reaches the report.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from memtrunk_memory.ingestion import agent_report
from memtrunk_memory.ingestion.attempt_guard import AttemptOutcome
from memtrunk_memory.repositories.session_memory import AgentRunKey

NOW = datetime(2026, 12, 4, tzinfo=UTC)
CONSENT = "2026-10-01T00:00:00.000Z"
TURNS = [
    {"id": 11, "originClass": "agent"},
    {"id": 12, "originClass": "agent"},
]
RUN = AgentRunKey(
    "session-1", "agent-1", "/w/acme", "2026-11-01T00:00:00Z", "2026-11-01T00:01:00Z", 2
)
CANDIDATE = SimpleNamespace(
    cfg={"id": "c1"},
    model="claude-haiku-4-5",
    provider="anthropic",
    base="http://relay.test",
    key="k",
    pricing={"input": 3.0, "output": 15.0},
)


@pytest.fixture
def worker(monkeypatch):
    """Run ``_process`` to the point where the report is persisted, with the stages recorded."""
    calls: list[str] = []
    jobs: list[Any] = []

    @asynccontextmanager
    async def sessions():
        yield SimpleNamespace()

    async def guarded(sm, *, persist, **_):
        await persist(SimpleNamespace(), "report text")
        return AttemptOutcome(status="completed", value="report text")

    async def mine_report(*_, **__):
        calls.append("report-facts")

    async def mine_turn_facts(_sm, make_job, **kwargs):
        calls.append("turn-facts")
        jobs.append((make_job(), kwargs))

    async def chain(*_, **__):
        return [CANDIDATE.cfg]

    monkeypatch.setattr(agent_report, "_gates", lambda: True)
    monkeypatch.setattr(agent_report, "build_prompt", lambda turns: "prompt")
    monkeypatch.setattr(agent_report, "guarded_attempt", guarded)
    monkeypatch.setattr(agent_report, "_apply_stamp_timeout", AsyncMock())
    monkeypatch.setattr(agent_report, "_mine_report", mine_report)
    monkeypatch.setattr(agent_report, "_mine_turn_facts", mine_turn_facts)
    monkeypatch.setattr(agent_report.summarizer_config, "get_chain_raw", chain)
    monkeypatch.setattr(agent_report.repository, "enrollment", AsyncMock(return_value=CONSENT))
    monkeypatch.setattr(agent_report.repository, "fence_state", AsyncMock(return_value="none"))
    monkeypatch.setattr(agent_report.repository, "source_turns", AsyncMock(return_value=TURNS))
    monkeypatch.setattr(agent_report.repository, "persist", AsyncMock(return_value=99))

    async def process() -> Any:
        limiter = SimpleNamespace(acquire=AsyncMock())
        return await agent_report._process(
            sessions,
            user_id="u1",
            run=RUN,
            candidate=CANDIDATE,
            idle_before="2026-11-02T00:00:00Z",
            now=NOW,
            limiter=limiter,
        )

    return process, calls, jobs


async def test_the_stage_runs_after_the_report_facts_stage_with_the_run_context(worker):
    process, calls, jobs = worker
    assert await process() == agent_report.PAID
    assert calls == ["report-facts", "turn-facts"]
    ((job, kwargs),) = jobs
    assert (job.user_id, job.project, job.session_id, job.agent_id) == (
        "u1",
        "/w/acme",
        "session-1",
        "agent-1",
    )
    assert (job.report_id, list(job.turn_ids), job.ts) == (99, [11, 12], RUN.newest_ts)
    assert (job.consent, job.model, job.source_origins) == (
        CONSENT,
        "claude-haiku-4-5",
        frozenset({"agent"}),
    )
    assert job.pricing == CANDIDATE.pricing and job.cap > 0
    assert set(kwargs) == {"summarizer", "eligible", "limiter"}


async def test_the_stage_does_not_run_when_the_report_was_not_written(worker, monkeypatch):
    process, calls, _jobs = worker

    async def refused(sm, **_):
        return AttemptOutcome(status="over_budget", value=None)

    monkeypatch.setattr(agent_report, "guarded_attempt", refused)
    await process()
    assert calls == []


async def test_a_failure_of_the_stage_never_reaches_the_report(monkeypatch):
    async def explode(*_, **__):
        raise RuntimeError("boom")

    monkeypatch.setattr(agent_report, "run_subagent_turn_facts", explode)
    await agent_report._mine_turn_facts(
        lambda: None, lambda: object(), summarizer=object(), eligible=None, limiter=None
    )


async def test_a_failure_while_building_the_job_never_reaches_the_report():
    def broken():
        raise KeyError("originClass")

    await agent_report._mine_turn_facts(
        lambda: None, broken, summarizer=object(), eligible=None, limiter=None
    )


async def test_the_stage_receives_the_summarizer_and_the_consent_check(monkeypatch):
    seen: dict[str, Any] = {}

    async def stage(sm, job, **kwargs):
        seen.update(kwargs, job=job)
        return "off"

    monkeypatch.setattr(agent_report, "run_subagent_turn_facts", stage)
    await agent_report._mine_turn_facts(
        lambda: None, lambda: "job", summarizer="s", eligible="e", limiter="l"
    )
    assert seen == {"job": "job", "summarizer": "s", "eligible": "e", "limiter": "l"}
