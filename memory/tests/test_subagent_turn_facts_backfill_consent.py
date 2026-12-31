"""Check the consent window when the backfill plans and mines reported runs."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select, update

from memtrunk_memory.ingestion import subagent_turn_facts_backfill as backfill
from memtrunk_memory.repositories import agent_report, session_memory
from memtrunk_memory.shared.models import (
    MemoryAgentReport,
    MemoryCaptureTurn,
    MemoryPrincipal,
    MemoryPrincipalProject,
    SessionMemory,
    SubagentTurnFactRun,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests import test_subagent_turn_facts_backfill as support
from tests.test_subagent_turn_facts_backfill import PROJECT, USER

worker = support.worker
_enrollment = agent_report.enrollment
BEFORE = "2026-09-30T23:59:59.999Z"
AT = support.CONSENT
AFTER = "2026-10-01T00:00:00.001Z"


@pytest.fixture
async def model(db_engine, worker, monkeypatch):
    monkeypatch.setattr(agent_report, "enrollment", _enrollment)
    monkeypatch.setattr(backfill, "run_subagent_turn_facts", support.REAL_STAGE)
    complete = AsyncMock(return_value=support.REPLY)
    monkeypatch.setattr(
        backfill, "ApiSummarizer", lambda **kw: SimpleNamespace(complete_single_attempt=complete)
    )
    async with get_memory_sessionmaker().begin() as session:
        session.add(
            MemoryPrincipal(
                userId=USER,
                enabled=True,
                memoryEnabled=True,
                memorySelfEnabled=True,
                memoryAdminEnabled=True,
                sessionContentOptIn=True,
                agentMemoryOptInAt=AT,
                syncedAt=AT,
            )
        )
        session.add(MemoryPrincipalProject(userId=USER, project=PROJECT, deepMemoryEnabled=True))
    return complete


async def _opt_in(stamp: str | None) -> None:
    async with get_memory_sessionmaker().begin() as session:
        await session.execute(
            update(MemoryPrincipal)
            .where(MemoryPrincipal.userId == USER)
            .values(agentMemoryOptInAt=stamp)
        )


async def _report(
    agent: str,
    *,
    report: str = AFTER,
    working: str = AFTER,
    capture: str = AFTER,
    consent: str = AT,
) -> int:
    report_id = await support._run(agent=agent)
    ids = await support._source_ids(report_id)
    async with get_memory_sessionmaker().begin() as session:
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == report_id).values(ts=report)
        )
        await session.execute(
            update(MemoryAgentReport)
            .where(MemoryAgentReport.memoryId == report_id)
            .values(consentAt=consent)
        )
        for turn_id, role, ts, source_ts in (
            (ids[0], "assistant", report if report >= AT else AFTER, AFTER),
            (ids[1], "user", working, capture),
        ):
            source = MemoryCaptureTurn(
                userId=USER,
                sessionId="s1",
                project=PROJECT,
                agentId=agent,
                sessionKind="subagent",
                captureKey=f"turn-{turn_id}",
                ts=source_ts,
                role=role,
                content=agent,
            )
            session.add(source)
            await session.flush()
            await session.execute(
                update(SessionMemory)
                .where(SessionMemory.id == turn_id)
                .values(
                    sessionId="s1",
                    project=PROJECT,
                    sessionContentId=source.id,
                    ts=ts,
                    role=role,
                    consolidatedAt=support.TS,
                    content=f"The assistant checked the {agent} component.",
                )
            )
    return report_id


async def _mined() -> list[int]:
    async with get_memory_sessionmaker()() as session:
        return list(
            await session.scalars(
                select(SubagentTurnFactRun.reportId).order_by(SubagentTurnFactRun.reportId)
            )
        )


async def test_mixed_runs_match_the_worker_and_only_eligible_prompts_reach_the_model(
    model, monkeypatch
):
    monkeypatch.setattr(backfill, "MAX_RPM", 0)
    monkeypatch.setattr(backfill, "_REPORT_PAGE", 2)
    monkeypatch.setattr(session_memory, "_ID_CHUNK", 1)
    at = await _report("boundary", report=AT, working=AT, capture=AT)
    await _report("earlyworking", working=BEFORE)
    await _report("earlycapture", capture=BEFORE)
    after = await _report("later")
    sm = get_memory_sessionmaker()
    async with sm() as session:
        for agent, eligible in (
            ("boundary", True),
            ("earlyworking", False),
            ("earlycapture", False),
            ("later", True),
        ):
            turns = await agent_report.source_turns(
                session,
                user_id=USER,
                run=session_memory.AgentRunKey("s1", agent, PROJECT, AT, AFTER, 2),
                consent=AT,
                idle_before=support.TS,
                limit=2,
            )
            assert bool(turns) is eligible
    plan = await backfill.make_plan(sm, max_runs=2)
    model.assert_not_awaited()
    await backfill.run_backfill(sm, users=None, max_runs=2, approve=plan.plan_hash)
    assert [run.report_id for run in plan.entries[0].runs] == [at, after]
    assert plan.entries[0].skipped == {"pre_consent": 2}
    assert await _mined() == [at, after]
    prompts = [call.args[1] for call in model.await_args_list]
    assert len(prompts) == 2 and "boundary" in prompts[0] and "later" in prompts[1]
    assert all("earlyworking" not in prompt and "earlycapture" not in prompt for prompt in prompts)


async def test_reenrollment_does_not_revive_a_previous_plan_or_report(model):
    sm = get_memory_sessionmaker()
    old = await _report("original", report=AT, working=AT, capture=AT)
    previous = await backfill.make_plan(sm)
    assert [run.report_id for run in previous.entries[0].runs] == [old]
    await _opt_in(None)
    assert (await backfill.make_plan(sm)).entries[0].skipped == {"no_consent": 1}
    await _opt_in(AFTER)
    totals = await backfill._mine(sm, previous)
    model.assert_not_awaited()
    assert (totals.skipped, totals.failed, totals.mined) == (1, 0, 0)
    assert await _mined() == []
    with pytest.raises(backfill.BackfillError, match="live plan hash"):
        await backfill.run_backfill(sm, users=None, max_runs=None, approve=previous.plan_hash)
    fresh = await _report("renewed", consent=AFTER)
    plan = await backfill.make_plan(sm)
    assert [run.report_id for run in plan.entries[0].runs] == [fresh]
    await backfill.run_backfill(sm, users=None, max_runs=None, approve=plan.plan_hash)
    model.assert_awaited_once()
    assert "renewed" in model.await_args.args[1]
    assert await _mined() == [fresh]
    assert await support._source_ids(old) == list(previous.entries[0].runs[0].source_ids)
    assert await support._count(MemoryAgentReport) == 2


async def test_only_the_owners_working_sources_count_and_every_role_contributes(model, monkeypatch):
    monkeypatch.setattr(session_memory, "_ID_CHUNK", 1)
    report_id = await support._run()
    assistant, user = await support._source_ids(report_id)
    other = await _report("unrelated", working=BEFORE)
    unrelated = await support._source_ids(other)
    async with get_memory_sessionmaker().begin() as session:
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == user).values(role="user")
        )
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == unrelated[1]).values(userId="another")
        )
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id == unrelated[0])
            .values(tier="episodic", ts=BEFORE)
        )
    await support._set_sources(report_id, [assistant, user, *unrelated])
    sm = get_memory_sessionmaker()
    plan = await backfill.make_plan(sm)
    assert [run.report_id for run in plan.entries[0].runs] == [report_id]
    assert plan.entries[0].skipped == {"no_source_turns": 1}
    async with sm.begin() as session:
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == user).values(ts=BEFORE)
        )
    assert (await backfill.make_plan(sm)).entries[0].skipped == {
        "pre_consent": 1,
        "no_source_turns": 1,
    }
    async with sm.begin() as session:
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id == user)
            .values(ts=AT, originClass="untrusted")
        )
    assert (await backfill.make_plan(sm)).entries[0].skipped == {
        "untrusted_source": 1,
        "no_source_turns": 1,
    }
    await support._set_sources(report_id, [user])
    assert (await backfill.make_plan(sm)).entries[0].skipped == {"no_source_turns": 2}
    monkeypatch.setattr(agent_report, "enrollment", AsyncMock(return_value=""))
    assert (await backfill.make_plan(sm)).entries[0].skipped == {"no_consent": 2}
    model.assert_not_awaited()


@pytest.mark.parametrize("field", ["report", "working", "capture", "consent"])
async def test_each_old_date_blocks_the_whole_run_in_the_plan_and_at_execution(model, field):
    sm = get_memory_sessionmaker()
    await _report("excluded", **{field: BEFORE})
    plan = await backfill.make_plan(sm)
    assert plan.entries[0].skipped == {"pre_consent": 1}
    assert plan.entries[0].runs == []
    async with sm() as session:
        plan.entries[0].runs = await agent_report.reported_runs_page(
            session, user_id=USER, after_id=0, limit=1
        )
    totals = await backfill._mine(sm, plan)
    model.assert_not_awaited()
    assert (totals.skipped, totals.failed, totals.mined) == (1, 0, 0)
    assert await _mined() == []
