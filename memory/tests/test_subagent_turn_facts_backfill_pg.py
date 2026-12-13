"""Live-PostgreSQL proof of the backfill: the id-window readers and the claim of a run.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The owner and the consent are real rows, so the real
enrollment read runs. Only the summarizer call, the gates and the candidate are stubs. Every test
seeds its own rows under a fresh random owner and deletes them afterwards.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import delete, func, select

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import subagent_turn_facts_backfill as backfill
from memtrunk_memory.repositories import agent_report as report_repository
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import (
    MemoryAgentReport,
    MemoryAttemptFence,
    MemoryPrincipal,
    MemoryPrincipalProject,
    SessionMemory,
    SubagentTurnFactRun,
)
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.settings import get_memory_settings
from tests.settings_support import reset_settings_caches
from tests.test_migration_revisions_pg import _execute, _migrate, _url

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

TS = "2026-10-02T00:00:00.000Z"
CONSENT = "2026-10-01T00:00:00.000Z"
PROJECT = "/w/pg"
CANDIDATE = SimpleNamespace(
    cfg={"id": "c1"},
    model="claude-haiku-4-5",
    provider="anthropic",
    base="http://relay.test",
    key="candidate-key",
    pricing={"input": 3.0, "output": 15.0},
)
REPLY = (
    "<digest><title>t</title><summary>s</summary>"
    '<fact type="architecture" confidence="0.8">The memory service keeps its own database so that '
    "its schema history stays separate.</fact></digest>"
)


@pytest.fixture(scope="module")
def migrated_url() -> Iterator[str]:
    name = f"mtbackfill_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def sm(monkeypatch, migrated_url):
    monkeypatch.setenv("MEMORY_DATABASE_URL", migrated_url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", migrated_url)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    get_memory_settings.cache_clear()
    reset_settings_caches()
    reset_models_for_testing()
    db_engine.reset_memory_engine_for_testing()
    yield db_engine.get_memory_sessionmaker()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    knob_store._cache = None
    knob_store._normalized_cache = None
    reset_models_for_testing()
    reset_settings_caches()
    get_memory_settings.cache_clear()


@pytest_asyncio.fixture
async def owner(sm):
    """An enrolled owner, and the knobs that let the stage run for that owner."""
    name = f"test-backfill-{uuid.uuid4().hex}"
    async with sm() as session, session.begin():
        session.add(
            MemoryPrincipal(
                userId=name,
                enabled=True,
                memoryEnabled=True,
                memorySelfEnabled=True,
                memoryAdminEnabled=True,
                sessionContentOptIn=True,
                agentMemoryOptInAt=CONSENT,
                syncedAt=CONSENT,
            )
        )
        session.add(
            MemoryPrincipalProject(
                userId=name,
                project=PROJECT,
                deepMemoryEnabled=True,
                deepMemoryDisabled=False,
                captureEnabled=True,
            )
        )
    knob_store._cache = {
        "memorySubagentTurnFactsMode": "shadow",
        "memorySubagentTurnFactsUserIds": [name],
    }
    knob_store._normalized_cache = None
    yield name
    async with sm() as session, session.begin():
        for model in (SessionMemory, SubagentTurnFactRun, MemoryAttemptFence, MemoryAgentReport):
            await session.execute(delete(model).where(model.userId == name))
        await session.execute(
            delete(MemoryPrincipalProject).where(MemoryPrincipalProject.userId == name)
        )
        await session.execute(delete(MemoryPrincipal).where(MemoryPrincipal.userId == name))


async def _run(
    sm, owner: str, *, turns: int = 2, origin: str | None = "agent", agent: str = "a"
) -> int:
    async with sm() as session, session.begin():
        rows = [
            SessionMemory(
                userId=owner,
                ts=TS,
                role="assistant",
                tier="working",
                content=f"Assistant turn {index} about the memory service.",
                enrichedAt=TS,
                originClass=origin,
                sessionKind="subagent",
                sessionId="s",
                project=PROJECT,
            )
            for index in range(turns)
        ]
        session.add_all(rows)
        await session.flush()
        report = SessionMemory(
            userId=owner,
            ts=TS,
            role="agent_reported",
            tier="agent_reported",
            content="Report text.",
            enrichedAt=TS,
            project=PROJECT,
            sessionId="s",
            originClass="agent",
            sessionKind="subagent",
            sourceIds=[row.id for row in rows],
        )
        session.add(report)
        await session.flush()
        session.add(
            MemoryAgentReport(
                userId=owner,
                memoryId=report.id,
                sessionId="s",
                project=PROJECT,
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
        return report.id


@pytest.fixture
def stubs(monkeypatch):
    """The gates, the candidate and the summarizer call are stubs. The stage and the fence are real."""

    async def reply(*_, **__):
        await asyncio.sleep(0.05)
        return REPLY

    complete = AsyncMock(side_effect=reply)
    monkeypatch.setattr(backfill, "_gates", lambda: True)
    monkeypatch.setattr(backfill, "_resolve_candidate", AsyncMock(return_value=CANDIDATE))
    monkeypatch.setattr(backfill, "effective_daily_digest_cap_usd", lambda: 100.0)
    monkeypatch.setattr(
        backfill, "ApiSummarizer", lambda **kw: SimpleNamespace(complete_single_attempt=complete)
    )

    async def chain(*_, **__):
        return [CANDIDATE.cfg]

    monkeypatch.setattr(backfill.summarizer_config, "get_chain_raw", chain)
    return complete


async def test_the_page_reader_walks_the_id_windows_and_skips_other_rows(sm, owner):
    ids = [await _run(sm, owner, agent=f"agent-{i}") for i in range(7)]
    async with sm() as session, session.begin():
        session.add(
            SessionMemory(
                userId=owner, ts=TS, enrichedAt=TS, role="fact", tier="semantic", content="x"
            )
        )
    seen: list[int] = []
    after = 0
    async with sm() as session:
        while page := await report_repository.reported_runs_page(
            session, user_id=owner, after_id=after, limit=3
        ):
            assert len(page) <= 3
            seen += [run.report_id for run in page]
            after = page[-1].report_id
        last = await report_repository.reported_runs_page(
            session, user_id=owner, after_id=ids[0], limit=1
        )
    assert seen == ids
    assert [run.report_id for run in last] == [ids[1]]
    assert last[0].agent_id == "agent-1" and len(last[0].source_ids) == 2


async def test_the_turn_readers_cross_chunk_borders_and_keep_a_null_origin(sm, owner, monkeypatch):
    monkeypatch.setattr(repo, "_ID_CHUNK", 2)
    first = await _run(sm, owner, turns=3, origin=None)
    second = await _run(sm, owner, turns=3, origin="agent")
    async with sm() as session:
        ids = []
        for report_id in (first, second):
            report = await session.get(SessionMemory, report_id)
            ids += report.sourceIds
        found = await repo.existing_assistant_turn_ids(session, user_id=owner, ids=ids)
        origins = await repo.turn_origin_classes(session, user_id=owner, ids=ids)
        other = await repo.existing_assistant_turn_ids(session, user_id="someone-else", ids=ids)
    assert found == set(ids) and len(ids) == 6
    assert origins == {None, "agent"}
    assert other == set()


async def test_one_run_is_mined_once_and_a_second_apply_finds_nothing(sm, owner, stubs, capsys):
    await _run(sm, owner)
    for _ in range(2):
        plan = await backfill.make_plan(sm, [owner])
        await backfill.run_backfill(sm, users=[owner], max_runs=None, approve=plan.plan_hash)
    output = capsys.readouterr().out
    assert stubs.await_count == 1
    assert "with_ledger=1 eligible=0" in output
    async with sm() as session:
        rows = (await session.scalars(select(SubagentTurnFactRun))).all()
    assert [(row.userId, row.mode, row.status) for row in rows if row.userId == owner] == [
        (owner, "shadow", "ok")
    ]


async def test_two_overlapping_applies_pay_for_one_run_and_leave_one_run_row(sm, owner, stubs):
    await _run(sm, owner)
    plans = [await backfill.make_plan(sm, [owner]) for _ in range(2)]
    totals = await asyncio.gather(*(backfill._mine(sm, plan) for plan in plans))
    assert sum(t.mined for t in totals) == 1 and sum(t.skipped for t in totals) == 1
    assert stubs.await_count == 1
    async with sm() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(SubagentTurnFactRun)
            .where(SubagentTurnFactRun.userId == owner)
        )
    assert count == 1


async def test_a_consent_withdrawn_before_the_call_stops_the_run_on_the_real_lock(sm, owner, stubs):
    await _run(sm, owner)
    plan = await backfill.make_plan(sm, [owner])
    async with sm() as session, session.begin():
        await session.execute(
            MemoryPrincipalProject.__table__.update()
            .where(MemoryPrincipalProject.userId == owner)
            .values(captureEnabled=False)
        )
    totals = await backfill._mine(sm, plan)
    assert (totals.mined, totals.skipped) == (0, 1)
    assert stubs.await_count == 0
