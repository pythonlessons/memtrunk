"""Live-PostgreSQL proof of a stage run: the fence, the hidden insert, the ledger and the lock.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set. The
owner and the consent are real rows of the memory database, so the real enrollment read, with its
``FOR UPDATE`` lock, runs. Only the summarizer call is a stub.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import delete, event, select, text, update

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import subagent_turn_facts as stage
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.repositories import subagent_turn_fact_run as ledger
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import (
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

TS = "2026-01-01T00:00:00Z"
CONSENT = "2026-10-01T00:00:00.000Z"
PROJECT = "/w/pg"
FACT = "The memory service keeps its own database so that its schema history stays separate."
REPLY = (
    "<digest><title>t</title><summary>s</summary>"
    f'<fact type="architecture" confidence="0.8">{FACT}</fact></digest>'
)


@pytest.fixture(scope="module")
def migrated_url() -> Iterator[str]:
    name = f"mtstagepg_{uuid.uuid4().hex[:10]}"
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
    """An enrolled owner with one assistant turn, and the knobs that let the stage run."""
    name = f"test-stage-{uuid.uuid4().hex}"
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
        turn = SessionMemory(
            userId=name,
            ts=TS,
            enrichedAt=TS,
            role="assistant",
            tier="working",
            content="An assistant turn about the memory service.",
            sessionId="s",
            project=PROJECT,
        )
        session.add(turn)
        # The stage checks that the report row of its job still exists before it writes.
        session.add_all(
            SessionMemory(
                id=report_id,
                userId=name,
                ts=TS,
                enrichedAt=TS,
                role="agent_reported",
                tier="agent_reported",
                content="The report of the run.",
                sessionId="s",
                project=PROJECT,
            )
            for report_id in (920_001, 920_002, 920_003)
        )
    knob_store._cache = {
        "memorySubagentTurnFactsMode": "shadow",
        "memorySubagentTurnFactsUserIds": [name],
    }
    knob_store._normalized_cache = None
    yield SimpleNamespace(name=name, turn_id=turn.id)
    async with sm() as session, session.begin():
        for model in (SessionMemory, SubagentTurnFactRun, MemoryAttemptFence):
            await session.execute(delete(model).where(model.userId == name))
        await session.execute(
            delete(MemoryPrincipalProject).where(MemoryPrincipalProject.userId == name)
        )
        await session.execute(delete(MemoryPrincipal).where(MemoryPrincipal.userId == name))


def _job(owner: Any, report_id: int) -> stage.TurnFactsJob:
    return stage.TurnFactsJob(
        user_id=owner.name,
        project=PROJECT,
        session_id="s",
        agent_id="a",
        report_id=report_id,
        turn_ids=[owner.turn_id],
        ts=TS,
        consent=CONSENT,
        model="claude-haiku-4-5",
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )


async def _run(sm: Any, owner: Any, report_id: int, reply: Any = REPLY) -> tuple[str, list[str]]:
    """The status of a run and every statement that the memory engine executed during it."""
    statements: list[str] = []
    engine = sm.kw["bind"].sync_engine

    def record(_conn, _cursor, statement, _parameters, _context, _executemany) -> None:  # noqa: ANN001
        statements.append(statement)

    async def eligible() -> bool:
        return True

    summarizer = SimpleNamespace(
        complete_single_attempt=reply if callable(reply) else AsyncMock(return_value=reply)
    )
    event.listen(engine, "before_cursor_execute", record)
    try:
        status = await stage.run_subagent_turn_facts(
            sm,
            _job(owner, report_id),
            summarizer=summarizer,
            eligible=eligible,
            limiter=RateLimiter(),
        )
    finally:
        event.remove(engine, "before_cursor_execute", record)
    return status, statements


async def test_a_write_run_takes_the_owner_lock_after_its_writes_and_stores_a_hidden_row_with_a_vector(
    sm, owner
):
    status, statements = await _run(sm, owner, 920_001)
    assert status == "written"

    ledger_insert = next(
        i
        for i, sql in enumerate(statements)
        if sql.lstrip().startswith("INSERT INTO subagent_turn_fact_run")
    )
    hidden_insert = next(
        i
        for i, sql in enumerate(statements)
        if sql.lstrip().startswith("INSERT INTO session_memory")
    )
    locks = [i for i, sql in enumerate(statements) if "FOR UPDATE" in sql]
    assert locks, "the consent read must lock the owner row"
    assert min(locks) > ledger_insert and min(locks) > hidden_insert
    assert any("statement_timeout" in sql for sql in statements)

    async with sm() as session:
        hidden = list(
            await session.scalars(
                select(SessionMemory).where(
                    SessionMemory.userId == owner.name, repo.subagent_hidden_clause(owner.name)
                )
            )
        )
        assert [(row.content, row.sourceIds, row.project) for row in hidden] == [
            (FACT, [920_001], PROJECT)
        ]
        stored = (
            await session.execute(
                text(
                    "SELECT embedding IS NOT NULL, vector_dims(embedding) FROM session_memory WHERE id = :id"
                ),
                {"id": hidden[0].id},
            )
        ).one()
        assert stored[0] is True and stored[1] > 0
        assert await ledger.run_exists(session, owner.name, 920_001, "shadow")
        fence = (
            await session.scalars(
                select(MemoryAttemptFence).where(MemoryAttemptFence.userId == owner.name)
            )
        ).one()
        assert (fence.family, fence.status) == (stage.FAMILY, "settled")


async def test_a_consent_that_changes_after_the_paid_call_rolls_the_whole_write_back(sm, owner):
    async def withdraw_during_the_call(*_args: Any, **_kwargs: Any) -> str:
        async with sm() as session, session.begin():
            await session.execute(
                update(MemoryPrincipal)
                .where(MemoryPrincipal.userId == owner.name)
                .values(agentMemoryOptInAt="2026-10-09T00:00:00.000Z")
            )
        return REPLY

    status, statements = await _run(sm, owner, 920_002, reply=withdraw_during_the_call)
    assert status == "ineligible"
    assert any("FOR UPDATE" in sql for sql in statements)
    async with sm() as session:
        assert not list(
            await session.scalars(
                select(SessionMemory.id).where(
                    SessionMemory.userId == owner.name, SessionMemory.role == "fact"
                )
            )
        )
        assert not await ledger.run_exists(session, owner.name, 920_002, "shadow")
        (fence,) = (
            await session.scalars(
                select(MemoryAttemptFence).where(MemoryAttemptFence.userId == owner.name)
            )
        ).all()
        assert fence.status == "settled"


async def test_the_second_run_of_a_written_report_makes_no_paid_call(sm, owner):
    assert (await _run(sm, owner, 920_003))[0] == "written"
    status, _ = await _run(sm, owner, 920_003, reply=AsyncMock(side_effect=AssertionError("paid")))
    assert status == "done"
