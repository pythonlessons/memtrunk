"""The facts stage sets the worker statement budget before its first read.

The memory pool defaults every transaction to a 5 s statement timeout. A read that runs before
``SET LOCAL statement_timeout`` runs at that default. A recording session shows the order, so no
database is needed.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from memtrunk_memory.ingestion import agent_report_facts as facts_stage
from memtrunk_memory.ingestion.agent_report_facts import ReportFactsJob
from memtrunk_memory.ingestion.consolidation import _QUEUE_DEFAULTS

BUDGET_KEY = "consolidationStatementTimeoutMs"
CONSENT = "2026-10-01T00:00:00.000Z"


class RecordingSession:
    bind = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.info: dict[str, object] = {}

    @asynccontextmanager
    async def begin(self):
        yield

    async def execute(self, statement, *_, **__):
        self.events.append(str(statement))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


@pytest.fixture
def store_events(monkeypatch):
    events: list[str] = []

    async def read(*_, session, **__):
        await session.execute(text("SELECT read"))
        return 1

    async def read_procedures(*_, session, **__):
        await session.execute(text("SELECT read_procedures"))
        return 1

    async def enrollment(session, **_):
        await session.execute(text("SELECT lock"))
        return CONSENT

    monkeypatch.setattr(facts_stage, "ingest_facts", read)
    monkeypatch.setattr(facts_stage, "_ingest_procedures", read_procedures)
    monkeypatch.setattr(facts_stage.report_repository, "enrollment", enrollment)

    async def sources_hold(*_, **_kwargs):
        return None

    # The recording session holds no row. The source check runs after the consent lock.
    monkeypatch.setattr(facts_stage, "require_sources", sources_hold)

    async def run(budget: object) -> list[str]:
        monkeypatch.setattr(facts_stage, "_queue_settings", lambda: {BUDGET_KEY: budget})
        job = ReportFactsJob(
            user_id="u1",
            project="/w/acme",
            session_id="s1",
            report_id=1,
            content="report",
            ts="2026-11-01T00:00:00.000Z",
            subject_key="k",
            consent=CONSENT,
            pricing={"input": 1.0, "output": 1.0},
            cap=1.0,
            source_origins=frozenset(),
        )
        await facts_stage._store(
            lambda: RecordingSession(events),
            job,
            facts=[{"content": "x"}],
            procedures=["p"],
            shown=[],
        )
        return events

    return run


@pytest.mark.parametrize("budget", [_QUEUE_DEFAULTS[BUDGET_KEY], 12_345])
async def test_the_worker_budget_is_the_first_statement_and_precedes_every_read(
    store_events, budget
) -> None:
    events = await store_events(budget)
    assert events[0] == f"SET LOCAL statement_timeout = {budget}"
    assert events[1:] == ["SELECT read", "SELECT read_procedures", "SELECT lock"]
