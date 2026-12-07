"""Paging of the agent-report tick over the pending run-units.

A fake store replaces the database. A run that a fake ``_process`` stamps leaves the pending set,
and a run that it defers stays in it, as in the real query.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from memtrunk_memory.ingestion import agent_report
from memtrunk_memory.repositories.session_memory import AgentRunKey

NOW = datetime(2026, 12, 4, tzinfo=UTC)


def make_run(index: int) -> AgentRunKey:
    return AgentRunKey(
        f"s{index}", f"a{index}", "p", "2026-11-01T00:00:00Z", "2026-11-01T00:01:00Z", 2
    )


class FakeStore:
    def __init__(self, count: int, fate: Callable[[int], str]) -> None:
        self.pending = [make_run(i) for i in range(count)]
        self.fate = fate
        self.processed: list[int] = []
        self.pages: list[int] = []

    async def pending_agent_runs(self, session, *, limit, offset=0, oldest_before=None, **_):
        if oldest_before is not None:
            return []
        self.pages.append(offset)
        return self.pending[offset : offset + limit]

    async def process(self, sm, *, run, **_):
        index = int(run.agent_id[1:])
        self.processed.append(index)
        match self.fate(index):
            case "stamped":
                self.pending.remove(run)
                return agent_report.SKIPPED
            case "deferred":
                return agent_report.DEFERRED
            case _:
                return agent_report.SKIPPED


@pytest.fixture
def run_tick(monkeypatch):
    async def noop(*_, **__):
        return None

    async def one(*_, **__):
        return "consent"

    async def no_ids(*_, **__):
        return []

    async def projects(*_, **__):
        return ["p"]

    async def candidate(*_, **__):
        return object()

    @asynccontextmanager
    async def session_scope():
        yield SimpleNamespace(scalars=scalars)

    async def scalars(*_, **__):
        return SimpleNamespace(all=lambda: ["u1"])

    async def tick(count: int, fate: Callable[[int], str]) -> FakeStore:
        store = FakeStore(count, fate)
        monkeypatch.setattr(agent_report, "_owner_cursor", "")
        monkeypatch.setattr(agent_report, "_gates", lambda: True)
        monkeypatch.setattr(agent_report, "touch_heartbeat", lambda *_: None)
        monkeypatch.setattr(agent_report, "_resolve_candidate", candidate)
        monkeypatch.setattr(agent_report, "_process", store.process)
        monkeypatch.setattr(agent_report.repository, "owner_consent", one)
        monkeypatch.setattr(agent_report.repository, "enrolled_projects", projects)
        monkeypatch.setattr(
            agent_report.session_memory, "pending_agent_runs", store.pending_agent_runs
        )
        monkeypatch.setattr(agent_report.session_memory, "unreconstructable_pending_ids", no_ids)
        monkeypatch.setattr(agent_report.session_memory, "pending_agent_projects", projects)
        await agent_report.run_agent_report_tick(session_scope, now=NOW)
        return store

    return tick


async def test_stamped_runs_do_not_shift_the_next_page(run_tick) -> None:
    store = await run_tick(60, lambda _: "stamped")
    assert store.processed == list(range(60))


async def test_deferred_runs_stay_in_the_window_and_skipped_ones_do_not(run_tick) -> None:
    store = await run_tick(60, lambda i: "deferred" if i % 3 == 0 else "stamped")
    assert store.processed == list(range(60))


async def test_a_skip_that_stamps_nothing_is_not_processed_twice(run_tick) -> None:
    store = await run_tick(60, lambda _: "unstamped")
    assert store.processed == list(range(60))


async def test_work_stays_bounded_when_every_run_stays_pending(run_tick) -> None:
    store = await run_tick(250, lambda _: "deferred")
    assert store.processed == list(range(agent_report.MAX_TRIAGE_PER_TICK))
    assert len(store.pages) <= agent_report.MAX_TRIAGE_PER_TICK + 1


async def test_work_stays_bounded_when_stamps_never_land(run_tick) -> None:
    store = await run_tick(250, lambda _: "unstamped")
    assert store.processed == list(range(agent_report.MAX_TRIAGE_PER_TICK))
