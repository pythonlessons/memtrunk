"""The agent-report stamp transactions that memtrunk owns run at the worker statement timeout.

The seams (``repository``, ``session_memory``) are replaced by recorders, so each test checks only
that the timeout is set before the stamp statements of its site. The attempt fence settle
statements keep the pool default. Only the report write, which runs after them in the same
transaction, raises the timeout, so a slow write cannot roll back the settle.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.ingestion import agent_report, attempt_guard, consolidation
from memtrunk_memory.repositories import attempt_fence, session_memory
from tests.attempt_fence_support import CAP, FAMILY, SHARE, USER

TIMEOUT_MS = 31000
NOW = datetime(2026, 12, 4, tzinfo=UTC)
RUN = session_memory.AgentRunKey("s1", "a1", "p", "2026-11-01T00:00:00Z", "2026-11-01T00:01:00Z", 2)


class _Session:
    def __init__(self, events: list[tuple[str, Any]]) -> None:
        self.events = events

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    @asynccontextmanager
    async def begin(self):
        yield self

    async def commit(self) -> None:
        self.events.append(("commit", None))

    async def execute(self, *_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            first=lambda: SimpleNamespace(project="p", ts="2000-01-01T00:00:00Z")
        )

    async def scalars(self, *_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(all=lambda: ["u1"])


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    seen: list[tuple[str, Any]] = []

    async def timeout(_session: Any, timeout_ms: int) -> None:
        seen.append(("timeout", timeout_ms))

    async def stamp(_session: Any, **kwargs: Any) -> int:
        seen.append(("stamp", len(kwargs["memory_ids"])))
        return len(kwargs["memory_ids"])

    async def skip_run(_session: Any, **_kwargs: Any) -> int:
        seen.append(("skip_run", None))
        return 1

    async def consent(*_args: Any, **_kwargs: Any) -> str:
        return "consent"

    monkeypatch.setattr(agent_report, "_apply_worker_statement_timeout", timeout)
    monkeypatch.setattr(
        agent_report, "_queue_settings", lambda: {"consolidationStatementTimeoutMs": TIMEOUT_MS}
    )
    monkeypatch.setattr(agent_report.session_memory, "stamp_agent_report", stamp)
    monkeypatch.setattr(agent_report.repository, "skip_run", skip_run)
    monkeypatch.setattr(agent_report.repository, "enrollment", consent)
    return seen


def _before(events: list[tuple[str, Any]], name: str) -> None:
    assert ("timeout", TIMEOUT_MS) in events
    assert events.index(("timeout", TIMEOUT_MS)) < next(
        index for index, (label, _) in enumerate(events) if label == name
    )


async def test_the_skip_stamp_runs_at_the_worker_statement_timeout(events) -> None:
    await agent_report._skip(_Session(events), "u1", RUN, "consent", "stamp", "abandoned")  # type: ignore[arg-type]
    _before(events, "skip_run")
    assert events[-1] == ("commit", None)


async def test_the_invalid_input_stamp_runs_at_the_worker_statement_timeout(
    events, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fence_state(*_args: Any, **_kwargs: Any) -> str:
        return "none"

    async def source_turns(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"id": 7}, {"id": 8}]

    monkeypatch.setattr(agent_report.repository, "fence_state", fence_state)
    monkeypatch.setattr(agent_report.repository, "source_turns", source_turns)
    monkeypatch.setattr(agent_report, "build_prompt", lambda _turns: "")
    outcome = await agent_report._process(
        lambda: _Session(events),
        user_id="u1",
        run=RUN,
        candidate=object(),  # type: ignore[arg-type]
        idle_before="2026-12-03T00:00:00Z",
        now=NOW,
        limiter=object(),  # type: ignore[arg-type]
    )
    assert outcome == agent_report.SKIPPED
    _before(events, "stamp")
    assert ("stamp", 2) in events


async def test_the_orphan_backfill_stamp_runs_at_the_worker_statement_timeout(
    events, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def owner_consent(*_args: Any, **_kwargs: Any) -> str:
        return "consent"

    async def no_runs(*_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    async def projects(*_args: Any, **_kwargs: Any) -> list[str]:
        return ["p"]

    async def candidate(*_args: Any, **_kwargs: Any) -> object:
        return object()

    orphans = iter([[5], []])

    async def unreconstructable(*_args: Any, **_kwargs: Any) -> list[int]:
        return next(orphans, [])

    monkeypatch.setattr(agent_report, "_owner_cursor", "")
    monkeypatch.setattr(agent_report, "_gates", lambda: True)
    monkeypatch.setattr(agent_report, "touch_heartbeat", lambda *_: None)
    monkeypatch.setattr(agent_report, "_resolve_candidate", candidate)
    monkeypatch.setattr(agent_report.repository, "owner_consent", owner_consent)
    monkeypatch.setattr(agent_report.repository, "enrolled_projects", projects)
    monkeypatch.setattr(agent_report.session_memory, "pending_agent_runs", no_runs)
    monkeypatch.setattr(
        agent_report.session_memory, "unreconstructable_pending_ids", unreconstructable
    )
    monkeypatch.setattr(agent_report.session_memory, "pending_agent_projects", projects)
    await agent_report.run_agent_report_tick(lambda: _Session(events), now=NOW)
    _before(events, "stamp")
    assert ("stamp", 1) in events


async def test_the_agent_report_persist_step_runs_at_the_worker_statement_timeout(
    events, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = SimpleNamespace(
        cfg={"id": "c1"},
        model="m",
        provider="anthropic",
        base="",
        key="k",
        pricing={"input": 1.0, "output": 1.0},
    )

    async def fence_state(*_args: Any, **_kwargs: Any) -> str:
        return "none"

    async def source_turns(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"id": 7, "originClass": "agent"}]

    async def persist(*_args: Any, **_kwargs: Any) -> int:
        events.append(("persist", None))
        return 9

    async def acquire() -> None:
        return None

    async def chain(*_args: Any, **_kwargs: Any) -> list[dict[str, str]]:
        return [candidate.cfg]

    async def settle_with_the_product_write(_sm: Any, *, persist: Any, **_kwargs: Any) -> Any:
        await persist(_Session(events), "report")
        return SimpleNamespace(status="fenced", value=None)

    monkeypatch.setattr(agent_report, "_gates", lambda: True)
    monkeypatch.setattr(agent_report, "build_prompt", lambda _turns: "prompt")
    monkeypatch.setattr(agent_report, "guarded_attempt", settle_with_the_product_write)
    monkeypatch.setattr(agent_report.repository, "fence_state", fence_state)
    monkeypatch.setattr(agent_report.repository, "source_turns", source_turns)
    monkeypatch.setattr(agent_report.repository, "persist", persist)
    monkeypatch.setattr(agent_report.summarizer_config, "get_chain_raw", chain)
    outcome = await agent_report._process(
        lambda: _Session(events),
        user_id="u1",
        run=RUN,
        candidate=candidate,  # type: ignore[arg-type]
        idle_before="2026-12-03T00:00:00Z",
        now=NOW,
        limiter=SimpleNamespace(acquire=acquire),  # type: ignore[arg-type]
    )
    assert outcome == agent_report.PAID
    _before(events, "persist")


async def test_the_fence_settle_statements_keep_the_pool_statement_timeout(
    fence_db, clock, events, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the settle transaction must not raise the statement timeout")

    monkeypatch.setattr(consolidation, "_apply_worker_statement_timeout", forbidden)
    monkeypatch.setattr(agent_report, "_apply_worker_statement_timeout", forbidden)

    async def call() -> str:
        return "digest"

    async def persist(session: Any, _value: str) -> None:
        await session_memory.stamp_agent_report(
            session, user_id=USER, memory_ids=[1], stamp_iso="x"
        )

    outcome = await attempt_guard.guarded_attempt(
        fence_db.sm,
        user_id=USER,
        family=FAMILY,
        subject_key=attempt_fence.subject_key("s1", "a1", "p"),
        max_attempts=1,
        request_prices_usd=[0.25],
        daily_cap_usd=CAP,
        family_share_pct=SHARE,
        call=call,
        candidate_count=1,
        persist=persist,
    )
    assert outcome.status == "completed"
    assert events == [("stamp", 1)]
