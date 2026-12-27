"""Every paid call of a digest reaches the daily spend one time, also when it stores nothing.

The tests drive the real workers with a real ``ApiSummarizer`` over a stub HTTP transport, so the
cost of a reply goes through the real meter. They read the stored ``digest_spend_daily`` row. The
helpers also serve the PostgreSQL case in ``test_memory_retention_pg.py``.
"""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import select, update

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.ingestion import adjudicator, consolidation, summarizer, summarizer_resolution
from memtrunk_memory.ingestion import agent_report_facts as facts_stage
from memtrunk_memory.ingestion import subagent_turn_facts as turns_stage
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.ingestion.spend_meter import SpendMeter, spend_meter_scope
from memtrunk_memory.ingestion.summarizer import ExtractiveSummarizer, build_api_summarizer
from memtrunk_memory.repositories import consolidation_jobs, digest_spend, session_memory
from memtrunk_memory.repositories.erase_guard import SourceErasedError
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    DigestSpendDaily,
    MemoryAttemptFence,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from tests.erase_race_support import (
    AGENT,
    CONSENT,
    ERASED,
    KEPT,
    PROJECT,
    TS,
    USER,
    Sessionmaker,
    add_row,
    allow_deep,
    configure,
    drop_fact,
    seed_fact,
    seed_turns,
)
from tests.erase_race_support import FACT as SHOWN_FACT
from tests.held_call_support import hold_after_the_commit, wait_for_entry
from tests.settings_support import reset_settings_caches

GATEWAY = "http://gateway.test"
DIGEST_COST = 0.5
SMALL_COST = 0.001
ADJUDICATOR_COST = 0.25
DIGEST_ESTIMATE = 0.1
ADJUDICATOR_ESTIMATE = 0.03
STALL_SEC = 6666.0
CEILING_SEC = 7777.0

FACT = "The memory service keeps its own database so that its schema history stays separate."
PROCEDURE = "Run the memory migrations with alembic upgrade head before starting the service."
STORED = "The billing service of the team runs its staging cluster in the Frankfurt region."
DIGEST_HEAD = (
    "<digest><title>Memory service layout</title>"
    "<summary>The session explains the separate memory database and the startup step.</summary>"
    f'<fact type="architecture" confidence="0.8">{FACT}</fact>'
)
DIGEST = DIGEST_HEAD + "</digest>"
DIGEST_WITH_PROCEDURE = f"{DIGEST_HEAD}<procedure>{PROCEDURE}</procedure></digest>"
VERDICT = (
    '<adjudication><verdict pair="1" stored="1" decision="DISTINCT" confidence="0.9"/>'
    "</adjudication>"
)
NOT_A_DIGEST = "I cannot help with that."

Reply = Callable[[], Awaitable[httpx.Response]]


def answer(text: str, cost: float) -> Reply:
    async def reply() -> httpx.Response:
        usage = {"input_tokens": 12, "output_tokens": 30, "cost": cost}
        body = {
            "type": "message",
            "role": "assistant",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
            "usage": usage,
        }
        return httpx.Response(200, json=body)

    return reply


def digest(cost: float = DIGEST_COST, text: str = DIGEST) -> Reply:
    return answer(text, cost)


VERDICT_REPLY = answer(VERDICT, ADJUDICATOR_COST)


def http_error(status: int) -> Reply:
    async def reply() -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "stub refusal"}})

    return reply


def transport_error(error: type[httpx.TransportError]) -> Reply:
    async def reply() -> httpx.Response:
        raise error("stub transport failure")

    return reply


def held(entered: asyncio.Event | None = None, then: Callable[[], None] | None = None) -> Reply:
    """A call that never gets a reply."""

    async def reply() -> httpx.Response:
        if entered is not None:
            entered.set()
        if then is not None:
            then()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    return reply


def after(event: asyncio.Event, then: Reply) -> Reply:
    async def reply() -> httpx.Response:
        await event.wait()
        return await then()

    return reply


def signalling(event: asyncio.Event, then: Reply) -> Reply:
    async def reply() -> httpx.Response:
        response = await then()
        event.set()
        return response

    return reply


class Server:
    """Answers each call with the next reply of its kind. The last reply of a kind repeats."""

    def __init__(self, **replies: list[Reply]) -> None:
        self.replies = replies
        self.calls: list[str] = []
        self.bodies: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        system = str(json.loads(request.content).get("system"))
        if system == adjudicator._ADJUDICATOR_SYSTEM:
            kind = "adjudicator"
        elif system.startswith("Extract durable facts"):
            kind = "facts"
        else:
            kind = "digest"
        self.calls.append(kind)
        self.bodies.append(request.content.decode())
        queue = self.replies[kind]
        return await (queue.pop(0) if len(queue) > 1 else queue[0])()


def model(base_url: str = GATEWAY) -> summarizer.ApiSummarizer:
    return build_api_summarizer(
        provider="anthropic", base_url=base_url, api_key="stub-key", model="claude-haiku-4-5"
    )


def install(
    monkeypatch: pytest.MonkeyPatch,
    server: Server,
    *tasks: str,
    candidate: Any = None,
) -> None:
    """Serve the calls of *tasks* from *server*, and fix both estimates."""
    monkeypatch.setenv("MEMORY_GATEWAY_URL", GATEWAY)
    reset_settings_caches()
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    monkeypatch.setattr(summarizer, "get_http_client", lambda: client)
    served = candidate or model()
    real = summarizer_resolution.resolve_summarizer_for_user

    async def resolve(sm: Any, user_id: str, task: str, **kwargs: Any) -> list[Any]:
        return [served] if task in tasks else await real(sm, user_id, task, **kwargs)

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", resolve)
    monkeypatch.setattr(adjudicator, "resolve_summarizer_for_user", resolve)
    fix_estimates(monkeypatch)


def fix_estimates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        consolidation, "_estimate_digest_cost_usd", lambda *_a, **_k: DIGEST_ESTIMATE
    )
    monkeypatch.setattr(adjudicator, "_estimate_cost_usd", lambda _p: ADJUDICATOR_ESTIMATE)


async def stored_candidate(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch) -> None:
    """One stored fact that every new claim must be adjudicated against."""
    row_id = await add_row(sm, role="fact", tier="semantic", content=STORED, sessionId=None)

    async def nearest(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"id": row_id, "content": STORED, "tier": "semantic", "similarity": 0.8}]

    monkeypatch.setattr(session_memory, "nearest_semantic_facts", nearest)


async def stored_spend(sm: Sessionmaker) -> tuple[float, int] | None:
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    async with sm() as session:
        row = (
            await session.execute(
                select(DigestSpendDaily.costUsd, DigestSpendDaily.digestCount).where(
                    DigestSpendDaily.userId == USER, DigestSpendDaily.bucketDay == day
                )
            )
        ).first()
    return None if row is None else (pytest.approx(row.costUsd), row.digestCount)


def spend_at_each_return(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The stored spend at each moment that a job goes back to the queue. A tick that claims the
    job then must see the spend."""
    seen: list[Any] = []
    for name in ("release", "fail"):

        async def recording(*args: Any, _real: Any = getattr(consolidation_jobs, name), **kw: Any):
            seen.append(await stored_spend(sm))
            return await _real(*args, **kw)

        monkeypatch.setattr(consolidation_jobs, name, recording)
    return seen


async def jobs(sm: Sessionmaker) -> list[tuple[str, str | None]]:
    async with sm() as session:
        rows = await session.scalars(select(ConsolidationJob).order_by(ConsolidationJob.id))
        return [(job.status, job.lastDeferReason) for job in rows]


async def seed(sm: Sessionmaker, session_id: str = ERASED) -> None:
    await seed_turns(sm, session_id=session_id)
    await allow_deep(sm)


async def tick(sm: Sessionmaker) -> int:
    return await consolidation.consolidate_working_to_episodic(sm)


def _fail_with(monkeypatch: pytest.MonkeyPatch, name: str, error: Exception) -> None:
    monkeypatch.setattr(consolidation, name, AsyncMock(side_effect=error))


async def digest_transaction(
    sm: Sessionmaker,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    *,
    server: Server | None = None,
) -> Server:
    """One digest with an adjudicator call. *outcome* can stop its write transaction."""
    server = server or Server(digest=[digest()], adjudicator=[VERDICT_REPLY])
    install(monkeypatch, server, "digest", "adjudicator")
    await seed(sm)
    await stored_candidate(sm, monkeypatch)
    if outcome == "rollback":
        _fail_with(monkeypatch, "require_sources", RuntimeError("store failed"))
    elif outcome == "erased":
        _fail_with(monkeypatch, "require_sources", SourceErasedError("erased"))
    await tick(sm)
    return server


def _consent(monkeypatch: pytest.MonkeyPatch, stage: Any, outcome: str) -> None:
    current = CONSENT if outcome == "commit" else "2000-01-01T00:00:00.000Z"
    monkeypatch.setattr(stage.report_repository, "enrollment", AsyncMock(return_value=current))
    monkeypatch.setattr(stage, "require_sources", AsyncMock())


async def _fence_reservation(sm: Sessionmaker) -> float:
    async with sm() as session:
        return (await session.scalars(select(MemoryAttemptFence.reservationUsd))).one()


async def _always() -> bool:
    return True


def _single_reply() -> Any:
    return SimpleNamespace(complete_single_attempt=AsyncMock(return_value=DIGEST))


async def report_facts_transaction(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> tuple[float, int]:
    install(monkeypatch, Server(adjudicator=[VERDICT_REPLY]), "adjudicator")
    await stored_candidate(sm, monkeypatch)
    await allow_deep(sm)  # The consent of a report stage holds only with Deep memory on.
    monkeypatch.setattr(facts_stage, "agent_report_facts_enabled", lambda: True)
    _consent(monkeypatch, facts_stage, outcome)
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
    status = await facts_stage.extract_report_facts(
        sm, job, summarizer=_single_reply(), eligible=_always, limiter=RateLimiter()
    )
    assert status == ("written" if outcome == "commit" else "ineligible")
    return await _fence_reservation(sm) + ADJUDICATOR_COST, 2


async def turn_facts_transaction(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> tuple[float, int]:
    install(monkeypatch, Server(adjudicator=[VERDICT_REPLY]), "adjudicator")
    ids = await seed_turns(sm, role="assistant")
    await allow_deep(sm)
    await stored_candidate(sm, monkeypatch)
    for name, value in (
        ("subagent_turn_facts_mode", "on"),
        ("subagent_turn_facts_user_ids", [USER]),
        ("subagent_turn_facts_on_share_pct", 100),
        ("subagent_turn_facts_spend_share_pct", 20),
    ):
        monkeypatch.setattr(turns_stage, name, lambda value=value: value)
    _consent(monkeypatch, turns_stage, outcome)
    job = turns_stage.TurnFactsJob(
        user_id=USER,
        project=PROJECT,
        session_id=ERASED,
        agent_id=AGENT,
        report_id=4242,
        turn_ids=ids,
        ts=TS,
        consent=CONSENT,
        model="claude-haiku-4-5",
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )
    status = await turns_stage.run_subagent_turn_facts(
        sm, job, summarizer=_single_reply(), eligible=_always, limiter=RateLimiter()
    )
    assert status == ("written" if outcome == "commit" else "ineligible")
    return await _fence_reservation(sm) + ADJUDICATOR_COST, 2


async def mining_transaction(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> tuple[float, int]:
    server = Server(facts=[answer(FACT, SMALL_COST)], adjudicator=[VERDICT_REPLY])
    install(monkeypatch, server, "facts", "adjudicator")
    await allow_deep(sm)
    await add_row(sm, content="An earlier digest of the memory service.")
    await stored_candidate(sm, monkeypatch)
    if outcome == "rollback":
        _fail_with(monkeypatch, "require_sources", RuntimeError("store failed"))
    digests = await session_memory.get_unconsumed_digests(sm)
    changed = await consolidation.consolidate_episodic_to_semantic(sm, digests)
    assert changed == (1 if outcome == "commit" else 0)
    return 0.005 + ADJUDICATOR_COST, 2  # The fact call costs the floor of the meter.


async def _digest_case(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> tuple[float, int]:
    await digest_transaction(sm, monkeypatch, outcome)
    assert await jobs(sm) == [
        {"commit": ("done", None), "rollback": ("failed", None), "erased": ("pending", None)}[
            outcome
        ]
    ]
    return DIGEST_COST + ADJUDICATOR_COST, 2


TRANSACTIONS = {
    "digest": _digest_case,
    "report_facts": report_facts_transaction,
    "turn_facts": turn_facts_transaction,
    "mining": mining_transaction,
}


@pytest_asyncio.fixture
async def sm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Sessionmaker]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'spend.db'}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    configure(monkeypatch)
    reset_memory_engine_for_testing()
    async with hooks_cli.local_memory():
        await api.set_memory_settings({"consolidationMaxRequestsPerMinute": 0.0})
        try:
            yield get_memory_sessionmaker()
        finally:
            await digest_spend.stop_buffering()


# --- the writers that call the adjudicator ----------------------------------------


@pytest.mark.parametrize("buffered", [False, True], ids=["write-through", "buffered"])
@pytest.mark.parametrize("outcome", ["commit", "rollback"])
@pytest.mark.parametrize("stage", TRANSACTIONS)
async def test_each_writer_charges_its_adjudicator_call_once(
    sm, monkeypatch, stage: str, outcome: str, buffered: bool
) -> None:
    if buffered:
        monkeypatch.setattr(digest_spend, "_FLUSH_INTERVAL_SEC", 3600.0)
        digest_spend.start_buffering(sm)

    cost, count = await TRANSACTIONS[stage](sm, monkeypatch, outcome)
    await digest_spend.stop_buffering()

    assert await stored_spend(sm) == (pytest.approx(cost), count)


async def test_an_erased_digest_charges_each_call_once(sm, monkeypatch) -> None:
    cost, count = await _digest_case(sm, monkeypatch, "erased")

    assert await stored_spend(sm) == (cost, count)


async def test_a_digest_discarded_for_an_erased_shown_fact_charges_each_call_once(
    sm, monkeypatch
) -> None:
    async def erase_then_answer() -> httpx.Response:
        await drop_fact(sm, shown)
        return await digest()()

    server = Server(digest=[erase_then_answer, digest()], adjudicator=[VERDICT_REPLY])
    install(monkeypatch, server, "digest", "adjudicator")
    # The shown fact is of the session of the writer, and a synthesis would roll up its source.
    await api.set_memory_settings({"memorySynthesisEnabled": False})
    shown = await seed_fact(sm, session_id=KEPT)
    await seed(sm, KEPT)
    await stored_candidate(sm, monkeypatch)

    assert await tick(sm) == 0

    assert server.calls == ["digest", "adjudicator"]
    assert SHOWN_FACT in server.bodies[0]
    assert await jobs(sm) == [("pending", None)]
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)

    assert await tick(sm) == 1

    assert server.calls == ["digest", "adjudicator"] * 2
    assert SHOWN_FACT not in server.bodies[2]
    assert await jobs(sm) == [("done", None)]
    assert await stored_spend(sm) == (2 * (DIGEST_COST + ADJUDICATOR_COST), 4)


async def test_the_second_adjudicator_call_of_a_digest_sees_the_first_charge(
    sm, monkeypatch
) -> None:
    await api.set_memory_settings({"dailyDigestSpendCapUsd": 0.2})
    server = Server(digest=[digest(text=DIGEST_WITH_PROCEDURE)], adjudicator=[VERDICT_REPLY])
    _fail_with(monkeypatch, "_ingest_graph", RuntimeError("store failed"))

    await digest_transaction(sm, monkeypatch, "commit", server=server)

    assert server.calls == ["digest", "adjudicator"]
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)


@pytest.mark.parametrize("outcome", ["commit", "rollback"])
async def test_a_failed_adjudicator_call_is_counted_once(sm, monkeypatch, outcome: str) -> None:
    server = Server(digest=[digest(SMALL_COST)], adjudicator=[http_error(500)])

    await digest_transaction(sm, monkeypatch, outcome, server=server)

    charged = 0.005 if outcome == "commit" else SMALL_COST
    assert await stored_spend(sm) == (pytest.approx(charged + ADJUDICATOR_ESTIMATE), 2)


@pytest.mark.parametrize(("given", "attempts"), [(False, 1), (True, 0)], ids=["new", "given"])
def test_an_error_adds_only_a_new_meter_to_the_enclosing_meter(given: bool, attempts: int) -> None:
    with spend_meter_scope() as outer, pytest.raises(LookupError):
        with spend_meter_scope(SpendMeter() if given else None) as inner:
            inner.begin_attempt()
            raise LookupError

    assert outer.attempts == attempts


# --- a digest that stores nothing ------------------------------------------------------------


def deadlines(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], Callable[[], None]]:
    """Return a factory of "expire that deadline of the item now", so no test waits."""
    made: dict[float, asyncio.Timeout] = {}
    real_timeout = asyncio.timeout
    real_settings = consolidation._queue_settings

    def recording(delay: float | None) -> asyncio.Timeout:
        scope = real_timeout(delay)
        made[delay or 0.0] = scope
        return scope

    monkeypatch.setattr(asyncio, "timeout", recording)
    monkeypatch.setattr(
        consolidation,
        "_queue_settings",
        lambda: {
            **real_settings(),
            "consolidationStallTimeoutSec": STALL_SEC,
            "consolidationItemDeadlineMaxSec": CEILING_SEC,
        },
    )

    def expire(delay: float) -> Callable[[], None]:
        return lambda: made[delay].reschedule(asyncio.get_running_loop().time())

    return expire


def two_chunks(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Give each turn its own chunk. The event says that the worker heard of the first chunk."""
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (1, 1))
    reported = asyncio.Event()
    real_report = consolidation._ItemProgress.report

    async def report(self: Any, phase: str) -> None:
        await real_report(self, phase)
        if phase == "digest_chunk":
            reported.set()

    monkeypatch.setattr(consolidation._ItemProgress, "report", report)
    return reported


@pytest.mark.parametrize(
    ("delay", "job"),
    [(STALL_SEC, ("pending", "stalled")), (CEILING_SEC, ("failed", None))],
    ids=["stall", "ceiling"],
)
async def test_a_cut_digest_charges_its_paid_chunk(
    sm, monkeypatch, delay: float, job: tuple[str, str | None]
) -> None:
    expire = deadlines(monkeypatch)
    reported = two_chunks(monkeypatch)
    server = Server(digest=[digest(), after(reported, held(then=expire(delay)))])
    install(monkeypatch, server, "digest")
    await seed(sm)
    returned = spend_at_each_return(sm, monkeypatch)

    assert await tick(sm) == 0

    assert await jobs(sm) == [job]
    assert returned == [(DIGEST_COST, 1)]
    assert await stored_spend(sm) == (DIGEST_COST, 1)


async def test_a_cancelled_digest_charges_its_paid_chunk(sm, monkeypatch) -> None:
    reported = two_chunks(monkeypatch)
    entered = asyncio.Event()
    server = Server(digest=[digest(), after(reported, held(entered))])
    install(monkeypatch, server, "digest")
    await seed(sm)
    returned = spend_at_each_return(sm, monkeypatch)

    running = asyncio.create_task(tick(sm))
    await wait_for_entry(entered, running)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert await jobs(sm) == [("pending", None)]
    assert returned == [(DIGEST_COST, 1)]
    assert await stored_spend(sm) == (DIGEST_COST, 1)


async def _with_a_prior_digest(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session that already holds a window digest, so its next digest makes a synthesis call."""
    monkeypatch.setattr(consolidation, "synthesis_enabled", lambda: True)
    await add_row(sm, content="An earlier window digest of this session.")
    await seed(sm)


async def test_a_stall_inside_the_synthesis_call_is_charged(sm, monkeypatch) -> None:
    expire = deadlines(monkeypatch)
    server = Server(digest=[digest(SMALL_COST), held(then=expire(STALL_SEC))])
    install(monkeypatch, server, "digest", "synthesis")
    await _with_a_prior_digest(sm, monkeypatch)

    assert await tick(sm) == 0

    assert await stored_spend(sm) == (DIGEST_ESTIMATE, 1)


async def test_a_stall_inside_the_adjudicator_call_is_charged(sm, monkeypatch) -> None:
    expire = deadlines(monkeypatch)
    server = Server(digest=[digest(SMALL_COST)], adjudicator=[held(then=expire(STALL_SEC))])

    await digest_transaction(sm, monkeypatch, "commit", server=server)

    assert await jobs(sm) == [("pending", "stalled")]
    assert await stored_spend(sm) == (DIGEST_ESTIMATE, 1)


async def test_a_failed_synthesis_call_is_counted_once_with_its_digest(sm, monkeypatch) -> None:
    server = Server(digest=[digest(SMALL_COST), http_error(500)])
    install(monkeypatch, server, "digest", "synthesis")
    await _with_a_prior_digest(sm, monkeypatch)

    assert await tick(sm) == 1

    assert await stored_spend(sm) == (DIGEST_ESTIMATE, 1)


async def test_a_failed_synthesis_call_of_a_free_digest_is_charged(sm, monkeypatch) -> None:
    server = Server(digest=[http_error(500)])
    install(monkeypatch, server, "synthesis")
    real = consolidation.resolve_summarizer_for_user

    async def resolve(sm_: Any, user_id: str, task: str, **kwargs: Any) -> list[Any]:
        if task == "digest":
            return [ExtractiveSummarizer()]
        return await real(sm_, user_id, task, **kwargs)

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", resolve)
    await _with_a_prior_digest(sm, monkeypatch)

    assert await tick(sm) == 1

    assert server.calls == ["digest"]
    assert await stored_spend(sm) == (0.005, 1)


async def test_a_reply_that_the_parser_refuses_twice_is_charged(sm, monkeypatch) -> None:
    server = Server(digest=[answer(NOT_A_DIGEST, ADJUDICATOR_COST)])
    install(monkeypatch, server, "digest")
    await seed(sm)

    assert await tick(sm) == 0

    assert server.calls == ["digest", "digest"]
    assert await jobs(sm) == [("failed", None)]
    assert await stored_spend(sm) == (2 * ADJUDICATOR_COST, 1)


async def test_a_deferred_digest_is_charged(sm, monkeypatch) -> None:
    install(monkeypatch, Server(digest=[http_error(503)]), "digest")
    await seed(sm)
    returned = spend_at_each_return(sm, monkeypatch)

    assert await tick(sm) == 0

    assert await jobs(sm) == [("pending", "summarizer_unavailable")]
    assert returned == [(DIGEST_ESTIMATE, 1)]
    assert await stored_spend(sm) == (DIGEST_ESTIMATE, 1)


async def test_a_failure_before_any_call_charges_nothing(sm, monkeypatch) -> None:
    server = Server(digest=[digest()])
    install(monkeypatch, server, "digest")
    await seed(sm)
    _fail_with(monkeypatch, "_known_facts_for_digest", RuntimeError("read failed"))

    assert await tick(sm) == 0

    assert server.calls == []
    assert await jobs(sm) == [("failed", None)]
    assert await stored_spend(sm) is None


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout])
async def test_a_call_that_never_got_a_connection_charges_nothing(
    sm, monkeypatch, error: type[httpx.TransportError]
) -> None:
    server = Server(digest=[transport_error(error)])
    install(monkeypatch, server, "digest")
    await seed(sm)

    assert await tick(sm) == 0

    assert server.calls == ["digest"]
    assert await stored_spend(sm) is None


async def test_a_real_refused_connection_charges_nothing(sm, monkeypatch) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    real = consolidation.resolve_summarizer_for_user

    async def resolve(sm_: Any, user_id: str, task: str, **kwargs: Any) -> list[Any]:
        if task == "digest":
            return [model(f"http://127.0.0.1:{port}")]
        return await real(sm_, user_id, task, **kwargs)

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", resolve)
    fix_estimates(monkeypatch)
    await seed(sm)

    assert await tick(sm) == 0

    assert len(await jobs(sm)) == 1
    assert await stored_spend(sm) is None


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ReadError])
async def test_a_sent_call_with_no_reply_is_charged(
    sm, monkeypatch, error: type[httpx.TransportError]
) -> None:
    install(monkeypatch, Server(digest=[transport_error(error)]), "digest")
    await seed(sm)

    assert await tick(sm) == 0

    assert await stored_spend(sm) == (DIGEST_ESTIMATE, 1)


# --- the calls that start ahead of their job -------------------------------------------------


async def _sessions_ahead(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, count: int = 2
) -> list[asyncio.Task]:
    """*count* sessions of one user with that lookahead. Returns the list of the calls ahead."""
    await api.set_memory_settings(
        {"consolidationLookahead": count, "memoryKnownFactsEnabled": False}
    )
    for number in range(count):
        await seed(sm, f"s-{number}")
    ahead: list[asyncio.Task] = []
    real_start = consolidation._start_digest_prefetch

    def start(*args: Any, **kwargs: Any) -> Any:
        prefetch = real_start(*args, **kwargs)
        ahead.append(prefetch.task)
        return prefetch

    monkeypatch.setattr(consolidation, "_start_digest_prefetch", start)
    return ahead


def _by_lane(ahead: list[asyncio.Task], *, inline: Reply, early: Reply) -> Reply:
    async def reply() -> httpx.Response:
        return await (early if asyncio.current_task() in ahead else inline)()

    return reply


async def test_a_call_ahead_that_its_job_stores_is_charged_once(sm, monkeypatch) -> None:
    ahead = await _sessions_ahead(sm, monkeypatch)
    early = digest(ADJUDICATOR_COST)
    install(monkeypatch, Server(digest=[_by_lane(ahead, inline=digest(), early=early)]), "digest")

    assert await tick(sm) == 2

    assert len(ahead) == 1
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)


async def test_a_failed_call_ahead_is_charged(sm, monkeypatch) -> None:
    ahead = await _sessions_ahead(sm, monkeypatch)
    refused = answer(NOT_A_DIGEST, ADJUDICATOR_COST)
    install(monkeypatch, Server(digest=[_by_lane(ahead, inline=digest(), early=refused)]), "digest")

    assert await tick(sm) == 1

    assert len(ahead) == 1
    assert await stored_spend(sm) == (DIGEST_COST + 2 * ADJUDICATOR_COST, 2)


def close_the_gate_after_the_first_store(monkeypatch: pytest.MonkeyPatch) -> None:
    stored: list[int] = []
    real_store = consolidation._digest_and_store

    async def store(*args: Any, **kwargs: Any) -> Any:
        result = await real_store(*args, **kwargs)
        stored.append(1)
        return result

    async def gate(_sm: Any, user_ids: Any) -> tuple[set[str], None]:
        return (set(user_ids) if stored else set()), None

    monkeypatch.setattr(consolidation, "_digest_and_store", store)
    monkeypatch.setattr(consolidation, "memory_off_verdict", gate)


@pytest.mark.parametrize("state", ["answered", "in-flight"])
async def test_a_call_ahead_of_a_job_that_the_memory_gate_stops_is_charged(
    sm, monkeypatch, state: str
) -> None:
    ahead = await _sessions_ahead(sm, monkeypatch)
    reached = asyncio.Event()
    early = signalling(reached, digest(ADJUDICATOR_COST)) if state == "answered" else held(reached)
    server = Server(digest=[_by_lane(ahead, inline=after(reached, digest()), early=early)])
    install(monkeypatch, server, "digest")
    close_the_gate_after_the_first_store(monkeypatch)
    returned = spend_at_each_return(sm, monkeypatch)

    assert await tick(sm) == 1

    assert await jobs(sm) == [("done", None), ("pending", "user_memory_off")]
    early_cost = ADJUDICATOR_COST if state == "answered" else DIGEST_ESTIMATE
    assert returned == [(DIGEST_COST + early_cost, 2)]
    assert await stored_spend(sm) == (DIGEST_COST + early_cost, 2)


async def test_a_call_ahead_that_no_job_used_is_charged(sm, monkeypatch) -> None:
    ahead = await _sessions_ahead(sm, monkeypatch)
    paid, entered = asyncio.Event(), asyncio.Event()
    early = signalling(paid, digest(ADJUDICATOR_COST))
    inline = after(paid, held(entered))
    install(monkeypatch, Server(digest=[_by_lane(ahead, inline=inline, early=early)]), "digest")

    running = asyncio.create_task(tick(sm))
    await wait_for_entry(entered, running)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert await stored_spend(sm) == (DIGEST_ESTIMATE + ADJUDICATOR_COST, 2)


async def test_every_call_ahead_that_no_job_used_is_charged(sm, monkeypatch) -> None:
    ahead = await _sessions_ahead(sm, monkeypatch, 3)
    paid, entered = asyncio.Event(), asyncio.Event()
    answered: list[int] = []

    async def early() -> httpx.Response:
        response = await digest(ADJUDICATOR_COST)()
        answered.append(1)
        if len(answered) == 2:
            paid.set()
        return response

    inline = after(paid, held(entered))
    install(monkeypatch, Server(digest=[_by_lane(ahead, inline=inline, early=early)]), "digest")

    running = asyncio.create_task(tick(sm))
    await wait_for_entry(entered, running)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert len(ahead) == 2
    assert await stored_spend(sm) == (DIGEST_ESTIMATE + 2 * ADJUDICATOR_COST, 3)


async def test_a_call_ahead_of_a_job_cancelled_at_its_gate_is_charged(sm, monkeypatch) -> None:
    ahead = await _sessions_ahead(sm, monkeypatch)
    paid, at_the_gate = asyncio.Event(), asyncio.Event()
    early = signalling(paid, digest(ADJUDICATOR_COST))
    server = Server(digest=[_by_lane(ahead, inline=after(paid, digest()), early=early)])
    install(monkeypatch, server, "digest")
    stored: list[int] = []
    real_store = consolidation._digest_and_store

    async def store(*args: Any, **kwargs: Any) -> Any:
        result = await real_store(*args, **kwargs)
        stored.append(1)
        return result

    async def gate(_sm: Any, _user_ids: Any) -> tuple[set[str], None]:
        if stored:
            at_the_gate.set()
            await asyncio.Event().wait()
        return set(), None

    monkeypatch.setattr(consolidation, "_digest_and_store", store)
    monkeypatch.setattr(consolidation, "memory_off_verdict", gate)

    running = asyncio.create_task(tick(sm))
    await at_the_gate.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)


# --- the cap and a failed charge write -------------------------------------------------------


async def test_the_fallback_summarizer_stops_at_its_cap_after_failed_paid_digests(
    sm, monkeypatch
) -> None:
    server = Server(digest=[answer(NOT_A_DIGEST, ADJUDICATOR_COST)])
    fallback = summarizer_resolution._Fallback(model(), 0.4)

    async def entitled(*_args: Any) -> Any:
        return fallback

    install(monkeypatch, server)
    monkeypatch.setattr(summarizer_resolution, "get_summarizer", ExtractiveSummarizer)
    monkeypatch.setattr(summarizer_resolution, "_entitled_fallback", entitled)
    await seed(sm)

    assert await tick(sm) == 0
    async with sm() as session, session.begin():
        await session.execute(update(ConsolidationJob).values(nextAttemptAt=None))
    await tick(sm)

    assert server.calls == ["digest", "digest"]
    assert await stored_spend(sm) == (2 * ADJUDICATOR_COST, 1)


@pytest.mark.parametrize("outcome", ["commit", "rollback"])
async def test_a_failed_charge_write_leaves_the_job_outcome(sm, monkeypatch, outcome: str) -> None:
    write = AsyncMock(side_effect=OSError("disk"))
    monkeypatch.setattr(digest_spend, "_upsert", write)

    await digest_transaction(sm, monkeypatch, outcome)

    assert write.await_count == 2
    assert await jobs(sm) == [("done", None) if outcome == "commit" else ("failed", None)]
    async with sm() as session:
        job = (await session.scalars(select(ConsolidationJob))).one()
        summaries = await session.scalars(
            select(SessionMemory.id).where(SessionMemory.role == "summary")
        )
        assert len(list(summaries)) == (1 if outcome == "commit" else 0)
    assert job.lastError == (None if outcome == "commit" else "RuntimeError")
    assert await stored_spend(sm) is None
    assert digest_spend._pending == {}


# --- a cancel or a deadline during the write of a charge --------------------------------------


def hold_a_charge_write(
    monkeypatch: pytest.MonkeyPatch, nth: int = 1, then: Callable[[], None] | None = None
) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the *nth* write of a charge between the two events. *then* runs while it is held."""
    entered, release = asyncio.Event(), asyncio.Event()
    real = digest_spend._upsert
    writes: list[int] = []

    async def upsert(*args: Any) -> None:
        writes.append(1)
        if len(writes) == nth:
            entered.set()
            if then is not None:
                then()
            await release.wait()
        await real(*args)

    monkeypatch.setattr(digest_spend, "_upsert", upsert)
    return entered, release


async def cancel_during_the_write(
    sm: Sessionmaker, entered: asyncio.Event, release: asyncio.Event
) -> None:
    """Run one tick and cancel it while it is held at *entered*."""
    running = asyncio.create_task(tick(sm))
    await wait_for_entry(entered, running)
    running.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await running


async def _a_digest_with_an_adjudicator_call(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch
) -> AsyncMock:
    """A digest that calls the adjudicator. One counted failure would dead-letter its job.
    Returns the mock of the notification."""
    server = Server(digest=[digest()], adjudicator=[VERDICT_REPLY])
    install(monkeypatch, server, "digest", "adjudicator")
    await seed(sm)
    await stored_candidate(sm, monkeypatch)
    real_settings = consolidation._queue_settings
    monkeypatch.setattr(
        consolidation,
        "_queue_settings",
        lambda: {**real_settings(), "consolidationDeadLetterThreshold": 1},
    )
    event = AsyncMock()
    monkeypatch.setattr(consolidation, "emit_memory_event", event)
    return event


async def test_a_cancel_after_the_commit_leaves_the_job_done(sm, monkeypatch) -> None:
    event = await _a_digest_with_an_adjudicator_call(sm, monkeypatch)
    entered, release = hold_after_the_commit(monkeypatch)

    await cancel_during_the_write(sm, entered, release)

    assert await jobs(sm) == [("done", None)]
    event.assert_not_awaited()
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)


@pytest.mark.parametrize(
    ("delay", "free_stalls"),
    [(STALL_SEC, 2), (STALL_SEC, 0), (CEILING_SEC, 2)],
    ids=["stall", "counted-stall", "ceiling"],
)
async def test_a_deadline_after_the_commit_leaves_the_job_done(
    sm, monkeypatch, delay: float, free_stalls: int
) -> None:
    expire = deadlines(monkeypatch)
    event = await _a_digest_with_an_adjudicator_call(sm, monkeypatch)
    monkeypatch.setattr(consolidation, "_STALL_MAX_FREE_DEFERS", free_stalls)
    returned = spend_at_each_return(sm, monkeypatch)
    entered, release = hold_after_the_commit(monkeypatch, then=expire(delay))

    running = asyncio.create_task(tick(sm))
    await wait_for_entry(entered, running)
    for _ in range(3):
        await asyncio.sleep(0)
    release.set()
    await running

    assert len(returned) == 1
    assert await jobs(sm) == [("done", None)]
    event.assert_not_awaited()
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)


async def test_a_cancel_during_the_charge_of_a_stored_digest_keeps_the_charge(
    sm, monkeypatch
) -> None:
    install(monkeypatch, Server(digest=[digest()]), "digest")
    await seed(sm)
    entered, release = hold_a_charge_write(monkeypatch)

    await cancel_during_the_write(sm, entered, release)

    assert await jobs(sm) == [("done", None)]
    assert await stored_spend(sm) == (DIGEST_COST, 1)


async def test_a_cancel_during_the_charge_of_a_failed_digest_releases_the_job(
    sm, monkeypatch
) -> None:
    install(monkeypatch, Server(digest=[http_error(503)]), "digest")
    await seed(sm)
    entered, release = hold_a_charge_write(monkeypatch)

    await cancel_during_the_write(sm, entered, release)

    assert await jobs(sm) == [("pending", None)]
    assert await stored_spend(sm) == (DIGEST_ESTIMATE, 1)


async def test_a_cancel_during_the_charge_of_a_gated_call_ahead_releases_the_job(
    sm, monkeypatch
) -> None:
    ahead = await _sessions_ahead(sm, monkeypatch)
    paid = asyncio.Event()
    early = signalling(paid, digest(ADJUDICATOR_COST))
    server = Server(digest=[_by_lane(ahead, inline=after(paid, digest()), early=early)])
    install(monkeypatch, server, "digest")
    close_the_gate_after_the_first_store(monkeypatch)
    entered, release = hold_a_charge_write(monkeypatch, nth=2)

    await cancel_during_the_write(sm, entered, release)

    assert await jobs(sm) == [("done", None), ("pending", None)]
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)


async def test_a_cancel_during_the_synthesis_charge_keeps_the_charge(sm, monkeypatch) -> None:
    server = Server(digest=[digest(), digest(ADJUDICATOR_COST)])
    install(monkeypatch, server, "digest", "synthesis")
    await _with_a_prior_digest(sm, monkeypatch)
    entered, release = hold_a_charge_write(monkeypatch)

    await cancel_during_the_write(sm, entered, release)

    assert await jobs(sm) == [("pending", None)]
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)
