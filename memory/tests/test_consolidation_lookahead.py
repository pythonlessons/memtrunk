"""Ordered digest lookahead: the digest calls of one user overlap, the stores stay in claim order.

Every test opens its own throwaway SQLite store and drives real consolidation ticks with a stub
summarizer. The stub records what it sees in an ordering log. No test reads a clock: a blocked
stub waits on an ``asyncio.Event`` and the assertions compare positions in the log.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select, text

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.ingestion import consolidation, summarizer
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.ingestion.spend_meter import (
    SpendBasis,
    SpendMeter,
    current_spend_meter,
    spend_meter_scope,
)
from memtrunk_memory.ingestion.summarizer import SummarizerUnavailableError
from memtrunk_memory.ingestion.summarizer_resolution import resolve_summarizer_for_user
from memtrunk_memory.repositories import digest_spend
from memtrunk_memory.shared import gateway_policy, knob_store
from memtrunk_memory.shared.knob_defaults import MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from tests.settings_support import reset_settings_caches

PROJECT = "/work/lookahead"
USER = hooks_cli.DEFAULT_USER
SHARED_FACT = "The user lives in the city of Vilnius."
REAL_STORE = consolidation._digest_and_store
REAL_START = consolidation._start_digest_prefetch

COMPARED = (
    "id",
    "userId",
    "sessionId",
    "project",
    "tier",
    "role",
    "knowledgeType",
    "content",
    "sourceIds",
    "isLatest",
    "supersededBy",
    "confidence",
    "reinforcements",
)
KNOWN_FACTS_OFF = {"memoryKnownFactsEnabled": False}
KNOWN_FACTS_ON = {"memoryKnownFactsEnabled": True, "memoryKnownFactsK": 20}


def _reset() -> None:
    reset_settings_caches()
    knob_store.reset_for_testing()
    gateway_policy.reset_for_testing()
    summarizer.reset_summarizer_for_testing()
    reset_memory_engine_for_testing()


@pytest.fixture(autouse=True)
def store_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in [n for n in os.environ if n.startswith("MEMORY_SUMMARIZER")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    yield


@contextlib.asynccontextmanager
async def _store(path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite+aiosqlite:///{path}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(path.parent))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    _reset()
    async with hooks_cli.local_memory():
        yield


async def _capture(user: str, n: int, project: str = PROJECT) -> None:
    await hooks_cli.enable_local_deep_memory(user, project)
    ts = f"2020-01-01T00:{n:02d}:00+00:00"
    content = f"I keep {n + 2} bees in the orchard behind the barn."
    _, reply = await hooks_cli.local_transport(user)(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_capture_turn",
                "arguments": {
                    "session_id": f"s{n}",
                    "project": project,
                    "turns": [
                        {"role": "user", "content": content, "turn_id": f"s{n}-u", "ts": ts},
                        {
                            "role": "assistant",
                            "content": f"Noted: {content}",
                            "turn_id": f"s{n}-a",
                            "ts": ts,
                        },
                    ],
                },
            },
        }
    )
    assert "result" in reply, reply
    await hooks_cli.drain_local_enrichment()


async def _seed(sessions: int, settings: dict[str, Any] | None = None) -> None:
    await api.set_memory_settings({"consolidationMaxRequestsPerMinute": 0.0, **(settings or {})})
    for n in range(sessions):
        await _capture(USER, n)


def _session_no(turns: list[dict[str, Any]]) -> int:
    match = re.search(r"keep (\d+) bees", " ".join(str(t.get("content")) for t in turns))
    assert match is not None
    return int(match.group(1)) - 2


def _digest(n: int, known_facts: list[str] | None = None) -> dict[str, Any]:
    facts = [{"text": f"The user keeps {n + 2} bees in the orchard.", "type": "fact"}]
    if n % 3 == 0:
        facts.append({"text": SHARED_FACT, "type": "fact"})
    summary = f"The user talked about keeping {n + 2} bees in the orchard behind the barn."
    if known_facts:
        summary += " Known facts: " + " | ".join(known_facts)
    return {
        "title": f"Bees {n}",
        "summary": summary,
        "key_decisions": [],
        "facts": facts,
        "entities": [{"name": "Orchard", "type": "place"}],
        "relations": [],
        "procedures": [],
    }


@dataclass
class Trace:
    """What the stub and the instrumented store step saw, in the order that it happened."""

    log: list[tuple[str, int]] = field(default_factory=list)
    in_flight: int = 0
    max_in_flight: int = 0
    prefetch_tasks: list[asyncio.Task[Any]] = field(default_factory=list)
    prefetch_in_flight: int = 0
    max_prefetch_in_flight: int = 0
    launched: asyncio.Event = field(default_factory=asyncio.Event)
    launch_goal: int = 0

    def position(self, kind: str, n: int) -> int:
        return self.log.index((kind, n))

    def numbers(self, kind: str) -> list[int]:
        return [n for k, n in self.log if k == kind]


Hold = Callable[[int], Awaitable[None]]


class Stub(summarizer.ApiSummarizer):
    """An LLM-kind summarizer (so the job is charged) that never opens a socket."""

    def __init__(
        self,
        trace: Trace,
        *,
        hold: Hold | None = None,
        fail_on: set[int] | None = None,
        usage: float | None = None,
    ) -> None:
        super().__init__()
        self._trace = trace
        self._hold = hold
        self._fail_on = fail_on or set()
        self._usage = usage

    async def digest_session(
        self,
        turns: list[dict[str, Any]],
        *,
        known_facts: list[str] | None = None,
        progress: Any = None,
    ) -> dict[str, Any]:
        n, trace = _session_no(turns), self._trace
        trace.log.append(("call", n))
        trace.in_flight += 1
        trace.max_in_flight = max(trace.max_in_flight, trace.in_flight)
        ahead = asyncio.current_task() in trace.prefetch_tasks
        trace.prefetch_in_flight += ahead
        trace.max_prefetch_in_flight = max(trace.max_prefetch_in_flight, trace.prefetch_in_flight)
        try:
            if progress is not None:
                await progress("digest")
            if self._hold is not None:
                await self._hold(n)
            if n in self._fail_on:
                raise SummarizerUnavailableError("HTTP 503", status=503)
            if self._usage is not None and (meter := current_spend_meter()) is not None:
                meter.begin_attempt()
                if self._usage >= 0:
                    meter.record_known(self._usage, SpendBasis.GATEWAY_REPORTED)
            return _digest(n, known_facts)
        except asyncio.CancelledError:
            trace.log.append(("cancelled", n))
            raise
        finally:
            trace.in_flight -= 1
            trace.prefetch_in_flight -= ahead


class CountingLimiter(RateLimiter):
    def __init__(self, trace: Trace) -> None:
        super().__init__()
        self._trace = trace

    async def acquire(self) -> float:
        self._trace.log.append(("acquire", len(self._trace.numbers("acquire"))))
        return await super().acquire()


def _install(monkeypatch: pytest.MonkeyPatch, stub: Stub, trace: Trace) -> None:
    real_resolve = resolve_summarizer_for_user

    async def resolve(sm: Any, user_id: str, task: str, **kwargs: Any) -> list[Any]:
        if task == "digest":
            return [stub]
        return await real_resolve(sm, user_id, task, **kwargs)

    async def store(sm: Any, **kwargs: Any) -> Any:
        n = int(kwargs["job"]["sessionId"].removeprefix("s"))
        trace.log.append(("store_start", n))
        try:
            result = await REAL_STORE(sm, **kwargs)
        except BaseException:
            trace.log.append(("store_fail", n))
            raise
        trace.log.append(("store_end", n))
        return result

    def start(*args: Any, **kwargs: Any) -> Any:
        prefetch = REAL_START(*args, **kwargs)
        trace.prefetch_tasks.append(prefetch.task)
        if len(trace.prefetch_tasks) == trace.launch_goal:
            trace.launched.set()
        return prefetch

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", resolve)
    monkeypatch.setattr(consolidation, "_digest_and_store", store)
    monkeypatch.setattr(consolidation, "_start_digest_prefetch", start)


async def _drain() -> int:
    total = 0
    while done := await consolidation.consolidate_working_to_episodic(get_memory_sessionmaker()):
        total += done
    return total


async def _rows() -> list[dict[str, Any]]:
    async with get_memory_sessionmaker()() as session:
        found = (await session.execute(select(SessionMemory).order_by(SessionMemory.id))).scalars()
        return [{column: getattr(row, column) for column in COMPARED} for row in found]


async def _jobs() -> list[tuple[str, str, str | None, int]]:
    async with get_memory_sessionmaker()() as session:
        query = text(
            'SELECT "sessionId", status, "lastDeferReason", deferrals FROM consolidation_job '
            "ORDER BY id"
        )
        return [tuple(row) for row in (await session.execute(query)).all()]  # type: ignore[misc]


async def _spend() -> float:
    bucket_day = datetime.now(UTC).strftime("%Y-%m-%d")
    return await digest_spend.get_daily_cost(
        get_memory_sessionmaker(), user_id=USER, bucket_day=bucket_day
    )


@dataclass
class Outcome:
    rows: list[dict[str, Any]]
    trace: Trace
    spend: float


async def _run(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    lookahead: int,
    sessions: int = 6,
    settings: dict[str, Any] | None = None,
    usage: float | None = None,
    concurrency: int | None = None,
) -> Outcome:
    trace = Trace()
    async with _store(path, monkeypatch):
        await _seed(
            sessions,
            {
                "consolidationLookahead": lookahead,
                "consolidationMaxConcurrency": concurrency or (1 if lookahead == 1 else 5),
                **(settings or KNOWN_FACTS_OFF),
            },
        )
        _install(monkeypatch, Stub(trace, usage=usage), trace)
        assert await _drain() == sessions
        return Outcome(await _rows(), trace, await _spend())


def test_the_setting_defaults_to_the_sequential_run() -> None:
    assert MEMORY_KNOB_DEFAULTS["consolidationLookahead"] == 1
    assert consolidation._QUEUE_DEFAULTS["consolidationLookahead"] == 1


@pytest.mark.parametrize(
    ("stored", "width"), [(1, 1), (4, 4), (8, 8), (9, 8), (500, 8), (0, 1), (-3, 1)]
)
def test_the_width_is_held_between_one_and_eight(stored: int, width: int) -> None:
    assert consolidation._lookahead_for({"consolidationLookahead": stored}) == width


@pytest.mark.parametrize(
    ("enabled", "k", "local"),
    [(False, 20, True), (False, 0, True), (True, 0, True), (True, 20, False)],
)
def test_only_a_prompt_without_known_facts_is_session_local(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, k: int, local: bool
) -> None:
    monkeypatch.setattr(consolidation, "known_facts_enabled", lambda: enabled)
    monkeypatch.setattr(consolidation, "effective_known_facts_k", lambda: k)
    assert consolidation.digest_input_is_session_local() is local


def test_the_groups_keep_the_claim_order_of_their_jobs_and_users() -> None:
    def item(job_id: int, user: str) -> consolidation._Runnable:
        job = {"id": job_id, "userId": user}
        return consolidation._Runnable(job, [], None, [], False, 0.0, None)

    runnable = [item(1, "b"), item(2, "a"), item(3, "b"), item(4, "c"), item(5, "a")]
    groups = consolidation._user_groups(runnable)
    assert [[i.job["id"] for i in g] for g in groups] == [[1, 3], [2, 5], [4]]


async def test_a_relay_drops_reports_until_its_job_is_applied() -> None:
    relay = consolidation._ProgressRelay()
    seen: list[str] = []

    async def sink(phase: str) -> None:
        seen.append(phase)

    await relay("before")
    relay.bind(sink)
    await relay("after")
    assert seen == ["after"]


def test_a_meter_absorbs_the_attempts_that_another_meter_counted() -> None:
    first, second = SpendMeter(), SpendMeter()
    for meter, cost in ((first, 0.25), (second, 0.5)):
        meter.begin_attempt()
        meter.record_known(cost, SpendBasis.GATEWAY_REPORTED)
    second.begin_attempt()
    first.absorb(second)
    assert (first.attempts, first.unknown_attempts, first.known_subtotal) == (3, 1, 0.75)
    assert first.basis_attempts[SpendBasis.GATEWAY_REPORTED] == 2


async def test_the_prefetch_meter_is_its_own_not_the_meter_of_the_creator() -> None:
    trace = Trace()
    item = consolidation._Runnable(
        {"id": 1, "userId": USER},
        [{"role": "user", "content": "I keep 2 bees in the orchard."}],
        None,
        [Stub(trace, usage=0.25)],
        True,
        0.0,
        None,
    )
    with spend_meter_scope() as creator:
        prefetch = consolidation._start_digest_prefetch(item, RateLimiter(), asyncio.Semaphore(1))
        ready = await prefetch.task
    assert creator.attempts == 0
    assert (ready.meter.attempts, ready.meter.known_subtotal) == (1, 0.25)


async def test_a_lookahead_run_stores_what_the_sequential_run_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sequential = await _run(tmp_path / "a" / "m.db", monkeypatch, lookahead=1)
    overlapped = await _run(tmp_path / "b" / "m.db", monkeypatch, lookahead=4)
    assert sequential.rows
    assert any(row["tier"] == "semantic" for row in sequential.rows)
    assert any(row["reinforcements"] > 0 for row in sequential.rows)
    assert overlapped.rows == sequential.rows
    assert sequential.trace.numbers("store_end") == list(range(6))
    assert overlapped.trace.numbers("store_end") == list(range(6))


def _without_ids(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """The rows without the columns that hold row ids, which differ when stores interleave."""
    keep = [c for c in COMPARED if c not in {"id", "sourceIds", "supersededBy"}]
    return sorted((tuple(str(row[c]) for c in keep) for row in rows))


async def test_with_known_facts_on_the_batch_runs_as_it_runs_with_a_lookahead_of_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    groups: list[int] = []

    async def group(*_: Any, **__: Any) -> list[bool]:
        groups.append(1)
        return []

    async def stored_facts(*_: Any, **__: Any) -> tuple[list[str], list[Any]]:
        return ["The user keeps bees."], []

    monkeypatch.setattr(consolidation, "_known_facts_for_digest", stored_facts)
    peaks: list[int] = []
    rows: list[list[tuple[Any, ...]]] = []
    for lookahead in (1, 4):
        monkeypatch.setattr(consolidation, "_process_user_group", group)
        trace = Trace()
        everyone = asyncio.Event()

        async def hold(n: int, trace: Trace = trace, everyone: asyncio.Event = everyone) -> None:
            if trace.in_flight == 3:
                everyone.set()
            await everyone.wait()

        async with _store(tmp_path / f"l{lookahead}" / "m.db", monkeypatch):
            settings = {"consolidationLookahead": lookahead, "consolidationMaxConcurrency": 5}
            await _seed(3, {**settings, **KNOWN_FACTS_ON})
            _install(monkeypatch, Stub(trace, hold=hold), trace)
            with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
                assert await _drain() == 3
            peaks.append(trace.max_in_flight)
            rows.append(_without_ids(await _rows()))
    assert peaks == [3, 3]
    assert rows[0] == rows[1]
    assert any("Known facts:" in str(row) for row in rows[0])
    assert groups == []
    assert sum("consolidationLookahead=4 not applied" in m for m in caplog.messages) == 1


async def test_the_calls_of_one_user_overlap_up_to_the_lookahead_and_never_beyond(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    gates = {n: asyncio.Event() for n in range(6)}
    started = {n: asyncio.Event() for n in range(6)}

    async def hold(n: int) -> None:
        started[n].set()
        await gates[n].wait()

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(6, {"consolidationLookahead": 3, **KNOWN_FACTS_OFF})
        _install(monkeypatch, Stub(trace, hold=hold), trace)
        tick = asyncio.create_task(_drain())
        await asyncio.gather(*(started[n].wait() for n in range(3)))
        assert trace.max_in_flight == 3
        assert ("store_end", 0) not in trace.log
        assert ("call", 3) not in trace.log
        for n in range(6):
            gates[n].set()
        assert await tick == 6
        log = trace.log
        for n in range(3, 6):
            assert log.index(("store_end", n - 3)) < log.index(("call", n))
        assert trace.max_in_flight == 3


async def test_a_lookahead_of_one_keeps_one_call_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = await _run(tmp_path / "m.db", monkeypatch, lookahead=1)
    assert outcome.trace.max_in_flight == 1


async def test_stores_follow_the_claim_order_when_later_calls_finish_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    gates = {n: asyncio.Event() for n in range(4)}
    started = {n: asyncio.Event() for n in range(4)}

    async def hold(n: int) -> None:
        started[n].set()
        await gates[n].wait()

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(4, {"consolidationLookahead": 4, **KNOWN_FACTS_OFF})
        _install(monkeypatch, Stub(trace, hold=hold), trace)
        tick = asyncio.create_task(_drain())
        await asyncio.gather(*(started[n].wait() for n in range(4)))
        for n in (3, 2, 1):
            gates[n].set()
            await asyncio.sleep(0)
        assert ("store_start", 1) not in trace.log
        gates[0].set()
        assert await tick == 4
        assert trace.numbers("store_start") == [0, 1, 2, 3]
        rows = await _rows()
    digests = [row["sessionId"] for row in rows if row["role"] == "summary"]
    assert digests == ["s0", "s1", "s2", "s3"]


async def test_a_failed_prefetch_closes_the_group_and_the_later_jobs_run_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    failed = asyncio.Event()

    async def hold(n: int) -> None:
        if n == 0:
            await failed.wait()
        if n == 1:
            failed.set()

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(5, {"consolidationLookahead": 3, **KNOWN_FACTS_OFF})
        _install(monkeypatch, Stub(trace, hold=hold, fail_on={1}), trace)
        assert await _drain() == 4
        jobs = await _jobs()
        rows = await _rows()
    log = trace.log
    assert sorted(trace.numbers("call")[:3]) == [0, 1, 2]
    assert ("store_fail", 1) in log
    assert log.index(("store_end", 2)) < log.index(("call", 3))
    assert log.index(("store_end", 3)) < log.index(("call", 4))
    assert trace.numbers("store_end") == [0, 2, 3, 4]
    assert jobs == [
        ("s0", "done", None, 0),
        ("s1", "pending", "summarizer_unavailable", 1),
        ("s2", "done", None, 0),
        ("s3", "done", None, 0),
        ("s4", "done", None, 0),
    ]
    assert {row["sessionId"] for row in rows if row["role"] == "summary"} == {
        "s0",
        "s2",
        "s3",
        "s4",
    }


async def test_a_lookahead_run_charges_the_spend_of_the_sequential_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for usage in (0.02, -1.0):
        sequential = await _run(
            tmp_path / f"a{usage}" / "m.db", monkeypatch, lookahead=1, usage=usage
        )
        overlapped = await _run(
            tmp_path / f"b{usage}" / "m.db", monkeypatch, lookahead=4, usage=usage
        )
        assert sequential.spend > 0
        assert overlapped.spend == sequential.spend


async def test_every_prefetched_call_is_paced_by_the_shared_limiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(6, {"consolidationLookahead": 4, **KNOWN_FACTS_OFF})
        _install(monkeypatch, Stub(trace), trace)
        monkeypatch.setattr(consolidation, "limiter_for", lambda _rate: CountingLimiter(trace))
        assert await _drain() == 6
    assert len(trace.numbers("acquire")) == len(trace.numbers("call")) == 6
    seen = 0
    for kind, _ in trace.log:
        seen += {"acquire": 1, "call": -1}.get(kind, 0)
        assert seen >= 0


async def test_users_with_one_job_each_take_the_unchanged_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    groups: list[int] = []
    real_group = consolidation._process_user_group

    async def group(sm: Any, items: list[Any], **kwargs: Any) -> list[bool]:
        groups.append(len(items))
        return await real_group(sm, items, **kwargs)

    monkeypatch.setattr(consolidation, "_process_user_group", group)
    trace = Trace()
    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(0, {"consolidationLookahead": 4, **KNOWN_FACTS_OFF})
        for n, user in enumerate(("user-a", "user-b", "user-c")):
            await _capture(user, n)
        _install(monkeypatch, Stub(trace), trace)
        assert await _drain() == 3
        assert groups == []
        for user, n in (("user-a", 3), ("user-b", 4), ("user-a", 5)):
            await _capture(user, n)
        assert await _drain() == 3
    assert sorted(groups) == [1, 2]


async def test_a_cancelled_tick_cancels_every_call_that_it_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    started = {n: asyncio.Event() for n in range(3)}
    never = asyncio.Event()

    async def hold(n: int) -> None:
        started[n].set()
        await never.wait()

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(3, {"consolidationLookahead": 3, **KNOWN_FACTS_OFF})
        _install(monkeypatch, Stub(trace, hold=hold), trace)
        tick = asyncio.create_task(_drain())
        await asyncio.gather(*(started[n].wait() for n in range(3)))
        tick.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tick
        await asyncio.sleep(0)
    assert sorted(trace.numbers("cancelled")) == [0, 1, 2]
    assert trace.in_flight == 0


class MemoryGate:
    """A stand-in for ``memory_off_verdict`` that flips from inside a stub call.

    It turns a user off, or it makes the read fail like a database error does."""

    def __init__(self) -> None:
        self.off: set[str] = set()
        self.error: Exception | None = None

    async def __call__(self, _sm: Any, user_ids: Any) -> tuple[set[str], Exception | None]:
        if self.error is not None:
            return set(), self.error
        return {u for u in user_ids if u in self.off}, None


async def _memory_off_run(
    path: Path, monkeypatch: pytest.MonkeyPatch, *, lookahead: int, mode: str
) -> tuple[Trace, list[tuple[str, str, str | None, int]], list[dict[str, Any]]]:
    trace, gate, never = Trace(), MemoryGate(), asyncio.Event()
    leaks: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _loop, ctx: leaks.append(ctx))

    async def hold(n: int) -> None:
        if n == 0 and mode == "read_failed":
            gate.error = RuntimeError("gate read failed")
        elif n == 0:
            gate.off.add(USER)
        if n == 1 and mode == "blocked":
            await never.wait()

    monkeypatch.setattr(consolidation, "memory_off_verdict", gate)
    async with _store(path, monkeypatch):
        await _seed(
            5,
            {
                "consolidationLookahead": lookahead,
                "consolidationMaxConcurrency": 1 if lookahead == 1 else 5,
                **KNOWN_FACTS_OFF,
            },
        )
        stub = Stub(trace, hold=hold, fail_on={1} if mode == "failed" else set())
        _install(monkeypatch, stub, trace)
        assert await _drain() == 1
        jobs = await _jobs()
    gc.collect()
    await asyncio.sleep(0)
    return trace, jobs, leaks


@pytest.mark.parametrize("mode", ["blocked", "failed", "read_failed"])
async def test_a_closed_memory_gate_between_jobs_starts_no_later_call_and_leaks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _, sequential_jobs, _ = await _memory_off_run(
        tmp_path / "a" / "m.db", monkeypatch, lookahead=1, mode=mode
    )
    trace, jobs, leaks = await _memory_off_run(
        tmp_path / "b" / "m.db", monkeypatch, lookahead=2, mode=mode
    )
    assert jobs == sequential_jobs
    assert [state[1] for state in jobs] == ["done", "pending", "pending", "pending", "pending"]
    reason = "turn_load_error" if mode == "read_failed" else "user_memory_off"
    assert {state[2] for state in jobs[1:]} == {reason}
    assert sorted(trace.numbers("call")) == [0, 1]
    assert [task for task in trace.prefetch_tasks if not task.done()] == []
    assert len(trace.prefetch_tasks) == 1
    assert leaks == []
    if mode == "blocked":
        assert trace.numbers("cancelled") == [1]


async def test_a_failed_first_job_closes_the_group_and_the_later_jobs_run_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(5, {"consolidationLookahead": 3, **KNOWN_FACTS_OFF})
        _install(monkeypatch, Stub(trace, fail_on={0}), trace)
        assert await _drain() == 4
        jobs = await _jobs()
    log = trace.log
    assert len(trace.prefetch_tasks) == 2
    assert trace.numbers("store_end") == [1, 2, 3, 4]
    assert log.index(("store_end", 2)) < log.index(("call", 3))
    assert log.index(("store_end", 3)) < log.index(("call", 4))
    assert jobs[0] == ("s0", "pending", "summarizer_unavailable", 1)
    assert {state[1] for state in jobs[1:]} == {"done"}


async def _seed_users(users: int, sessions: int, settings: dict[str, Any]) -> None:
    await api.set_memory_settings({"consolidationMaxRequestsPerMinute": 0.0, **settings})
    for user in range(users):
        for n in range(sessions):
            await _capture(f"user-{user}", n)


async def _rows_by_user() -> dict[str, list[tuple[Any, ...]]]:
    rows = await _rows()
    keep = [c for c in COMPARED if c not in {"id", "sourceIds", "supersededBy"}]
    return {
        user: [tuple(str(row[c]) for c in keep) for row in rows if row["userId"] == user]
        for user in sorted({row["userId"] for row in rows})
    }


async def test_one_batch_holds_at_most_lookahead_early_calls_across_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    users, sessions = 4, 4
    reference_trace = Trace()
    async with _store(tmp_path / "a" / "m.db", monkeypatch):
        await _seed_users(
            users,
            sessions,
            {"consolidationLookahead": 1, "consolidationMaxConcurrency": 1, **KNOWN_FACTS_OFF},
        )
        _install(monkeypatch, Stub(reference_trace), reference_trace)
        assert await _drain() == users * sessions
        reference = await _rows_by_user()

    trace, release = Trace(launch_goal=users * 2), asyncio.Event()

    async def hold(_n: int) -> None:
        if asyncio.current_task() in trace.prefetch_tasks:
            await release.wait()

    async with _store(tmp_path / "b" / "m.db", monkeypatch):
        await _seed_users(users, sessions, {"consolidationLookahead": 3, **KNOWN_FACTS_OFF})
        _install(monkeypatch, Stub(trace, hold=hold), trace)
        tick = asyncio.create_task(_drain())
        await trace.launched.wait()
        for _ in range(50):
            await asyncio.sleep(0)
        assert trace.prefetch_in_flight == 3
        release.set()
        assert await tick == users * sessions
        overlapped = await _rows_by_user()
    assert trace.max_prefetch_in_flight == 3
    assert overlapped == reference
    assert all(len(rows) for rows in reference.values())
