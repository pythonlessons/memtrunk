"""An early digest call: what stops its send, what stops its result, and what the log counts.

The call starts before its job is applied. It reads the memory gate again before it reads the facts
and before it sends. A lookup that gives no answer makes no early call. A read that fails in the
later check drops the result, and the job makes the call again.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text, update

from memtrunk_memory.ingestion import (
    consolidation,
    consolidation_memory_gate,
    early_digest,
)
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.ingestion.summarizer import SummarizerUnavailableError
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared.models import MemoryPrincipalProject
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.erase_race_support import erase
from tests.lookahead_support import (
    USAGE,
    VAULT,
    Saying,
    _add_principal,
    _adjudicate,
    _before_the_store_of,
    _project_off,
    _results,
    _seed,
    _settings,
    _stored_fact,
    _two_sessions,
    _user_off,
    _write,
    fake_env,  # noqa: F401
)
from tests.test_consolidation_lookahead import (
    PROJECT,
    USER,
    Trace,
    _capture,
    _drain,
    _install,
    _jobs,
    _spend,
    _store,
)

LOOKUP = "consolidation:known_facts"
SWITCHES = {
    "project": (_project_off, "gate_off"),
    "user": (_user_off, "user_memory_off"),
}
Change = Callable[[], Awaitable[None]]


class Held:
    """The early calls of a run, their slots, and the lookups that they made."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, trace: Trace) -> None:
        self.trace = trace
        self.slots = asyncio.Semaphore(0)
        self.lookups: list[str] = []
        self._monkeypatch = monkeypatch

    def watch_lookups(self) -> None:
        real = consolidation.embed_documents_off_loop

        async def embed(embedder: Any, texts: list[str], *, log_prefix: str) -> Any:
            if log_prefix == LOOKUP and asyncio.current_task() in self.trace.prefetch_tasks:
                self.lookups.append(log_prefix)
            return await real(embedder, texts, log_prefix=log_prefix)

        self._monkeypatch.setattr(consolidation, "embed_documents_off_loop", embed)

    def hold_the_slots(self) -> None:
        """Each early call then waits for ``slots`` of this object."""
        real = consolidation._start_digest_prefetch

        def start(item: Any, limiter: Any, _slots: Any, *args: Any) -> Any:
            return real(item, limiter, self.slots, *args)

        self._monkeypatch.setattr(consolidation, "_start_digest_prefetch", start)


def _switch_while_the_call_waits_for_a_slot(
    held: Held, switch: Change, monkeypatch: pytest.MonkeyPatch
) -> Callable[[int], Awaitable[None]]:
    async def hold(n: int) -> None:
        if n == 0:
            await switch()
            held.slots.release()
            await asyncio.wait({held.trace.prefetch_tasks[0]})

    return hold


def _switch_while_the_call_waits_for_the_limiter(
    held: Held, switch: Change, monkeypatch: pytest.MonkeyPatch
) -> Callable[[int], Awaitable[None]]:
    pending = [switch]

    class Switching(RateLimiter):
        async def acquire(self) -> float:
            if asyncio.current_task() in held.trace.prefetch_tasks and pending:
                await pending.pop()()
            return await super().acquire()

    monkeypatch.setattr(consolidation, "limiter_for", lambda _rate: Switching())

    async def hold(n: int) -> None:
        if n == 0:
            await asyncio.wait({held.trace.prefetch_tasks[0]})

    return hold


WAITS = {
    "slot": _switch_while_the_call_waits_for_a_slot,
    "limiter": _switch_while_the_call_waits_for_the_limiter,
}


@pytest.mark.parametrize("wait", WAITS)
@pytest.mark.parametrize("switch", SWITCHES)
async def test_a_switch_that_goes_off_before_the_send_stops_the_early_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    switch: str,
    wait: str,
) -> None:
    if switch == "user":
        monkeypatch.setenv("AUTH_ENABLED", "true")
    off, reason = SWITCHES[switch]
    trace = Trace()
    async with _store(tmp_path / "m.db", monkeypatch):
        await _settings(2)
        if switch == "user":
            await _add_principal()
        for n in range(2):
            await _capture(USER, n)
        await _stored_fact(1, VAULT)
        held = Held(monkeypatch, trace)
        held.watch_lookups()
        hold = WAITS[wait](held, off, monkeypatch)
        stub = Saying(trace, hold=hold, usage=USAGE)
        _install(monkeypatch, stub, trace)
        if wait == "slot":
            held.hold_the_slots()
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            await _drain()
        jobs, spend = await _jobs(), await _spend()

    assert [n for n, _ in stub.prompts] == [0]
    assert jobs[1][:3] == ("s1", "pending", reason)
    # The call of s0 only. A call that never left this process costs nothing.
    assert spend == pytest.approx(USAGE)
    assert _results(caplog) == []
    # A call that waits for a slot reads no fact and makes no lookup after the switch.
    assert len(held.lookups) == (0 if wait == "slot" else 1)


async def test_a_gate_that_cannot_be_read_sends_nothing_and_costs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    real = consolidation_memory_gate.read_deep_scope

    async def read(*args: Any, **kwargs: Any) -> Any:
        if asyncio.current_task() in trace.prefetch_tasks:
            raise RuntimeError("gate store down")
        return await real(*args, **kwargs)

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 2)
        monkeypatch.setattr(consolidation_memory_gate, "read_deep_scope", read)
        stub = Saying(trace, usage=USAGE)
        _install(monkeypatch, stub, trace)
        await _drain()
        jobs, spend = await _jobs(), await _spend()

    assert [n for n, _ in stub.prompts] == [0]
    assert jobs[1][:3] == ("s1", "pending", "turn_load_error")
    assert spend == pytest.approx(USAGE)


def _raise_in_the_early_lookup(monkeypatch: pytest.MonkeyPatch, trace: Trace) -> None:
    real = session_memory.top_known_facts

    async def top(sm: Any, **kwargs: Any) -> Any:
        if asyncio.current_task() in trace.prefetch_tasks:
            raise RuntimeError("read failed")
        return await real(sm, **kwargs)

    monkeypatch.setattr(session_memory, "top_known_facts", top)


def _no_vector_in_the_early_lookup(monkeypatch: pytest.MonkeyPatch, trace: Trace) -> None:
    real = consolidation.embed_documents_off_loop

    async def embed(embedder: Any, texts: list[str], *, log_prefix: str) -> Any:
        if log_prefix == LOOKUP and asyncio.current_task() in trace.prefetch_tasks:
            return [None]
        return await real(embedder, texts, log_prefix=log_prefix)

    monkeypatch.setattr(consolidation, "embed_documents_off_loop", embed)


def _no_model_in_the_early_lookup(monkeypatch: pytest.MonkeyPatch, trace: Trace) -> None:
    real = consolidation.current_embedder_model

    def model() -> str | None:
        return None if asyncio.current_task() in trace.prefetch_tasks else real()

    monkeypatch.setattr(consolidation, "current_embedder_model", model)


LOOKUP_FAILURES = {
    "ranked-read": _raise_in_the_early_lookup,
    "no-vector": _no_vector_in_the_early_lookup,
    "no-model": _no_model_in_the_early_lookup,
}


@pytest.mark.parametrize("failure", LOOKUP_FAILURES)
async def test_a_lookup_without_an_answer_makes_no_early_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure: str,
) -> None:
    trace = Trace()

    async def hold(n: int) -> None:
        if n == 0:
            await asyncio.wait({trace.prefetch_tasks[0]})

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(3, 2)
        await _stored_fact(1, VAULT)
        LOOKUP_FAILURES[failure](monkeypatch, trace)
        stub = Saying(trace, hold=hold, usage=USAGE)
        _install(monkeypatch, stub, trace)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            assert await _drain() == 3
        jobs, spend = await _jobs(), await _spend()

    assert [known for n, known in stub.prompts if n == 1] == [[VAULT]]
    assert [state[1:3] for state in jobs] == [("done", None)] * 3
    assert spend == pytest.approx(3 * USAGE)
    # The group stays open, so s2 still gets its early call. s1 is no early result.
    assert len(trace.prefetch_tasks) == 2
    assert _results(caplog) == [(1, 0, "")]


def _fail_the_job_read(
    monkeypatch: pytest.MonkeyPatch, trace: Trace, read: str, error: BaseException | None = None
) -> list[str]:
    """Fail one read of the job, before the later calls ("before") or in the store transaction
    ("in-the-transaction"). "no-vector" is the read of a prompt that had no fact."""
    failed: list[str] = []
    owner, name = (
        (early_digest, "facts_of_session")
        if read == "no-vector"
        else (session_memory, "top_known_facts")
    )
    real = getattr(owner, name)

    async def reading(*args: Any, **kwargs: Any) -> Any:
        wanted = read == "no-vector" or (kwargs["session"] is None) is (read == "before")
        if wanted and not failed and asyncio.current_task() not in trace.prefetch_tasks:
            failed.append(read)
            raise error or RuntimeError("read failed")
        return await real(*args, **kwargs)

    monkeypatch.setattr(owner, name, reading)
    return failed


@pytest.mark.parametrize("read", ["before", "in-the-transaction", "no-vector"])
async def test_a_failed_read_of_the_check_drops_the_result_and_calls_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    read: str,
) -> None:
    trace = Trace()
    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 2)
        if read != "no-vector":
            await _stored_fact(1, VAULT)
        failed = _fail_the_job_read(monkeypatch, trace, read)
        stub = Saying(trace, usage=USAGE)
        _adjudicate(monkeypatch)
        _install(monkeypatch, stub, trace)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            assert await _drain() == 2
        jobs, spend = await _jobs(), await _spend()

    assert failed == [read]
    assert len([n for n, _ in stub.prompts if n == 1]) == 2
    assert [state[1:3] for state in jobs] == [("done", None)] * 2
    assert spend == pytest.approx(3 * USAGE)
    assert _results(caplog) == [(0, 1, " read_failed=1")]


async def test_a_cancel_during_the_read_of_the_check_stops_the_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, entered, never = Trace(), asyncio.Event(), asyncio.Event()
    real = session_memory.top_known_facts

    async def top(sm: Any, **kwargs: Any) -> Any:
        if asyncio.current_task() not in trace.prefetch_tasks and not entered.is_set():
            entered.set()
            await never.wait()
        return await real(sm, **kwargs)

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 2)
        await _stored_fact(1, VAULT)
        monkeypatch.setattr(session_memory, "top_known_facts", top)
        stub = Saying(trace, usage=USAGE)
        _install(monkeypatch, stub, trace)
        tick = asyncio.create_task(_drain())
        await entered.wait()
        tick.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tick
        jobs, spend = await _jobs(), await _spend()

    assert len(stub.prompts) == 2
    assert jobs[1][:2] == ("s1", "pending")
    assert spend == pytest.approx(2 * USAGE)


async def _user_off_after_the_call(_ids: list[int]) -> None:
    await _user_off()


async def _project_off_after_the_call(_ids: list[int]) -> None:
    await _project_off()


@pytest.mark.parametrize(
    ("switch", "change"),
    [("project", _project_off_after_the_call), ("user", _user_off_after_the_call)],
)
async def test_a_result_that_the_consent_discards_is_counted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    switch: str,
    change: Callable[[list[int]], Awaitable[None]],
) -> None:
    if switch == "user":
        monkeypatch.setenv("AUTH_ENABLED", "true")

    run = await _two_sessions(
        tmp_path / "m.db",
        monkeypatch,
        caplog,
        change,
        prepare=_add_principal if switch == "user" else None,
    )

    assert run.calls(1) == [[VAULT]]
    assert run.jobs[1][:3] == ("s1", "pending", SWITCHES[switch][1])
    assert run.spend == pytest.approx(2 * USAGE)
    assert run.results == [(0, 1, " consent_discard=1")]


async def test_a_result_that_an_erase_discards_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """s1 has no fact, so the erase changes no fact of its prompt."""
    trace = Trace()

    async def change() -> None:
        await erase(
            get_memory_sessionmaker(), "session", user=USER, project=PROJECT, session_id="s1"
        )

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 2)
        stub = Saying(trace, usage=USAGE)
        _install(monkeypatch, stub, trace)
        _before_the_store_of(monkeypatch, "s1", change)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            await _drain()

    assert len(stub.prompts) == 2
    assert _results(caplog) == [(0, 1, " source_erased=1")]


async def test_a_result_that_the_gate_of_its_job_discards_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The user goes off after the early call and before its job reads the gate."""
    monkeypatch.setenv("AUTH_ENABLED", "true")
    trace = Trace()

    async def hold(n: int) -> None:
        if n == 0:
            await asyncio.wait({trace.prefetch_tasks[0]})
            await _user_off()

    async with _store(tmp_path / "m.db", monkeypatch):
        await _settings(2)
        await _add_principal()
        for n in range(2):
            await _capture(USER, n)
        stub = Saying(trace, hold=hold, usage=USAGE)
        _install(monkeypatch, stub, trace)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            await _drain()
        jobs, spend = await _jobs(), await _spend()

    assert sorted(n for n, _ in stub.prompts) == [0, 1]
    assert jobs[1][:3] == ("s1", "pending", "user_memory_off")
    assert spend == pytest.approx(2 * USAGE)
    assert _results(caplog) == [(0, 1, " consent_discard=1")]


def _two_candidates(monkeypatch: pytest.MonkeyPatch, first: Saying, second: Saying) -> None:
    real = consolidation.resolve_summarizer_for_user

    async def resolve(sm: Any, user_id: str, task: str, **kwargs: Any) -> list[Any]:
        return [first, second] if task == "digest" else await real(sm, user_id, task, **kwargs)

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", resolve)


def _fail_a_gate_read(monkeypatch: pytest.MonkeyPatch, trace: Trace, number: int) -> None:
    """Fail the gate read *number* of the early call. The first one is before the facts, and each
    later one is right before a send."""
    real = consolidation_memory_gate.read_deep_scope
    reads: list[int] = []

    async def read(*args: Any, **kwargs: Any) -> Any:
        if asyncio.current_task() in trace.prefetch_tasks:
            reads.append(len(reads))
            if len(reads) == number:
                raise RuntimeError("gate store down")
        return await real(*args, **kwargs)

    monkeypatch.setattr(consolidation_memory_gate, "read_deep_scope", read)


def _failovers(caplog: pytest.LogCaptureFixture) -> int:
    return sum("summarizer failover" in message for message in caplog.messages)


GATES = {"failed-read": "turn_load_error", "switch-off": "gate_off"}


@pytest.mark.parametrize("gate", GATES)
async def test_a_closed_gate_at_the_send_tries_no_other_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: str,
) -> None:
    trace = Trace()

    async def until_the_early_call_ends(n: int) -> None:
        if n == 0:
            await asyncio.wait({trace.prefetch_tasks[0]})

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 2)
        hold = until_the_early_call_ends
        if gate == "switch-off":
            held = Held(monkeypatch, trace)
            hold = _switch_while_the_call_waits_for_the_limiter(held, _project_off, monkeypatch)
        else:
            _fail_a_gate_read(monkeypatch, trace, 2)
        first, second = Saying(trace, hold=hold, usage=USAGE), Saying(trace, usage=USAGE)
        _install(monkeypatch, first, trace)
        _two_candidates(monkeypatch, first, second)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            await _drain()
        jobs, spend = await _jobs(), await _spend()

    assert [n for n, _ in first.prompts] == [0]
    assert second.prompts == []
    assert jobs[1][:3] == ("s1", "pending", GATES[gate])
    assert spend == pytest.approx(USAGE)
    assert _failovers(caplog) == 0


@pytest.mark.parametrize("gate", GATES)
async def test_a_failed_call_is_charged_one_time_when_the_gate_closes_before_the_next_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gate: str,
) -> None:
    trace = Trace()

    class Failing(Saying):
        """Its early call reports its usage and then fails, after the store of s0."""

        async def digest_session(self, turns: Any, **kwargs: Any) -> dict[str, Any]:
            reply = await super().digest_session(turns, **kwargs)
            if asyncio.current_task() in trace.prefetch_tasks:
                async with asyncio.timeout(60):
                    while ("store_end", 0) not in trace.log:
                        await asyncio.sleep(0.01)
                if gate == "switch-off":
                    await _project_off()
                raise SummarizerUnavailableError("HTTP 503", status=503)
            return reply

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 2)
        if gate == "failed-read":
            _fail_a_gate_read(monkeypatch, trace, 3)
        first, second = Failing(trace, usage=USAGE), Saying(trace, usage=USAGE)
        _install(monkeypatch, first, trace)
        _two_candidates(monkeypatch, first, second)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            await _drain()
        jobs, spend = await _jobs(), await _spend()

    assert sorted(n for n, _ in first.prompts) == [0, 1]
    assert second.prompts == []
    assert jobs[1][:3] == ("s1", "pending", GATES[gate])
    # The call of s0 and the failed call of s1.
    assert spend == pytest.approx(2 * USAGE)
    assert _failovers(caplog) == 1
    assert _results(caplog) == [(0, 1, " consent_discard=1")]


async def test_a_call_that_has_no_slot_is_made_by_its_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No slot is ever free. A job that waited for its early call would stall."""
    trace = Trace()
    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(4, 2, consolidationStallTimeoutSec=15.0)
        stub = Saying(trace, usage=USAGE)
        _install(monkeypatch, stub, trace)
        Held(monkeypatch, trace).hold_the_slots()
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            assert await _drain() == 4
        jobs, spend = await _jobs(), await _spend()

    assert [n for n, _ in stub.prompts] == [0, 1, 2, 3]
    assert [state[1:3] for state in jobs] == [("done", None)] * 4
    assert spend == pytest.approx(4 * USAGE)
    # The group stays open, so each later session still gets an early call. None of them sent.
    assert len(trace.prefetch_tasks) == 3
    assert all(task.cancelled() for task in trace.prefetch_tasks)
    assert _results(caplog) == []


async def test_a_consent_that_is_off_for_one_read_sends_to_no_other_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The consent goes off before the gate read of the first candidate. It is on again before a
    second candidate could read it."""
    trace, reads = Trace(), []
    real = consolidation_memory_gate.read_deep_scope

    async def read(*args: Any, **kwargs: Any) -> Any:
        if asyncio.current_task() not in trace.prefetch_tasks:
            return await real(*args, **kwargs)
        reads.append(len(reads))
        # The first read is before the facts, and the second one is before the first send.
        if len(reads) != 2:
            return await real(*args, **kwargs)
        await _project_off()
        scope = await real(*args, **kwargs)
        await _write(update(MemoryPrincipalProject).values(deepMemoryEnabled=True))
        return scope

    async def hold(n: int) -> None:
        if n == 0:
            await asyncio.wait({trace.prefetch_tasks[0]})

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 2)
        monkeypatch.setattr(consolidation_memory_gate, "read_deep_scope", read)
        first, second = Saying(trace, hold=hold, usage=USAGE), Saying(trace, usage=USAGE)
        _install(monkeypatch, first, trace)
        _two_candidates(monkeypatch, first, second)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            await _drain()
        sent = [n for n, _ in first.prompts], second.prompts
        jobs, spend = await _jobs(), await _spend()
        # The job waits for its time. Make it claimable and run the next tick.
        await _write(text('UPDATE consolidation_job SET "nextAttemptAt" = "createdAt"'))
        assert await _drain() == 1
        later, total = await _jobs(), await _spend()

    assert sent == ([0], [])
    assert jobs[1][:3] == ("s1", "pending", "gate_off")
    assert spend == pytest.approx(USAGE)
    assert _failovers(caplog) == 0
    assert [n for n, _ in first.prompts] == [0, 1] and second.prompts == []
    assert [state[1] for state in later] == ["done", "done"]
    assert total == pytest.approx(2 * USAGE)


async def test_a_cancel_while_the_job_ends_its_early_call_releases_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The early call has no slot. The tick is cancelled while the job waits for that call."""
    trace, ending, release = Trace(), asyncio.Event(), asyncio.Event()

    class SlowToEnd(asyncio.Semaphore):
        """A wait for a slot that does not end at once when it is cancelled."""

        async def acquire(self) -> bool:
            try:
                return await super().acquire()
            except asyncio.CancelledError:
                ending.set()
                await release.wait()
                raise

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 2)
        stub = Saying(trace, usage=USAGE)
        _install(monkeypatch, stub, trace)
        held = Held(monkeypatch, trace)
        held.slots = SlowToEnd(0)
        held.hold_the_slots()
        tick = asyncio.create_task(_drain())
        async with asyncio.timeout(60):
            await ending.wait()
        tick.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await tick
        jobs, spend = await _jobs(), await _spend()

    assert [n for n, _ in stub.prompts] == [0]
    assert [state[:2] for state in jobs] == [("s0", "done"), ("s1", "pending")]
    assert spend == pytest.approx(USAGE)
