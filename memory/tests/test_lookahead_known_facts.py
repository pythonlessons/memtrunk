"""The digest lookahead with known facts on: an early call is checked before it is stored.

A prompt shows the current facts of its own session. A digest of an earlier session can correct
such a fact. So a call that starts early can show a fact that the sequential run does not show. The
stub records each prompt, and its digest text holds the known facts of its prompt. No test reads a
clock. A wait has a limit only so that a run without overlap fails and does not hang.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import re
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import delete, text, update

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.summarizer import FakeSummarizer, _xml_blocks
from memtrunk_memory.repositories import consolidation_jobs, digest_spend
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryPrincipal,
    MemoryPrincipalProject,
    SessionMemory,
)
from memtrunk_memory.shared.platform.clock import now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.dedup_sweep_support import stored_refs
from tests.erase_race_support import erase
from tests.restated_support import fact
from tests.test_consolidation_lookahead import (
    PROJECT,
    USER,
    Hold,
    Stub,
    Trace,
    _capture,
    _drain,
    _install,
    _jobs,
    _rows,
    _session_no,
    _spend,
    _store,
)

PORT_4000 = "The deploy port of the billing service is 4000"
PORT_5000 = "The deploy port of the billing service is now 5000"
VAULT = "The billing service keeps its invoices in the north vault."
SOUTH_VAULT = "The billing service keeps its invoices in the south vault."
ORCHARD = "The orchard behind the barn has bees."
NEW_NOTE = "The beekeeper of the second session wears a hat."
OTHER_PROJECT = "/work/lookahead-other"
# What the stub reports for one call, so the stored spend counts the paid calls.
USAGE = 0.02
CEILING_SEC = 1234.0
WAIT_LIMIT_SEC = 5
RESULTS = re.compile(r"early digest results: used=(\d+) dropped=(\d+)(.*)")


@pytest.fixture(autouse=True)
def fake_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    reset_models_for_testing()
    yield
    reset_models_for_testing()


class Saying(Stub):
    """The stub of the lookahead tests. It keeps each prompt and states the facts of *says*."""

    def __init__(
        self, trace: Trace, says: dict[int, list[str]] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(trace, **kwargs)
        self.says = says or {}
        self.prompts: list[tuple[int, list[str]]] = []

    async def digest_session(
        self,
        turns: list[dict[str, Any]],
        *,
        known_facts: list[str] | None = None,
        progress: Any = None,
    ) -> dict[str, Any]:
        n = _session_no(turns)
        self.prompts.append((n, list(known_facts or [])))
        reply = await super().digest_session(turns, known_facts=known_facts, progress=progress)
        reply["facts"] += [{"text": said, "type": "fact"} for said in self.says.get(n, [])]
        return reply

    def stored_prompts(self) -> dict[int, list[str]]:
        """The known facts of the last prompt of each session, which made the stored digest."""
        return dict(self.prompts)


async def _settings(lookahead: int, **extra: Any) -> None:
    await api.set_memory_settings(
        {
            "consolidationMaxRequestsPerMinute": 0.0,
            "consolidationMaxConcurrency": 1,
            "consolidationLookahead": lookahead,
            "memoryKnownFactsEnabled": True,
            "memoryKnownFactsK": 20,
            "memoryDedupAdjudicatorEnabled": True,
            **extra,
        }
    )


async def _seed(sessions: int, lookahead: int, /, **extra: Any) -> None:
    await _settings(lookahead, **extra)
    for n in range(sessions):
        await _capture(USER, n)


async def _stored_fact(n: int, content: str, **fields: Any) -> int:
    values: dict[str, Any] = {"userId": USER, "project": PROJECT, "sessionId": f"s{n}"}
    return await fact(get_memory_sessionmaker(), content, **(values | fields))


def _adjudicate(monkeypatch: pytest.MonkeyPatch, calls: list[str] | None = None) -> None:
    """A claim with "is now" corrects the first stored fact of its pair. All others stay."""

    async def complete(_self: Any, _system: str, prompt: str, *, max_tokens: int) -> str:
        if calls is not None:
            calls.append(prompt)
        verdicts = [
            f'<verdict pair="{attrs["index"]}" stored="{stored_refs(body)[0]}" '
            f'decision="{"CORRECTION" if " is now " in _new_claim(body) else "DISTINCT"}" '
            'confidence="0.99"/>'
            for attrs, body in _xml_blocks(prompt, "pair")
        ]
        return "<adjudication>\n" + "\n".join(verdicts) + "\n</adjudication>"

    monkeypatch.setattr(FakeSummarizer, "complete_adjudication", complete)


def _new_claim(pair_body: str) -> str:
    return _xml_blocks(pair_body, "new_claim")[0][1]


async def _bounded_wait(event: asyncio.Event) -> None:
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(event.wait(), WAIT_LIMIT_SEC)


def _until_session_called(trace: Trace, waiting: int, called: int, lookahead: int) -> Hold:
    """Above a lookahead of 1, hold the call of session *waiting* until session *called* called,
    so the call of *called* starts before the store of *waiting*."""
    reached = asyncio.Event()

    async def hold(n: int) -> None:
        if n == called:
            reached.set()
        if n == waiting and lookahead > 1:
            await _bounded_wait(reached)

    return hold


async def _correction_run(
    path: Path, monkeypatch: pytest.MonkeyPatch, *, lookahead: int
) -> tuple[Saying, list[dict[str, Any]], list[str]]:
    """Session s0 corrects a fact of session s1 in one batch. s0 is first in claim order."""
    trace, adjudications = Trace(), []
    async with _store(path, monkeypatch):
        await _seed(2, lookahead)
        await _stored_fact(1, PORT_4000)
        await _stored_fact(1, VAULT)
        _adjudicate(monkeypatch, adjudications)
        hold = _until_session_called(trace, 0, 1, lookahead)
        stub = Saying(trace, {0: [PORT_5000]}, hold=hold)
        _install(monkeypatch, stub, trace)
        assert await _drain() == 2
        return stub, await _rows(), adjudications


async def test_a_correction_of_an_earlier_session_gives_the_stored_result_of_the_sequential_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sequential, rows, _ = await _correction_run(tmp_path / "a" / "m.db", monkeypatch, lookahead=1)
    overlapped, early_rows, _ = await _correction_run(
        tmp_path / "b" / "m.db", monkeypatch, lookahead=4
    )

    closed = {r["content"]: r["isLatest"] for r in rows}
    assert (closed[PORT_4000], closed[PORT_5000]) == (False, True)
    assert sequential.stored_prompts()[1] == [VAULT]
    assert overlapped.stored_prompts() == sequential.stored_prompts()
    assert early_rows == rows


async def test_with_known_facts_on_the_calls_of_different_sessions_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trace, everyone = Trace(), asyncio.Event()

    async def hold(_n: int) -> None:
        if trace.in_flight == 4:
            everyone.set()
        await _bounded_wait(everyone)

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(4, 4)
        for n in range(4):
            await _stored_fact(n, f"The shed number of session {n} is {n}.")
        stub = Saying(trace, hold=hold)
        _install(monkeypatch, stub, trace)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            assert await _drain() == 4

    assert trace.max_in_flight == 4
    assert stub.stored_prompts() == {
        n: [f"The shed number of session {n} is {n}."] for n in range(4)
    }
    # No fact changed, so no result is dropped and no call is made twice.
    assert len(stub.prompts) == 4
    assert _results(caplog) == [(3, 0, "")]


def _results(caplog: pytest.LogCaptureFixture) -> list[tuple[int, int, str]]:
    """(used, dropped, reasons) of each batch that logged its early results."""
    found = [match for message in caplog.messages if (match := RESULTS.search(message))]
    return [
        (int(used), int(dropped), reasons) for used, dropped, reasons in (m.groups() for m in found)
    ]


async def _delete_fact(fact_id: int) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId == fact_id))
        await session.execute(delete(SessionMemory).where(SessionMemory.id == fact_id))


async def _write(statement: Any) -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        await session.execute(statement)


async def _project_off() -> None:
    await _write(
        update(MemoryPrincipalProject)
        .where(MemoryPrincipalProject.userId == USER, MemoryPrincipalProject.project == PROJECT)
        .values(deepMemoryEnabled=False)
    )


async def _user_off() -> None:
    await _write(
        update(MemoryPrincipal)
        .where(MemoryPrincipal.userId == USER)
        .values(memorySelfEnabled=False)
    )


async def _add_principal() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        session.add(
            MemoryPrincipal(
                userId=USER,
                enabled=True,
                memoryEnabled=True,
                memorySelfEnabled=True,
                memoryAdminEnabled=True,
                sessionContentOptIn=True,
                agentMemoryOptInAt="2019-01-01T00:00:00.000Z",
                syncedAt=now_iso(),
            )
        )


Change = Callable[[list[int]], Awaitable[None]]


def _before_the_store_of(
    monkeypatch: pytest.MonkeyPatch, session_id: str, change: Callable[[], Awaitable[None]]
) -> None:
    """Run *change* after the early call of *session_id* returned and before its job applies it.
    The job of the session before it in claim order is stored then."""
    real = consolidation._digest_and_store
    pending = [change]

    async def store(sm: Any, **kwargs: Any) -> Any:
        if kwargs["job"]["sessionId"] == session_id and pending:
            if (prefetched := kwargs["prefetched"]) is not None:
                await asyncio.wait({prefetched.task})
            await pending.pop()()
        return await real(sm, **kwargs)

    monkeypatch.setattr(consolidation, "_digest_and_store", store)


def _in_the_plan_of(
    monkeypatch: pytest.MonkeyPatch, session_id: str, change: Callable[[], Awaitable[None]]
) -> None:
    """Run *change* after the check before the later calls and before the write transaction."""
    real = consolidation.plan_tiers
    pending = [change]

    async def plan(*args: Any, **kwargs: Any) -> Any:
        plans = await real(*args, **kwargs)
        if kwargs["source_session_id"] == session_id and pending:
            await pending.pop()()
        return plans

    monkeypatch.setattr(consolidation, "plan_tiers", plan)


WHERE = {"before-the-job": _before_the_store_of, "in-the-plan": _in_the_plan_of}


@dataclass
class Run:
    stub: Saying
    jobs: list[tuple[str, str, str | None, int]]
    spend: float
    rows: list[dict[str, Any]]
    adjudications: list[str]
    results: list[tuple[int, int, str]]

    def calls(self, n: int) -> list[list[str]]:
        """The known facts of each digest call of session *n*."""
        return [known for session, known in self.stub.prompts if session == n]

    def derived(self, session_id: str) -> list[str]:
        return [
            row["content"]
            for row in self.rows
            if row["sessionId"] == session_id and row["role"] == "summary"
        ]


async def _two_sessions(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    change: Change,
    *,
    where: str = "before-the-job",
    facts: tuple[str, ...] = (VAULT,),
    prepare: Callable[[], Awaitable[None]] | None = None,
    usage: float = USAGE,
    **settings: Any,
) -> Run:
    """s0 and s1 of one user with a lookahead of 4. s1 holds *facts*, and *change* gets their ids
    at the point *where* of the job of s1, whose call started early."""
    trace, adjudications = Trace(), []
    async with _store(path, monkeypatch):
        await _settings(4, **settings)
        if prepare is not None:
            await prepare()
        for n in range(2):
            await _capture(USER, n)
        ids = [await _stored_fact(1, content) for content in facts]
        _adjudicate(monkeypatch, adjudications)
        stub = Saying(trace, usage=usage)
        _install(monkeypatch, stub, trace)

        async def changed() -> None:
            await change(ids)

        WHERE[where](monkeypatch, "s1", changed)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            await _drain()
        return Run(
            stub, await _jobs(), await _spend(), await _rows(), adjudications, _results(caplog)
        )


async def _add_note(_ids: list[int]) -> None:
    await _stored_fact(1, NEW_NOTE)


async def _delete_first(ids: list[int]) -> None:
    await _delete_fact(ids[0])


async def _reword_first(ids: list[int]) -> None:
    await _write(
        update(SessionMemory).where(SessionMemory.id == ids[0]).values(content=SOUTH_VAULT)
    )


async def _swap_vectors(ids: list[int]) -> None:
    """The same two facts then rank in the other order."""
    async with get_memory_sessionmaker()() as session, session.begin():
        first, second = [await session.get(SessionMemory, fact_id) for fact_id in ids]
        first.embedding, second.embedding = second.embedding, first.embedding


CHANGES = {
    "new-fact": (_add_note, (VAULT,), [VAULT], {VAULT, NEW_NOTE}),
    "missing-fact": (_delete_first, (VAULT,), [VAULT], set()),
    "other-text": (_reword_first, (VAULT,), [VAULT], {SOUTH_VAULT}),
    "other-order": (_swap_vectors, (ORCHARD, VAULT), [ORCHARD, VAULT], {ORCHARD, VAULT}),
}


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("case", CHANGES)
async def test_an_early_result_with_old_facts_is_dropped_and_the_call_is_made_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
    where: str,
) -> None:
    change, facts, early, now = CHANGES[case]

    run = await _two_sessions(
        tmp_path / "m.db", monkeypatch, caplog, change, where=where, facts=facts
    )

    first, second = run.calls(1)
    assert first == early
    assert second != first and set(second) == now
    (stored,) = run.derived("s1")
    assert stored.partition(" Known facts: ")[2] == " | ".join(second)
    assert [state[1] for state in run.jobs] == ["done", "done"]
    # The call of s0, the dropped early call and the second call, each charged one time.
    assert run.spend == pytest.approx(3 * USAGE)
    assert run.results == [(0, 1, " facts_changed=1")]
    # The check before the later calls drops the result before it pays the adjudicator.
    claims = [
        claim
        for prompt in run.adjudications
        for _, claim in _xml_blocks(prompt, "new_claim")
        if "keeps 3 bees" in claim
    ]
    assert len(claims) == (1 if where == "before-the-job" else 2)


async def test_a_first_fact_of_the_session_drops_a_result_that_had_no_fact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    run = await _two_sessions(
        tmp_path / "m.db", monkeypatch, caplog, _add_note, where="in-the-plan", facts=()
    )

    assert run.calls(1) == [[], [NEW_NOTE]]
    assert run.results == [(0, 1, " no_query_vector=1")]


async def test_another_embedding_model_drops_the_early_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def change(_ids: list[int]) -> None:
        monkeypatch.setattr(consolidation, "current_embedder_model", lambda: "a-new-model")

    run = await _two_sessions(tmp_path / "m.db", monkeypatch, caplog, change)

    assert run.calls(1) == [[VAULT], []]
    assert run.results == [(0, 1, " embedding_model_changed=1")]


@pytest.mark.parametrize("where", WHERE)
async def test_an_erase_of_the_session_stores_nothing_and_makes_no_second_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    where: str,
) -> None:
    async def change(_ids: list[int]) -> None:
        await erase(
            get_memory_sessionmaker(), "session", user=USER, project=PROJECT, session_id="s1"
        )

    run = await _two_sessions(tmp_path / "m.db", monkeypatch, caplog, change, where=where)

    assert run.calls(1) == [[VAULT]]
    assert [row for row in run.rows if row["sessionId"] == "s1"] == []
    assert run.spend == pytest.approx(2 * USAGE)


@pytest.mark.parametrize("switch", ["project", "user"])
async def test_a_switch_that_goes_off_stops_the_second_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    switch: str,
) -> None:
    if switch == "user":
        monkeypatch.setenv("AUTH_ENABLED", "true")

    async def change(ids: list[int]) -> None:
        await (_project_off() if switch == "project" else _user_off())
        await _add_note(ids)

    run = await _two_sessions(
        tmp_path / "m.db",
        monkeypatch,
        caplog,
        change,
        prepare=_add_principal if switch == "user" else None,
    )

    assert run.calls(1) == [[VAULT]]
    assert run.derived("s1") == []
    assert run.spend == pytest.approx(2 * USAGE)
    reason = "gate_off" if switch == "project" else "user_memory_off"
    assert run.jobs[1][:3] == ("s1", "pending", reason)
    assert run.results == [(0, 1, " facts_changed=1")]


async def test_the_store_reads_the_consent_before_the_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def change(_ids: list[int]) -> None:
        await _project_off()
        await _write(
            delete(SessionMemory).where(
                SessionMemory.sessionId == "s1", SessionMemory.tier == "working"
            )
        )

    run = await _two_sessions(tmp_path / "m.db", monkeypatch, caplog, change, where="in-the-plan")

    assert run.jobs[1][:3] == ("s1", "pending", "gate_off")


async def test_the_daily_cap_that_the_dropped_call_reaches_stops_the_second_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    run = await _two_sessions(
        tmp_path / "m.db",
        monkeypatch,
        caplog,
        _add_note,
        usage=0.6,
        dailyDigestSpendCapUsd=1.0,
    )

    assert run.calls(1) == [[VAULT]]
    assert run.derived("s1") == []
    assert run.spend == pytest.approx(1.2)
    assert run.jobs[1][:3] == ("s1", "pending", "budget_cap")


async def test_a_cancel_during_the_charge_of_a_dropped_call_charges_it_one_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace, entered, release = Trace(), asyncio.Event(), asyncio.Event()
    dropping: list[bool] = []
    real_add = digest_spend.add_daily_cost

    async def add(*args: Any, **kwargs: Any) -> None:
        if dropping and not entered.is_set():
            entered.set()
            await release.wait()
        await real_add(*args, **kwargs)

    async def change() -> None:
        await _stored_fact(1, NEW_NOTE)
        dropping.append(True)

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 4)
        await _stored_fact(1, VAULT)
        stub = Saying(trace, usage=USAGE)
        _install(monkeypatch, stub, trace)
        _before_the_store_of(monkeypatch, "s1", change)
        monkeypatch.setattr(digest_spend, "add_daily_cost", add)
        tick = asyncio.create_task(_drain())
        await entered.wait()
        tick.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await tick
        jobs, spend = await _jobs(), await _spend()

    assert sorted(n for n, _ in stub.prompts) == [0, 1]
    assert spend == pytest.approx(2 * USAGE)
    assert jobs[1][:2] == ("s1", "pending")


class _Recording:
    """``asyncio`` for the worker, which keeps the item ceilings that it opens."""

    def __init__(self) -> None:
        self.ceilings: list[asyncio.Timeout] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    def timeout(self, delay: float) -> asyncio.Timeout:
        context = asyncio.timeout(delay)
        if delay == CEILING_SEC:
            self.ceilings.append(context)
        return context


async def test_the_item_ceiling_bounds_the_second_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second call never returns, and the ceiling of its item ends it."""
    recording, trace = _Recording(), Trace()

    class Hanging(Saying):
        async def digest_session(self, turns: Any, **kwargs: Any) -> dict[str, Any]:
            reply = await super().digest_session(turns, **kwargs)
            if _session_no(turns) == 1 and [n for n, _ in self.prompts].count(1) == 2:
                recording.ceilings[-1].reschedule(asyncio.get_running_loop().time())
                await asyncio.Event().wait()
            return reply

    async with _store(tmp_path / "m.db", monkeypatch):
        await _seed(2, 4, consolidationItemDeadlineMaxSec=CEILING_SEC)
        await _stored_fact(1, VAULT)
        stub = Hanging(trace, usage=USAGE)
        _install(monkeypatch, stub, trace)

        async def change() -> None:
            await _stored_fact(1, NEW_NOTE)

        _before_the_store_of(monkeypatch, "s1", change)
        monkeypatch.setattr(consolidation, "asyncio", recording)
        assert await _drain() == 1
        spend = await _spend()
        async with get_memory_sessionmaker()() as session:
            query = text(
                'SELECT "sessionId", status, "lastError" FROM consolidation_job ORDER BY id'
            )
            jobs = [tuple(row) for row in await session.execute(query)]

    assert jobs == [("s0", "done", None), ("s1", "failed", "item_ceiling_exceeded")]
    # The dropped call and the second call are each charged.
    assert spend == pytest.approx(3 * USAGE)


async def _say(session_id: str, count: int, turn: str, project: str) -> None:
    content = f"I keep {count} bees in the orchard behind the barn."
    await hooks_cli.enable_local_deep_memory(USER, project)
    _, reply = await hooks_cli.local_transport(USER)(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_capture_turn",
                "arguments": {
                    "session_id": session_id,
                    "project": project,
                    "turns": [
                        {
                            "role": "user",
                            "content": content,
                            "turn_id": turn,
                            "ts": "2020-01-01T00:00:00+00:00",
                        }
                    ],
                },
            },
        }
    )
    assert "result" in reply, reply
    await hooks_cli.drain_local_enrichment()


async def test_two_jobs_of_one_session_never_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    running: list[int] = []
    together: list[list[int]] = []

    async def hold(n: int) -> None:
        running.append(n)
        together.append(list(running))
        for _ in range(20):
            await asyncio.sleep(0)
        running.remove(n)

    async with _store(tmp_path / "m.db", monkeypatch):
        await _settings(4)
        await _say("s0", 2, "s0-a", PROJECT)
        await _say("s0", 2, "s0-b", OTHER_PROJECT)
        await _say("s1", 3, "s1-a", PROJECT)
        sm = get_memory_sessionmaker()
        sessions = [(USER, "s0"), (USER, "s0"), (USER, "s1")]
        await consolidation_jobs.enqueue_idle_sessions(sm, sessions=sessions, now=now_iso())
        assert [job[0] for job in await _jobs()] == ["s0", "s1"]
        stub = Saying(trace, hold=hold)
        _install(monkeypatch, stub, trace)
        assert await _drain() == 3

    # s0 holds two projects, so it takes two runs, one after the other.
    assert sorted(n for n, _ in stub.prompts) == [0, 0, 1]
    assert all(len(seen) == len(set(seen)) for seen in together)


SERVICES = ("billing", "search", "mail", "report", "upload")


def _random_batch(seed: int) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    """The stored facts of each session, and what its digest states: corrections of a port of any
    session, and restatements of a stored fact of any session."""
    rng = random.Random(seed)
    stored = {
        n: [f"The deploy port of the {service} service is {4000 + n}"]
        + ([f"The {service} service keeps its invoices in the north vault."] * (rng.random() < 0.7))
        for n, service in enumerate(SERVICES)
    }
    says: dict[int, list[str]] = {}
    for n in range(len(SERVICES)):
        claims = []
        for _ in range(rng.randint(0, 2)):
            other = rng.randrange(len(SERVICES))
            port = f"The deploy port of the {SERVICES[other]} service is now {5000 + 10 * n}"
            claims.append(rng.choice([port, rng.choice(stored[other])]))
        says[n] = claims
    return stored, says


async def _random_run(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    *,
    seed: int,
    lookahead: int,
) -> Run:
    stored, says = _random_batch(seed)
    trace, early = Trace(), asyncio.Event()
    window = min(lookahead, len(SERVICES))
    called: set[int] = set()

    async def hold(n: int) -> None:
        called.add(n)
        if len(called) >= window:
            early.set()
        if n == 0:
            # Every early call of the first window reads its facts before s0 is stored.
            await _bounded_wait(early)

    caplog.clear()
    async with _store(path, monkeypatch):
        await _seed(len(SERVICES), lookahead)
        for n, facts in stored.items():
            for content in facts:
                await _stored_fact(n, content)
        adjudications: list[str] = []
        _adjudicate(monkeypatch, adjudications)
        stub = Saying(trace, says, hold=hold, usage=USAGE)
        _install(monkeypatch, stub, trace)
        with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
            assert await _drain() == len(SERVICES)
        return Run(
            stub, await _jobs(), await _spend(), await _rows(), adjudications, _results(caplog)
        )


@pytest.mark.parametrize("seed", [1, 2])
async def test_each_lookahead_stores_the_result_of_the_sequential_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, seed: int
) -> None:
    """Four full runs of one random batch. Each run takes 1 to 6 seconds, as the load allows."""
    runs = {
        lookahead: await _random_run(
            tmp_path / str(lookahead) / "m.db",
            monkeypatch,
            caplog,
            seed=seed,
            lookahead=lookahead,
        )
        for lookahead in (1, 2, 4, 8)
    }
    sequential = runs.pop(1)

    assert len(sequential.stub.prompts) == len(SERVICES) and sequential.results == []
    assert any(not row["isLatest"] for row in sequential.rows)
    used_and_dropped = []
    for run in runs.values():
        assert run.stub.stored_prompts() == sequential.stub.stored_prompts()
        assert run.rows == sequential.rows
        ((used, dropped, _),) = run.results
        used_and_dropped.append((used, dropped))
        # Each dropped result costs one more call, and each call is charged one time.
        assert len(run.stub.prompts) == len(SERVICES) + dropped
        assert run.spend == pytest.approx(len(run.stub.prompts) * USAGE)
    assert all(sum(counts) for counts in zip(*used_and_dropped, strict=True))
