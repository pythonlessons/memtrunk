"""The digest lookahead with known facts on: an early call is checked before it is stored.

A prompt shows the current facts of its own session. A digest of an earlier session can correct
such a fact. So a call that starts early can show a fact that the sequential run does not show. The
stub records each prompt, and its digest text holds the known facts of its prompt. No test reads a
clock. A wait has a limit only so that a run without overlap fails and does not hang.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import logging
import random
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import delete, text, update

from memtrunk_memory import hooks_cli
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.summarizer import _xml_blocks
from memtrunk_memory.repositories import consolidation_jobs, digest_spend
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.clock import now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.erase_race_support import erase
from tests.lookahead_support import (
    CEILING_SEC,
    NEW_NOTE,
    ORCHARD,
    OTHER_PROJECT,
    PORT_4000,
    PORT_5000,
    SOUTH_VAULT,
    USAGE,
    VAULT,
    WHERE,
    Run,
    Saying,
    _add_principal,
    _adjudicate,
    _before_the_store_of,
    _bounded_wait,
    _delete_fact,
    _project_off,
    _results,
    _seed,
    _settings,
    _stored_fact,
    _two_sessions,
    _until_session_called,
    _user_off,
    _write,
    fake_env,  # noqa: F401 (autouse fixture)
)
from tests.test_consolidation_lookahead import (
    PROJECT,
    USER,
    Trace,
    _drain,
    _install,
    _jobs,
    _rows,
    _session_no,
    _spend,
    _store,
)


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sequential, rows, _ = await _correction_run(tmp_path / "a" / "m.db", monkeypatch, lookahead=1)
    with caplog.at_level(logging.INFO, logger="memtrunk_memory"):
        overlapped, early_rows, _ = await _correction_run(
            tmp_path / "b" / "m.db", monkeypatch, lookahead=4
        )
    # The early call of s1 started before the correction was stored.
    assert _results(caplog) == [(0, 1, " facts_changed=1")]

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
