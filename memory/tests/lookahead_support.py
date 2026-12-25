"""Helpers of the digest lookahead tests with known facts on.

A wait has a limit only so that a run without overlap fails and does not hang. It ends early when
the run passes, so the limit is long enough for a loaded host.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import delete, update

from memtrunk_memory import api
from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.summarizer import FakeSummarizer, _xml_blocks
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryPrincipal,
    MemoryPrincipalProject,
    SessionMemory,
)
from memtrunk_memory.shared.platform.clock import now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.dedup_sweep_support import stored_refs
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
WAIT_LIMIT_SEC = 60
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
