"""The four writers that call a model, each held inside one of its slow calls.

The SQLite tests and the PostgreSQL tests share this module. Each writer runs through its real
entry point. The fake summarizer and the fake embedder run a hook inside a call, so a test can
read the database or commit a change while the writer waits.

The model states ``CLAIM``, which the adjudicator must compare with the stored fact ``CANDIDATE``.
Every text that a writer stores holds ``MARK``, and no source row does.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.clients import embedder_client
from memtrunk_memory.ingestion import agent_report_facts as facts_stage
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion import subagent_turn_facts as turns_stage
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.ingestion.summarizer import FakeSummarizer
from memtrunk_memory.repositories import agent_report as report_repository
from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    MemoryEntity,
    MemoryPrincipal,
    MemoryPrincipalProject,
    MemoryRelation,
    SessionMemory,
    SubagentTurnFactRun,
)
from tests.dedup_sweep_support import verdict_per_pair
from tests.erase_race_support import (
    AGENT,
    CONSENT,
    ERASED,
    PROJECT,
    TS,
    USER,
    Hook,
    Model,
    Sessionmaker,
    add_row,
    allow_deep,
    count,
    install,
    seed_turns,
)
from tests.restated_support import fact

MARK = "yaksecond"
BASE = "The deploy branch of the billing service is main"
CANDIDATE = f"{BASE} zebrafirst"
CLAIM = f"{BASE} {MARK}"
OTHER_SOURCE_TEXT = "Digest. The notes of the billing work."
PROCEDURE = f"Run the {MARK} release checklist before you restart the invoice queue workers."
SUMMARY = f"The session checked the deploy branch of the billing service {MARK}."
ROLLUP = f"Across the session the billing deploy was checked {MARK}."
WORK_TEXT = "Work on the billing service."

# The calls of each writer that must happen with no transaction open.
CALLS = {
    "digest": {
        "digest",
        "synthesis",
        "digest_embedding",
        "claim_embedding",
        "adjudicator",
        "rollup_embedding",
    },
    "mining": {"facts", "claim_embedding", "adjudicator", "procedures", "procedure_embedding"},
    "report": {"single", "claim_embedding", "adjudicator"},
    "turns": {"single", "claim_embedding", "adjudicator"},
    "shadow": {"single", "claim_embedding", "adjudicator"},
}
PLACES = tuple(CALLS)
_EMBEDDINGS = {
    "consolidation:digest": "digest_embedding",
    "consolidation:facts": "claim_embedding",
    "consolidation:procedures": "claim_embedding",
    "consolidation:synthesis": "rollup_embedding",
    "consolidation:procedural-tick": "procedure_embedding",
}

_IDLE_IN_TRANSACTION = text(
    "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
    "AND pid <> pg_backend_pid() AND state LIKE 'idle in transaction%'"
)


async def idle_in_transaction(sm: Sessionmaker) -> int:
    """PostgreSQL only. The sessions of this database that wait inside a transaction. The session
    that asks does not count itself."""
    async with sm() as session:
        return await session.scalar(_IDLE_IN_TRANSACTION) or 0


@dataclass
class Calls:
    """The slow calls of the writers. *on* maps the name of a call to a hook that runs one time
    inside it. *probe* runs inside every call, and ``readings`` holds its highest result."""

    on: dict[str, Hook] = field(default_factory=dict)
    probe: Callable[[], Awaitable[int]] | None = None
    seen: list[str] = field(default_factory=list)
    readings: dict[str, int] = field(default_factory=dict)
    prompts: list[str] = field(default_factory=list)

    async def __call__(self, name: str) -> None:
        self.seen.append(name)
        if self.probe is not None:
            self.readings[name] = max(await self.probe(), self.readings.get(name, 0))
        if hook := self.on.pop(name, None):
            await hook()


class Scripted(Model):
    """A summarizer that states *facts* and *procedures* from every entry point."""

    def __init__(self, calls: Calls, facts: list[str], procedures: list[str]) -> None:
        super().__init__()
        self.slow = calls
        self.facts = facts
        self.procedures = procedures

    async def digest_session(
        self, turns: Any, *, known_facts: Any = None, progress: Any = None
    ) -> dict[str, Any]:
        await self.slow("digest")
        return {
            "summary": SUMMARY,
            "facts": [{"text": claim, "type": "fact"} for claim in self.facts],
            "procedures": self.procedures,
            "entities": [{"name": f"{MARK} branch"}, {"name": "billing service"}],
            "relations": [
                {"source": f"{MARK} branch", "target": "billing service", "type": "serves"}
            ],
        }

    async def summarize_session(self, turns: Any) -> str:
        await self.slow("synthesis")
        return ROLLUP

    async def extract_facts(self, texts: list[str]) -> list[str]:
        await self.slow("facts")
        return self.facts

    async def extract_procedures(self, texts: list[str]) -> list[str]:
        await self.slow("procedures")
        return self.procedures

    async def complete_single_attempt(
        self, system: str, prompt: str, *, max_tokens: int, no_persist: bool = False
    ) -> str:
        await self.slow("single")
        claims = "".join(f'<fact type="architecture">{claim}</fact>' for claim in self.facts)
        steps = "".join(f"<procedure>{step}</procedure>" for step in self.procedures)
        return f"<digest><title>t</title><summary>s</summary>{claims}{steps}</digest>"


def watch(monkeypatch: pytest.MonkeyPatch, calls: Calls, verdict: str = "DUPLICATE") -> None:
    """Report each embedding call and each adjudicator call to *calls*. The adjudicator answers
    *verdict* for every pair."""
    embed = embedder_client.embed_documents_classified
    reply = verdict_per_pair(verdict)

    async def embedding(embedder: Any, texts: list[str], *, log_prefix: str) -> Any:
        if name := _EMBEDDINGS.get(log_prefix):
            await calls(name)
        return await embed(embedder, texts, log_prefix=log_prefix)

    async def adjudication(_self: Any, _system: str, prompt: str, *, max_tokens: int) -> str:
        calls.prompts.append(prompt)
        await calls("adjudicator")
        return reply(prompt)

    monkeypatch.setattr(embedder_client, "embed_documents_classified", embedding)
    monkeypatch.setattr(FakeSummarizer, "complete_adjudication", adjudication)


async def add_principal(sm: Sessionmaker) -> None:
    """The mirror rows of a user who allows Deep memory and agent reports for the project."""
    async with sm() as session, session.begin():
        session.add(
            MemoryPrincipal(
                userId=USER,
                enabled=True,
                memoryEnabled=True,
                memorySelfEnabled=True,
                memoryAdminEnabled=True,
                sessionContentOptIn=True,
                agentMemoryOptInAt=CONSENT,
                syncedAt=TS,
            )
        )
    await allow_deep(sm)


async def _withdraw(sm: Sessionmaker, model: Any, **values: Any) -> None:
    async with sm() as session, session.begin():
        await session.execute(update(model).where(model.userId == USER).values(**values))


WITHDRAWALS: dict[str, Callable[[Sessionmaker], Awaitable[None]]] = {
    "user": lambda sm: _withdraw(sm, MemoryPrincipal, memorySelfEnabled=False),
    "forbid": lambda sm: _withdraw(sm, MemoryPrincipal, memoryGrants={"deep": {"state": "off"}}),
    "project": lambda sm: _withdraw(sm, MemoryPrincipalProject, deepMemoryEnabled=False),
}


@dataclass
class Writer:
    """One seeded writer. ``run`` returns what its entry point returns."""

    place: str
    candidate: int
    run: Callable[[], Awaitable[Any]]


async def _source(sm: Sessionmaker, **fields: Any) -> int:
    values: dict[str, Any] = {"content": OTHER_SOURCE_TEXT, "consolidatedAt": TS}
    return await add_row(sm, **(values | fields))


async def candidate_fact(sm: Sessionmaker) -> int:
    """The stored fact ``CANDIDATE`` of the session that each writer writes about."""
    source = await _source(sm)
    return await fact(
        sm,
        CANDIDATE,
        sessionId=ERASED,
        project=PROJECT,
        sourceIds=[source],
        confidence=0.6,
        importance=0.6,
    )


async def writer(
    sm: Sessionmaker,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    calls: Calls,
    *,
    facts: list[str] | None = None,
    procedures: list[str] | None = None,
    candidate: bool = True,
    verdict: str = "DUPLICATE",
) -> Writer:
    """Seed the sources of the writer of *place* and the stored fact ``CANDIDATE``."""
    await add_principal(sm)
    target = await candidate_fact(sm) if candidate else 0
    model = Scripted(
        calls,
        [CLAIM] if facts is None else facts,
        [PROCEDURE] if procedures is None else procedures,
    )
    watch(monkeypatch, calls, verdict)
    if place == "digest":
        await _source(sm, content="An earlier part of the billing session.")
        await seed_turns(sm, text=WORK_TEXT)
        install(monkeypatch, model, "digest", "synthesis")
        return Writer(place, target, lambda: consolidation.consolidate_working_to_episodic(sm))
    if place == "mining":
        await _source(sm, consolidatedAt=None)
        install(monkeypatch, model, "facts", "procedures")
        return Writer(place, target, lambda: consolidation._consolidate_and_mine(sm))
    turn_ids = await seed_turns(sm, role="assistant", text=WORK_TEXT) if place != "report" else []
    report_id = await _source(
        sm,
        role="agent_reported",
        tier="agent_reported",
        content="A report of the subagent.",
        originClass="agent",
        sessionKind="subagent",
    )
    async with sm() as session:
        consent = await report_repository.enrollment(session, user_id=USER, project=PROJECT)
    assert consent is not None
    common: dict[str, Any] = {
        "user_id": USER,
        "project": PROJECT,
        "session_id": ERASED,
        "report_id": report_id,
        "ts": TS,
        "consent": consent,
        "pricing": {"input": 3.0, "output": 15.0},
        "cap": 100.0,
        "source_origins": frozenset({"agent"}),
    }

    async def eligible() -> bool:
        async with sm() as session:
            found = await report_repository.enrollment(session, user_id=USER, project=PROJECT)
        return found == consent

    if place == "report":
        monkeypatch.setattr(facts_stage, "agent_report_facts_enabled", lambda: True)
        job: Any = facts_stage.ReportFactsJob(
            **common, content="A report of the subagent.", subject_key="subject"
        )
        stage: Any = facts_stage.extract_report_facts
    else:
        for name, value in (
            ("subagent_turn_facts_mode", "shadow" if place == "shadow" else "on"),
            ("subagent_turn_facts_user_ids", [USER]),
            ("subagent_turn_facts_on_share_pct", 100),
            ("subagent_turn_facts_spend_share_pct", 20),
        ):
            monkeypatch.setattr(turns_stage, name, lambda value=value: value)
        job = turns_stage.TurnFactsJob(
            **common, agent_id=AGENT, turn_ids=turn_ids, model="claude-haiku-4-5"
        )
        stage = turns_stage.run_subagent_turn_facts
    return Writer(
        place,
        target,
        lambda: stage(sm, job, summarizer=model, eligible=eligible, limiter=RateLimiter()),
    )


async def graph_rows(sm: Sessionmaker) -> int:
    return await count(sm, MemoryEntity) + await count(sm, MemoryRelation)


async def ledger_rows(sm: Sessionmaker) -> int:
    return await count(sm, SubagentTurnFactRun)


async def job_states(sm: Sessionmaker) -> list[tuple[str, str | None]]:
    async with sm() as session:
        rows = await session.scalars(select(ConsolidationJob).order_by(ConsolidationJob.id))
        return [(job.status, job.lastDeferReason) for job in rows]


async def unmined_digests(sm: Sessionmaker) -> int:
    async with sm() as session:
        statement = (
            select(func.count())
            .select_from(SessionMemory)
            .where(SessionMemory.role == "summary", SessionMemory.consolidatedAt.is_(None))
        )
        return await session.scalar(statement) or 0


async def wait_for_entry(entered: asyncio.Event, running: asyncio.Task[Any]) -> None:
    """Wait for *entered*. Fail when the worker ends first, so that no test hangs."""
    waiter = asyncio.create_task(entered.wait())
    await asyncio.wait({running, waiter}, return_when=asyncio.FIRST_COMPLETED)
    waiter.cancel()
    assert entered.is_set(), f"the worker ended before the awaited step: {running}"


def hold_after_the_commit(
    monkeypatch: pytest.MonkeyPatch, then: Callable[[], None] | None = None
) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the digest between its commit and its return. *then* runs while it is held."""
    entered, release = asyncio.Event(), asyncio.Event()
    complete, commit = consolidation_jobs.complete, AsyncSession.commit

    async def completing(*args: Any, **kwargs: Any) -> Any:
        kwargs["session"].info["digest_write"] = True
        return await complete(*args, **kwargs)

    async def committing(session: AsyncSession) -> None:
        await commit(session)
        if session.info.pop("digest_write", False):
            entered.set()
            if then is not None:
                then()
            await release.wait()

    monkeypatch.setattr(consolidation_jobs, "complete", completing)
    monkeypatch.setattr(AsyncSession, "commit", committing)
    return entered, release
