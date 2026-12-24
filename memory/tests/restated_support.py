"""Shared helpers for the restatement tests on SQLite and on PostgreSQL.

Each session states the fact in its own words, so a marker word shows which text stays after an
erase.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select, update

from memtrunk_memory.clients.embedder_client import current_embedder_model, get_embedder
from memtrunk_memory.ingestion import agent_report_facts as facts_stage
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion import subagent_turn_facts as turns_stage
from memtrunk_memory.ingestion.concepts import extract_concepts
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.ingestion.ingest_plan import procedure_ingest_kwargs
from memtrunk_memory.ingestion.summarizer import FakeSummarizer
from memtrunk_memory.repositories import session_erasure, session_memory
from memtrunk_memory.shared.models import MemoryConcept, SessionMemory
from tests.dedup_sweep_support import script, stored_refs, verdict_per_pair
from tests.erase_race_support import (
    AGENT,
    CONSENT,
    PROJECT,
    TS,
    USER,
    Hook,
    Model,
    Sessionmaker,
    add_row,
    allow_deep,
    install,
    leaks,
    seed_turns,
)

S1, S2, S3 = "s-first", "s-second", "s-third"
BASE = "The deploy branch of the billing service is main"
ONE = f"{BASE} zebrafirst"
TWO = f"{BASE} yaksecond"
THREE = f"{BASE} otterthird"
CHANGED = "The deploy branch of the billing service is develop otterthird"
TEXTS = {S1: ONE, S2: TWO, S3: THREE}
MARKS = {S1: "zebrafirst", S2: "yaksecond", S3: "otterthird"}
STAMPS = {S1: TS, S2: "2020-02-01T00:00:00.000Z", S3: "2020-03-01T00:00:00.000Z"}
OTHER_USER = "other-user"
DERIVED = ("semantic", "procedural", "restated")

Shape = tuple[str, bool, str | None]


async def digest(
    sm: Sessionmaker,
    session_id: str | None,
    content: str,
    *,
    user: str = USER,
    project: str | None = PROJECT,
) -> int:
    return await add_row(
        sm,
        userId=user,
        sessionId=session_id,
        project=project,
        content=f"Digest. {content}",
        consolidatedAt=TS,
    )


async def say(
    sm: Sessionmaker,
    monkeypatch: pytest.MonkeyPatch,
    session_id: str,
    text: str | None = None,
    *,
    user: str = USER,
    project: str | None = PROJECT,
    verdict: str = "DUPLICATE",
    procedure: bool = False,
    source_ids: list[int] | None = None,
) -> list[int]:
    """One digest of *session_id* states *text*. The adjudicator answers *verdict*. Return the
    source ids of the claim."""
    text = text or TEXTS[session_id]
    script(monkeypatch, verdict_per_pair(verdict))
    if source_ids is None:
        source_ids = [await digest(sm, session_id, text, user=user, project=project)]
    stamp = STAMPS.get(session_id, TS)
    common: dict[str, Any] = {
        "user_id": user,
        "source_ids": source_ids,
        "event_ts": stamp,
        "project": project,
    }
    claims: dict[str, Any] = (
        procedure_ingest_kwargs([text])
        if procedure
        else {"facts": [{"text": text, "type": "fact"}]}
    )
    await consolidation.ingest_facts(sm, **claims, **common)
    return source_ids


async def derived(sm: Sessionmaker, user: str = USER) -> list[SessionMemory]:
    statement = (
        select(SessionMemory)
        .where(SessionMemory.userId == user, SessionMemory.tier.in_(DERIVED))
        .order_by(SessionMemory.id)
    )
    async with sm() as session:
        return list(await session.scalars(statement))


async def row(sm: Sessionmaker, content: str, user: str = USER) -> SessionMemory:
    (found,) = [r for r in await derived(sm, user) if r.content == content]
    return found


async def shapes(sm: Sessionmaker, user: str = USER) -> dict[str, Shape]:
    """{content: (tier, isLatest, content of the target or "gone")}."""
    rows = await derived(sm, user)
    contents = {r.id: r.content for r in rows}
    return {
        r.content: (
            r.tier,
            r.isLatest,
            None if r.supersededBy is None else contents.get(r.supersededBy, "gone"),
        )
        for r in rows
    }


async def forget(sm: Sessionmaker, *session_ids: str, project: str | None = PROJECT) -> None:
    async with sm() as session, session.begin():
        await session_erasure.remove(
            session, user_id=USER, project=project, session_ids=list(session_ids)
        )


async def fact(sm: Sessionmaker, content: str, **fields: Any) -> int:
    """A stored row as given, with the vector of its content."""
    values: dict[str, Any] = {
        "content": content,
        "tier": "semantic",
        "role": "fact",
        "sessionId": None,
        "embedding": get_embedder().embed_query(content),
        "embeddingModel": current_embedder_model(),
    }
    return await add_row(sm, **(values | fields))


LATEST: Shape = ("semantic", True, None)


def restated(target: str) -> Shape:
    return ("restated", False, target)


async def chunk(sm: Sessionmaker) -> None:
    """One run of the chunk backfill, with one chunk for each row that it selects."""
    model = current_embedder_model()
    stale = await session_memory.fetch_chunk_stale(sm, embedding_model=model, min_content_chars=10)
    async with sm() as session, session.begin():
        for found in stale:
            content = found["content"]
            await session_memory.replace_chunks(
                session,
                memory_id=found["id"],
                chunks=[(0, content, get_embedder().embed_query(content))],
                embedding_model=model,
                user_id=found["userId"],
                project=found["project"],
            )


async def search(sm: Sessionmaker, target: int, tiers: list[str] | None) -> dict[str, bool]:
    """Which search returns the row *target* that holds the text of the second session."""
    seed = await fact(sm, "seed row of the search", project=PROJECT)
    async with sm() as session, session.begin():
        session.add_all(
            MemoryConcept(memoryId=seed, userId=USER, concept=concept)
            for concept in extract_concepts(TWO)
        )
    common: dict[str, Any] = {"user_id": USER, "project": PROJECT, "tiers": tiers}
    lexical = await session_memory.lexical_search(sm, query=MARKS[S2], **common)
    dense = await session_memory.dense_search(
        sm,
        query_vector=get_embedder().embed_query(TWO),
        embedding_model=current_embedder_model(),
        **common,
    )
    concept = await session_memory.concept_search(sm, seed_memory_ids=[seed], **common)
    found = {
        name: target in [memory_id for memory_id, _ in hits]
        for name, hits in (("lexical", lexical), ("dense", dense), ("concept", concept))
    }
    stale = await session_memory.fetch_chunk_stale(
        sm, embedding_model=current_embedder_model(), min_content_chars=10
    )
    found["chunk"] = target in [r["id"] for r in stale]
    await chunk(sm)
    hits = await session_memory.dense_search_chunks(
        sm,
        user_id=USER,
        project=PROJECT,
        query_vector=get_embedder().embed_query(TWO),
        embedding_model=current_embedder_model(),
    )
    found["chunk search"] = target in [memory_id for memory_id, _, _ in hits]
    async with sm() as session, session.begin():
        await session.delete(await session.get(SessionMemory, seed))
    return found


def adjudicate_with(monkeypatch, hook: Hook, decision: str = "DUPLICATE") -> list[str]:
    """Run *hook* one time inside the next adjudicator call, then answer *decision*."""
    ran: list[str] = []
    reply = verdict_per_pair(decision)

    async def complete(_self: Any, _system: str, prompt: str, *, max_tokens: int) -> str:
        assert stored_refs(prompt)
        if not ran:
            ran.append("hook")
            await hook()
        return reply(prompt)

    monkeypatch.setattr(FakeSummarizer, "complete_adjudication", complete)
    return ran


class Claims(Model):
    """A summarizer whose extraction states *texts*, by default the fact in the words of the
    second session."""

    def __init__(self, *texts: str) -> None:
        super().__init__()
        self.texts = list(texts) or [TWO]

    async def extract_facts(self, texts: list[str]) -> list[str]:
        return self.texts

    async def complete_single_attempt(
        self, system: str, prompt: str, *, max_tokens: int, no_persist: bool = False
    ) -> str:
        facts = "".join(f'<fact type="architecture">{text}</fact>' for text in self.texts)
        return f"<digest><title>t</title><summary>s</summary>{facts}</digest>"

    async def digest_session(self, turns: Any, *, known_facts: Any = None, progress: Any = None):
        facts = [{"text": text, "type": "fact"} for text in self.texts]
        return {"title": "t", "summary": "s", "facts": facts}


async def ready_digest(sm: Sessionmaker, monkeypatch, *texts: str) -> None:
    """Working turns of the second session, whose digest states *texts*."""
    await seed_turns(sm, session_id=S2, text=TWO)
    await allow_deep(sm, USER, PROJECT)
    install(monkeypatch, Claims(*texts), "digest")


async def legacy_writer(sm: Sessionmaker, monkeypatch, *texts: str) -> str:
    await digest(sm, S2, TWO)
    await clear_consolidated(sm, S2)
    await allow_deep(sm, USER, PROJECT)
    install(monkeypatch, Claims(*texts), "facts")
    digests = await session_memory.get_unconsumed_digests(sm)
    changed = await consolidation.consolidate_episodic_to_semantic(sm, digests)
    return "written" if changed else "discarded"


async def clear_consolidated(sm: Sessionmaker, session_id: str) -> None:
    async with sm() as session, session.begin():
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.sessionId == session_id)
            .values(consolidatedAt=None)
        )


async def _report_row(sm: Sessionmaker) -> int:
    return await add_row(
        sm,
        sessionId=S2,
        ts=STAMPS[S2],
        role="agent_reported",
        tier="agent_reported",
        content="A report of the second session.",
        originClass="agent",
        sessionKind="subagent",
        consolidatedAt=TS,
    )


async def _always() -> bool:
    return True


async def report_writer(sm: Sessionmaker, monkeypatch, *texts: str) -> str:
    report_id = await _report_row(sm)
    monkeypatch.setattr(facts_stage, "agent_report_facts_enabled", lambda: True)
    monkeypatch.setattr(
        facts_stage.report_repository, "enrollment", AsyncMock(return_value=CONSENT)
    )
    job = facts_stage.ReportFactsJob(
        user_id=USER,
        project=PROJECT,
        session_id=S2,
        report_id=report_id,
        content="A report of the second session.",
        ts=STAMPS[S2],
        subject_key="subject",
        consent=CONSENT,
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )
    return await facts_stage.extract_report_facts(
        sm, job, summarizer=Claims(*texts), eligible=_always, limiter=RateLimiter()
    )


async def turns_writer(sm: Sessionmaker, monkeypatch, *texts: str, mode: str = "on") -> str:
    ids = await seed_turns(sm, session_id=S2, role="assistant", text="Work of the second one.")
    report_id = await _report_row(sm)
    for name, value in (
        ("subagent_turn_facts_mode", mode),
        ("subagent_turn_facts_user_ids", [USER]),
        ("subagent_turn_facts_on_share_pct", 100),
        ("subagent_turn_facts_spend_share_pct", 20),
    ):
        monkeypatch.setattr(turns_stage, name, lambda value=value: value)
    monkeypatch.setattr(
        turns_stage.report_repository, "enrollment", AsyncMock(return_value=CONSENT)
    )
    job = turns_stage.TurnFactsJob(
        user_id=USER,
        project=PROJECT,
        session_id=S2,
        agent_id=AGENT,
        report_id=report_id,
        turn_ids=ids,
        ts=STAMPS[S2],
        consent=CONSENT,
        model="claude-haiku-4-5",
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )
    return await turns_stage.run_subagent_turn_facts(
        sm, job, summarizer=Claims(*texts), eligible=_always, limiter=RateLimiter()
    )


WRITERS = {"legacy": legacy_writer, "report": report_writer, "turns": turns_writer}
# What each writer answers when it stores nothing.
DISCARDED = {"legacy": "discarded", "report": "ineligible", "turns": "ineligible"}


async def nothing() -> None:
    return None


async def nothing_is_stored(sm: Sessionmaker) -> None:
    """No fact and no claim stays, and no text of the first session."""
    assert await leaks(sm, MARKS[S1]) == []
    assert await derived(sm) == []
