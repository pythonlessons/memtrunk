"""Scenarios of an erase that commits while a worker waits for a model call.

The SQLite tests and the PostgreSQL cases share them. Each scenario uses the real worker entry
point, the real erase entry point and a fake model with a hook that runs inside the call. The
erased text carries ``MARKER``, and ``leaks`` reads every column of every memory table for it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin import sessions as admin_sessions
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor
from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import consolidation, enrichment, summarizer
from memtrunk_memory.ingestion.attempt_guard import guarded_attempt
from memtrunk_memory.repositories import agent_report as report_repository
from memtrunk_memory.repositories import attempt_fence, purge, session_erasure, session_memory
from memtrunk_memory.repositories.session_memory import AgentRunKey
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryConcept,
    MemoryPrincipalProject,
    SessionMemory,
)
from memtrunk_memory.shared.zstd_codec import decompress_text
from tests.capture_support import capture_turn
from tests.settings_support import reset_settings_caches

MARKER = "quasarmarker"
USER = "erase-user"
PROJECT = "/w/erase"
OTHER_PROJECT = "/w/other"
ERASED = "s-erased"
KEPT = "s-kept"
TS = "2020-01-01T00:00:00.000Z"
CONSENT = "2019-01-01T00:00:00.000Z"
IDLE_BEFORE = "2021-01-01T00:00:00.000Z"
AGENT = "agent-1"
ERASED_TEXT = "The Quasarmarker rotation key lives in the blue cabinet."
KEPT_TEXT = "The staging cluster of the billing service runs in Frankfurt."
ERASES = ("session", "project", "purge")
WORKERS = ("enrichment", "digest")

FACT = "The Quasarmarker rotation key lives in the blue cabinet of the server room."
PROCEDURE = "Open the Quasarmarker cabinet before you rotate the deployment key of the service."
ROLLUP = "The session moved the Quasarmarker rotation key to the blue cabinet of the server room."
REPORT = "The subagent found the Quasarmarker rotation key in the blue cabinet of the server room."
REPLY = (
    "<digest><title>Quasarmarker notes</title>"
    f"<summary>{REPORT}</summary>"
    f'<fact type="architecture" confidence="0.8">{FACT}</fact>'
    f"<procedure>{PROCEDURE}</procedure></digest>"
)

# A model that repeats a shown fact word for word is refused by the reply parser, so it rewords.
REPEATED_FACT = f"Confirmed again: {FACT}"
REPEATED_SUMMARY = f"The user confirmed again: {FACT}"
REPEATING_REPLY = (
    f"<digest><title>Staging</title><summary>{REPEATED_SUMMARY}</summary>"
    f'<fact type="architecture" confidence="0.8">{REPEATED_FACT}</fact></digest>'
)
NEUTRAL_FACT = "The billing service sends its invoices from the Frankfurt staging cluster."
NEUTRAL_REPLY = (
    f"<digest><title>Billing</title><summary>{NEUTRAL_FACT}</summary>"
    f'<fact type="architecture" confidence="0.8">{NEUTRAL_FACT}</fact></digest>'
)

# A project delete keeps the relations and the entities that they name, also with no race.
KEPT_BY_A_PROJECT_DELETE = ["memory_entity.name", "memory_entity.normalizedName"]

Hook = Callable[[], Awaitable[None]]
Sessionmaker = async_sessionmaker[AsyncSession]


def configure(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake embedder and the fake summarizer, so no scenario opens a socket."""
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    summarizer.reset_summarizer_for_testing()


def during(
    monkeypatch: pytest.MonkeyPatch, owner: Any, name: str, hook: Hook, *, before: bool = False
) -> None:
    """Run *hook* one time inside the first call of ``owner.name``: before or after its body."""
    real = getattr(owner, name)
    pending = [hook]

    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        if before and pending:
            await pending.pop()()
        result = await real(*args, **kwargs)
        if pending:
            await pending.pop()()
        return result

    monkeypatch.setattr(owner, name, wrapper)


def digest_reply() -> dict[str, Any]:
    return {
        "title": "Quasarmarker notes",
        "summary": ROLLUP,
        "key_decisions": [],
        "facts": [{"text": FACT, "type": "fact"}],
        "procedures": [PROCEDURE],
        "entities": [
            {"name": "Quasarmarker cabinet", "type": "place"},
            {"name": "rotation key", "type": "concept"},
        ],
        "relations": [
            {"source": "Quasarmarker cabinet", "target": "rotation key", "type": "holds"}
        ],
    }


class Model(summarizer.ApiSummarizer):
    """A summarizer that never opens a socket. *hook* runs inside each call named *at*."""

    def __init__(self, hook: Hook | None = None, *, at: str = "digest") -> None:
        super().__init__()
        self.hook = hook
        self.at = at
        self.calls: list[str] = []

    async def _inside(self, name: str) -> None:
        self.calls.append(name)
        if name == self.at and self.hook is not None:
            await self.hook()

    async def digest_session(
        self,
        turns: list[dict[str, Any]],
        *,
        known_facts: list[str] | None = None,
        progress: Any = None,
    ) -> dict[str, Any]:
        await self._inside("digest")
        return digest_reply()

    async def summarize_session(self, turns: list[dict[str, Any]]) -> str:
        await self._inside("synthesis")
        return ROLLUP

    async def extract_facts(self, texts: list[str]) -> list[str]:
        await self._inside("facts")
        return [FACT]

    async def extract_procedures(self, texts: list[str]) -> list[str]:
        await self._inside("procedures")
        return [PROCEDURE]

    async def complete_single_attempt(
        self, system: str, prompt: str, *, max_tokens: int, no_persist: bool = False
    ) -> str:
        await self._inside("single")
        return REPLY


class PromptModel(summarizer.ApiSummarizer):
    """The real prompt builder and reply parser over a fake transport. It repeats the fact of
    the erased session only when its prompt holds it. *hook* runs inside the first call."""

    def __init__(self, hook: Hook | None = None) -> None:
        super().__init__()
        self.hook = hook
        self.prompts: list[str] = []

    async def _reply(self, prompt: str) -> str:
        self.prompts.append(prompt)
        hook, self.hook = self.hook, None
        if hook is not None:
            await hook()
        return REPEATING_REPLY if MARKER in prompt.lower() else NEUTRAL_REPLY

    async def _complete(self, system: str, prompt: str, **_: Any) -> str:
        return await self._reply(prompt)

    async def complete_single_attempt(
        self, system: str, prompt: str, *, max_tokens: int, no_persist: bool = False
    ) -> str:
        return await self._reply(prompt)


def install(monkeypatch: pytest.MonkeyPatch, model: summarizer.ApiSummarizer, *tasks: str) -> None:
    """Resolve *model* for *tasks* in the consolidation module."""
    real = consolidation.resolve_summarizer_for_user

    async def resolve(sm: Any, user_id: str, task: str, **kwargs: Any) -> list[Any]:
        return [model] if task in tasks else await real(sm, user_id, task, **kwargs)

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", resolve)


async def seed_turns(
    sm: Sessionmaker,
    *,
    session_id: str = ERASED,
    text: str = ERASED_TEXT,
    project: str = PROJECT,
    user: str = USER,
    count: int = 2,
    memories: bool = True,
    role: str | None = None,
    turn_fields: dict[str, Any] | None = None,
    memory_fields: dict[str, Any] | None = None,
) -> list[int]:
    """Store *count* capture turns and, when *memories*, their working memory rows. Return the
    memory ids, or the turn ids when there are no memory rows."""
    async with sm() as session, session.begin():
        turns = [
            capture_turn(
                userId=user,
                sessionId=session_id,
                project=project,
                ts=TS,
                role=role or ("user" if n % 2 == 0 else "assistant"),
                content=f"{text} Turn {n}.",
                **(turn_fields or {}),
            )
            for n in range(count)
        ]
        session.add_all(turns)
        await session.flush()
        if not memories:
            return [turn.id for turn in turns]
        rows = [
            SessionMemory(
                sessionContentId=turn.id,
                userId=user,
                sessionId=session_id,
                project=project,
                ts=TS,
                role=turn.role,
                content=turn.content,
                tier="working",
                enrichedAt=TS,
                **(memory_fields or {}),
            )
            for turn in turns
        ]
        session.add_all(rows)
        await session.flush()
        return [row.id for row in rows]


async def add_row(sm: Sessionmaker, **fields: Any) -> int:
    values: dict[str, Any] = {
        "userId": USER,
        "sessionId": ERASED,
        "project": PROJECT,
        "ts": TS,
        "role": "summary",
        "tier": "episodic",
        "content": ERASED_TEXT,
        "enrichedAt": TS,
    }
    async with sm() as session, session.begin():
        row = SessionMemory(**(values | fields))
        session.add(row)
        await session.flush()
        return row.id


async def seed_fact(
    sm: Sessionmaker,
    content: str = FACT,
    *,
    session_id: str = ERASED,
    project: str | None = PROJECT,
) -> int:
    """A stored fact that a digest of *session_id* gave, as the ingest pipeline writes it."""
    digest_id = await add_row(
        sm,
        sessionId=session_id,
        project=project,
        content="A digest of one session.",
        consolidatedAt=TS,
    )
    await consolidation.ingest_facts(
        sm,
        user_id=USER,
        facts=[{"text": content, "type": "fact"}],
        source_ids=[digest_id],
        event_ts=TS,
        project=project,
    )
    async with sm() as session:
        statement = select(SessionMemory.id).where(SessionMemory.content == content)
        return (await session.scalars(statement)).one()


async def drop_fact(sm: Sessionmaker, fact_id: int) -> None:
    """Delete a seeded fact and its source digest, and leave every source of the writer. A purge
    that stops between two batches can leave this state."""
    async with sm() as session, session.begin():
        doomed = [fact_id, *(await session.get(SessionMemory, fact_id)).sourceIds]
        await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId.in_(doomed)))
        await session.execute(delete(SessionMemory).where(SessionMemory.id.in_(doomed)))


async def allow_deep(sm: Sessionmaker, user: str = USER, project: str = PROJECT) -> None:
    async with sm() as session, session.begin():
        if await session.get(MemoryPrincipalProject, (user, project)) is None:
            session.add(
                MemoryPrincipalProject(userId=user, project=project, deepMemoryEnabled=True)
            )


async def erase(
    sm: Sessionmaker,
    kind: str,
    *,
    user: str = USER,
    project: str = PROJECT,
    session_id: str = ERASED,
) -> None:
    """Erase through the admin entry point of *kind*: a session, a project or the whole user."""
    actor = MemoryActor(
        user_id=user,
        role="user",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )
    if kind == "session":
        body = {"project": project, "sessionIds": [session_id]}
        await admin_sessions.erase_sessions(actor, AdminCall(body=body))
    elif kind == "project":
        await admin_projects.delete_project(actor, AdminCall(body={"project": project}))
    else:
        report = await purge.purge_user(sm, user)
        assert report.failed_table is None, report


def _text_of(value: Any) -> str:
    if isinstance(value, bytes):
        try:
            return decompress_text(value).lower()
        except Exception:  # noqa: BLE001 - a vector blob is not compressed text
            return value.decode(errors="replace").lower()
    return str(value).lower()


async def leaks(sm: Sessionmaker, marker: str = MARKER) -> list[str]:
    """Every ``table.column`` of the memory schema that holds *marker*."""
    found: set[str] = set()
    async with sm() as session:
        for table in MemoryBase.metadata.sorted_tables:
            for row in (await session.execute(select(table))).mappings():
                found.update(
                    f"{table.name}.{column}"
                    for column, value in row.items()
                    if marker in _text_of(value)
                )
    return sorted(found)


async def count(sm: Sessionmaker, model: Any, *predicates: Any) -> int:
    async with sm() as session:
        statement = select(func.count()).select_from(model).where(*predicates)
        return await session.scalar(statement) or 0


async def stored(sm: Sessionmaker, memory_id: int) -> dict[str, Any] | None:
    """Every column of one memory row, to show that nothing wrote to it."""
    table = SessionMemory.__table__
    async with sm() as session:
        row = (await session.execute(select(table).where(table.c.id == memory_id))).mappings()
        found = row.first()
        return None if found is None else dict(found)


async def start_held(
    worker: Callable[[Hook], Awaitable[Any]],
) -> tuple[asyncio.Task[Any], asyncio.Event]:
    """Start *worker* and hold it inside its model call until the returned event is set."""
    inside, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        inside.set()
        await release.wait()

    task = asyncio.ensure_future(worker(hold))
    waiter = asyncio.ensure_future(inside.wait())
    await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
    waiter.cancel()
    assert inside.is_set(), f"the worker ended before its model call: {task}"
    return task, release


async def seed_report_run(sm: Sessionmaker, *, project: str = PROJECT) -> AgentRunKey:
    """The consolidated subagent turns of one finished run, which no report covers yet."""
    await seed_turns(
        sm,
        role="assistant",
        project=project,
        turn_fields={"agentId": AGENT, "sessionKind": "subagent"},
        memory_fields={
            "agentId": AGENT,
            "sessionKind": "subagent",
            "originClass": "agent",
            "consolidatedAt": TS,
        },
    )
    return AgentRunKey(ERASED, AGENT, project, TS, TS, 2)


async def report_attempt(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, run_key: AgentRunKey, hook: Hook
) -> str:
    """One paid agent report through the fence and ``persist``, with *hook* inside the call."""
    monkeypatch.setattr(report_repository, "enrollment", AsyncMock(return_value=CONSENT))
    window = {"user_id": USER, "run": run_key, "consent": CONSENT, "idle_before": IDLE_BEFORE}
    async with sm() as session:
        turns = await report_repository.source_turns(session, **window, limit=10)
    assert turns
    subject = attempt_fence.subject_key("erase-race", run_key.session_id, run_key.agent_id)

    async def call() -> str:
        await hook()
        return REPORT

    async def persist(session: AsyncSession, content: str) -> None:
        await report_repository.persist(
            session,
            **window,
            turns=turns,
            content=content,
            subject_key=subject,
            provenance={
                "selectionVersion": "s",
                "promptVersion": "p",
                "resolvedProvider": "anthropic",
                "resolvedModel": "m",
                "candidateId": "c",
            },
        )

    outcome = await guarded_attempt(
        sm,
        user_id=USER,
        family="agent-report",
        subject_key=subject,
        max_attempts=1,
        request_prices_usd=[0.01],
        daily_cap_usd=100.0,
        family_share_pct=100.0,
        candidate_count=1,
        call=call,
        persist=persist,
        session_id=run_key.session_id,
        project=run_key.project,
    )
    return outcome.status


async def seed(sm: Sessionmaker, worker: str, **fields: Any) -> AgentRunKey | None:
    """The sources that *worker* reads: capture turns for enrichment, working turns for a digest
    and the finished run for an agent report."""
    if worker == "report":
        return await seed_report_run(sm)
    await seed_turns(sm, memories=worker == "digest", **fields)
    if worker == "digest":
        await allow_deep(sm, fields.get("user", USER), fields.get("project", PROJECT))


async def run(
    sm: Sessionmaker,
    monkeypatch: pytest.MonkeyPatch,
    worker: str,
    hook: Hook,
    run_key: AgentRunKey | None = None,
) -> int:
    """Run one batch of *worker* with *hook* inside its model call. Return what it stored."""
    if worker == "report":
        assert run_key is not None
        return int(await report_attempt(sm, monkeypatch, run_key, hook) == "completed")
    if worker == "enrichment":
        during(monkeypatch, enrichment, "embed_documents_classified", hook)
        return await enrichment.enrich_batch(sm)
    install(monkeypatch, Model(hook), "digest")
    return await consolidation.consolidate_working_to_episodic(sm)


async def writer_between_two_tables(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, worker: str, table: str
) -> None:
    """Purge the user and let a held writer finish right after the drain of *table*."""
    await seed(sm, worker)
    writer, release = await start_held(lambda hold: run(sm, monkeypatch, worker, hold))
    real = purge._drain

    async def drain(sessions: Any, model: Any, user_id: str, batch: int) -> int:
        deleted = await real(sessions, model, user_id, batch)
        if model.__tablename__ == table:
            release.set()
            await writer
        return deleted

    monkeypatch.setattr(purge, "_drain", drain)
    await erase(sm, "purge")
    assert writer.done()


_LOCK_WAITERS = text(
    "SELECT count(*) FROM pg_locks WHERE NOT granted AND pid IN "
    "(SELECT pid FROM pg_stat_activity WHERE datname = current_database())"
)


async def waits_for_a_lock(sm: Sessionmaker, task: asyncio.Task[Any]) -> bool:
    """PostgreSQL only. True when a statement of this database waits for a lock while *task*
    runs, False when *task* ends first."""
    while not task.done():
        async with sm() as session:
            if await session.scalar(_LOCK_WAITERS):
                return True
        await asyncio.sleep(0.02)
    return False


# A point inside each erase transaction, after its first statement.
_INSIDE_ERASE = {
    "session": (session_erasure, "_closure"),
    "project": (admin_projects, "delete_memory_labels_for_project"),
    "purge": (purge, "lock_for_erase"),
}


async def writer_meets_an_open_erase(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, worker: str, kind: str
) -> tuple[int, list[bool]]:
    """Let a held writer reach its check while the erase transaction is open. Return what the
    writer stored, and whether a statement waited for a lock."""
    run_key = await seed(sm, worker)
    writer, release = await start_held(lambda hold: run(sm, monkeypatch, worker, hold, run_key))
    waited: list[bool] = []

    async def meet() -> None:
        release.set()
        waited.append(await waits_for_a_lock(sm, writer))

    during(monkeypatch, *_INSIDE_ERASE[kind], meet)
    await erase(sm, kind)
    release.set()
    return await writer, waited


# The first write of each worker after its source check and before its commit.
_AFTER_THE_CHECK = {
    "enrichment": (session_memory, "insert_memories"),
    "digest": (session_memory, "promote_and_stamp"),
}


async def erase_meets_a_checked_writer(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, worker: str, kind: str
) -> tuple[int, list[bool]]:
    """Start the erase after the writer checked its sources and before it commits. Return what
    the writer stored, and whether the erase waited for a lock."""
    await seed(sm, worker)
    erasing: list[asyncio.Task[None]] = []
    waited: list[bool] = []

    async def start_the_erase() -> None:
        erasing.append(asyncio.ensure_future(erase(sm, kind)))
        waited.append(await waits_for_a_lock(sm, erasing[0]))

    during(monkeypatch, *_AFTER_THE_CHECK[worker], start_the_erase, before=True)

    async def nothing() -> None:
        return None

    result = await run(sm, monkeypatch, worker, nothing)
    await erasing[0]
    return result, waited


async def erase_inside_the_adjudicator_call(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, kind: str
) -> int:
    """Commit the erase inside the adjudicator call of a digest, before its write transaction."""
    await seed(sm, "digest")
    ran: list[str] = []

    async def erase_now() -> None:
        ran.append(kind)
        await erase(sm, kind)

    during(monkeypatch, consolidation, "adjudicate", erase_now)

    async def nothing() -> None:
        return None

    result = await run(sm, monkeypatch, "digest", nothing)
    assert ran == [kind]
    return result
