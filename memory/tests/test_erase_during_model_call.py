"""An erase that commits while a worker waits for a model call leaves no erased text behind.

Every test opens its own SQLite file through the default engine, so the worker and the erase use
separate connections. A hook inside the fake model call runs the erase, and ``asyncio.Event``
orders the two sides. The PostgreSQL cases are in test_memory_retention_pg.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, update

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.clients.embedder_client import current_embedder_model, get_embedder
from memtrunk_memory.ingestion import agent_report_facts as facts_stage
from memtrunk_memory.ingestion import consolidation, dedup_sweep, enrichment, mention_pass
from memtrunk_memory.ingestion import subagent_turn_facts as turns_stage
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.repositories import erase_guard, graph, purge, session_erasure, session_memory
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    DigestSpendDaily,
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelation,
    SessionMemory,
    SessionMemoryChunk,
    SubagentTurnFactRun,
)
from memtrunk_memory.shared.platform import engine
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from tests.dedup_sweep_support import script, verdict_per_pair
from tests.erase_race_support import (
    AGENT,
    CONSENT,
    ERASED,
    ERASED_TEXT,
    ERASES,
    KEPT,
    KEPT_TEXT,
    OTHER_PROJECT,
    PROJECT,
    REPORT,
    TS,
    USER,
    WORKERS,
    Hook,
    Model,
    Sessionmaker,
    add_row,
    allow_deep,
    configure,
    count,
    during,
    erase,
    install,
    leaks,
    report_attempt,
    run,
    seed,
    seed_report_run,
    seed_turns,
    start_held,
    stored,
    writer_between_two_tables,
)

DERIVED_ROLES = ("summary", "fact", "procedure", "agent_reported")


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "erase.db"


@pytest_asyncio.fixture
async def sm(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Sessionmaker]:
    url = f"sqlite+aiosqlite:///{db_path}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(db_path.parent))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    # A slow host must not turn the wait for a lock into an error.
    monkeypatch.setattr(engine, "SQLITE_BUSY_TIMEOUT_MS", 60_000)
    configure(monkeypatch)
    reset_memory_engine_for_testing()
    async with hooks_cli.local_memory():
        await api.set_memory_settings({"consolidationMaxRequestsPerMinute": 0.0})
        yield get_memory_sessionmaker()


async def _derived(sm: Sessionmaker) -> int:
    return await count(sm, SessionMemory, SessionMemory.role.in_(DERIVED_ROLES))


async def _assert_nothing_derived(sm: Sessionmaker) -> None:
    assert await leaks(sm) == []
    assert await _derived(sm) == 0
    for model in (MemoryEntity, MemoryEntityMention, MemoryRelation, SessionMemoryChunk):
        assert await count(sm, model) == 0, model.__tablename__


async def _nothing() -> None:
    return None


@pytest.mark.parametrize("worker", WORKERS)
async def test_a_worker_without_an_erase_stores_its_rows(sm, monkeypatch, worker: str) -> None:
    await seed(sm, worker)

    assert await run(sm, monkeypatch, worker, _nothing) > 0

    found = await leaks(sm)
    assert {"session_memory.content", "memory_entity.name"} <= set(found)
    assert await count(sm, MemoryEntityMention) > 0
    if worker == "digest":
        assert await count(sm, MemoryRelation) == 1
        roles = SessionMemory.role.in_(("summary", "fact", "procedure"))
        assert await count(sm, SessionMemory, roles) == 3


@pytest.mark.parametrize("kind", ERASES)
@pytest.mark.parametrize("worker", WORKERS)
async def test_no_erased_text_remains_after_an_erase_inside_the_model_call(
    sm, monkeypatch, worker: str, kind: str
) -> None:
    await seed(sm, worker)

    assert await run(sm, monkeypatch, worker, lambda: erase(sm, kind)) == 0

    await _assert_nothing_derived(sm)
    assert await count(sm, SessionMemory) == 0


async def test_a_project_delete_removes_relation_entities_of_a_committed_digest(
    sm, monkeypatch
) -> None:
    await seed(sm, "digest")
    assert await run(sm, monkeypatch, "digest", _nothing) == 1

    await erase(sm, "project")

    assert await leaks(sm) == []


async def test_a_batch_stores_the_turns_that_an_erase_left(sm, monkeypatch) -> None:
    await seed_turns(sm, memories=False)
    await seed_turns(sm, session_id=KEPT, text=KEPT_TEXT, memories=False)

    assert await run(sm, monkeypatch, "enrichment", lambda: erase(sm, "session")) == 2

    assert await leaks(sm) == []
    async with sm() as session:
        rows = (await session.scalars(select(SessionMemory))).all()
    assert [row.sessionId for row in rows] == [KEPT, KEPT]
    assert all(row.content.startswith(KEPT_TEXT) for row in rows)


async def test_a_discarded_digest_does_not_stop_the_other_sessions(sm, monkeypatch) -> None:
    await seed(sm, "digest")
    await seed(sm, "digest", session_id=KEPT, text=KEPT_TEXT)
    pending = [lambda: erase(sm, "session")]

    async def erase_one_time() -> None:
        if pending:
            await pending.pop()()

    assert await run(sm, monkeypatch, "digest", erase_one_time) == 1

    async with sm() as session:
        statement = select(SessionMemory.sessionId).where(SessionMemory.role == "summary")
        assert list(await session.scalars(statement)) == [KEPT]
    assert await count(sm, SessionMemory, SessionMemory.sessionId == ERASED) == 0


def _between_the_transactions(monkeypatch, sm: Sessionmaker, hook: Hook) -> Any:
    """A sessionmaker that runs *hook* after the memory commit of an enrichment batch and before
    the entity transaction opens."""
    armed: list[bool] = []
    real = session_memory.insert_memories

    async def insert(*args: Any, **kwargs: Any) -> list[int]:
        armed.append(True)
        return await real(*args, **kwargs)

    @contextlib.asynccontextmanager
    async def maker() -> AsyncIterator[Any]:
        if armed:
            armed.clear()
            await hook()
        async with sm() as session:
            yield session

    monkeypatch.setattr(session_memory, "insert_memories", insert)
    return maker


@pytest.mark.parametrize("kind", ERASES)
async def test_the_entity_pass_skips_a_memory_erased_between_its_transactions(
    sm, monkeypatch, kind: str
) -> None:
    await seed(sm, "enrichment")
    maker = _between_the_transactions(monkeypatch, sm, lambda: erase(sm, kind))

    assert await enrichment.enrich_batch(maker) == 2

    await _assert_nothing_derived(sm)


async def _unrelated(sm: Sessionmaker, ids: list[int], **fields: Any) -> list[dict[str, Any]]:
    """Store one unrelated row under each freed id of *ids* and return the rows as stored."""
    values: dict[str, Any] = {
        "sessionId": KEPT,
        "role": "assistant",
        "tier": "working",
        "content": KEPT_TEXT,
    }
    created = [await add_row(sm, **(values | fields)) for _ in ids]
    assert created == ids, "SQLite must give the freed ids to the new rows"
    return [await stored(sm, memory_id) for memory_id in created]


async def _assert_unchanged(sm: Sessionmaker, before: list[dict[str, Any]]) -> None:
    assert [await stored(sm, row["id"]) for row in before] == before


async def test_the_entity_pass_does_not_link_a_reused_id(sm, monkeypatch) -> None:
    await seed(sm, "enrichment")
    before: list[dict[str, Any]] = []

    async def replace() -> None:
        await erase(sm, "session")
        before.extend(await _unrelated(sm, [1, 2]))

    maker = _between_the_transactions(monkeypatch, sm, replace)

    await enrichment.enrich_batch(maker)

    await _assert_unchanged(sm, before)
    assert await count(sm, MemoryEntityMention) == 0
    assert await leaks(sm) == []


@pytest.mark.parametrize("kind", ERASES)
async def test_a_digest_leaves_a_row_with_a_reused_id_alone(sm, monkeypatch, kind: str) -> None:
    await seed(sm, "digest")
    before: list[dict[str, Any]] = []

    async def replace() -> None:
        await erase(sm, kind)
        before.extend(await _unrelated(sm, [1, 2]))

    assert await run(sm, monkeypatch, "digest", replace) == 0

    await _assert_unchanged(sm, before)
    await _assert_nothing_derived(sm)


async def _warm_the_embedder() -> str:
    await enrichment.embed_documents_classified(get_embedder(), ["warm"], log_prefix="test")
    model = current_embedder_model()
    assert model is not None
    return model


async def test_a_re_embed_does_not_write_to_a_row_with_a_reused_id(sm, monkeypatch) -> None:
    ids = await seed_turns(sm)
    await _warm_the_embedder()
    before: list[dict[str, Any]] = []

    async def replace() -> None:
        await erase(sm, "session")
        before.extend(await _unrelated(sm, ids))

    during(monkeypatch, enrichment, "embed_documents_classified", replace)

    await enrichment.reembed_batch(sm, chunk_backfill=False)

    await _assert_unchanged(sm, before)


async def test_an_embed_failure_does_not_charge_a_row_with_a_reused_id(sm, monkeypatch) -> None:
    ids = await seed_turns(sm)
    await _warm_the_embedder()
    before: list[dict[str, Any]] = []
    pending = [True]

    async def refuse(_embedder: Any, texts: list[str], **_kwargs: Any) -> Any:
        if pending:
            pending.clear()
            await erase(sm, "session")
            before.extend(await _unrelated(sm, ids))
        return [None] * len(texts), "rejected", "BadInput"

    monkeypatch.setattr(enrichment, "embed_documents_classified", refuse)

    await enrichment.reembed_batch(sm, chunk_backfill=False)

    await _assert_unchanged(sm, before)


LONG_TEXT = " ".join([ERASED_TEXT] * 30)


async def _seed_unchunked(sm: Sessionmaker) -> list[int]:
    ids = await seed_turns(sm, text=LONG_TEXT)
    await enrichment.reembed_batch(sm, chunk_backfill=False)
    return ids


async def _chunk(sm: Sessionmaker) -> int:
    model = current_embedder_model()
    assert model is not None
    return await enrichment._backfill_chunks(sm, embedder=get_embedder(), model=model)


async def test_the_chunk_backfill_stores_chunks_without_an_erase(sm) -> None:
    await _warm_the_embedder()
    await _seed_unchunked(sm)

    assert await _chunk(sm) == 2

    assert "session_memory_chunk.text" in await leaks(sm)


@pytest.mark.parametrize("kind", ERASES)
async def test_the_chunk_backfill_drops_the_chunks_of_an_erased_row(
    sm, monkeypatch, kind: str
) -> None:
    await _warm_the_embedder()
    await _seed_unchunked(sm)
    during(monkeypatch, enrichment, "_embed_chunk_texts", lambda: erase(sm, kind))

    assert await _chunk(sm) == 0

    await _assert_nothing_derived(sm)


async def test_the_chunk_backfill_leaves_a_row_with_a_reused_id_alone(sm, monkeypatch) -> None:
    await _warm_the_embedder()
    ids = await _seed_unchunked(sm)
    before: list[dict[str, Any]] = []

    async def replace() -> None:
        await erase(sm, "session")
        before.extend(await _unrelated(sm, ids))

    during(monkeypatch, enrichment, "_embed_chunk_texts", replace)

    assert await _chunk(sm) == 0

    await _assert_unchanged(sm, before)
    await _assert_nothing_derived(sm)


async def _seed_rollup(sm: Sessionmaker, *, turns: str) -> int:
    prior = await add_row(sm, content=ERASED_TEXT)
    await seed(sm, "digest", text=turns)
    return prior


async def _synthesize(sm: Sessionmaker, monkeypatch, hook: Hook) -> int:
    model = Model(hook, at="synthesis")
    install(monkeypatch, model, "digest", "synthesis")
    stored_sessions = await consolidation.consolidate_working_to_episodic(sm)
    assert "synthesis" in model.calls
    return stored_sessions


async def test_a_roll_up_is_stored_without_an_erase(sm, monkeypatch) -> None:
    prior = await _seed_rollup(sm, turns=KEPT_TEXT)

    assert await _synthesize(sm, monkeypatch, _nothing) == 1

    assert (await stored(sm, prior))["supersededBy"] is not None


@pytest.mark.parametrize("kind", ERASES)
async def test_no_erased_text_remains_after_an_erase_inside_the_synthesis_call(
    sm, monkeypatch, kind: str
) -> None:
    await _seed_rollup(sm, turns=ERASED_TEXT)

    assert await _synthesize(sm, monkeypatch, lambda: erase(sm, kind)) == 0

    await _assert_nothing_derived(sm)


async def test_a_roll_up_needs_the_prior_digest_that_it_read(sm, monkeypatch) -> None:
    prior = await _seed_rollup(sm, turns=KEPT_TEXT)

    async def remove_the_prior_digest() -> None:
        async with sm() as session, session.begin():
            await session.execute(delete(SessionMemory).where(SessionMemory.id == prior))

    assert await _synthesize(sm, monkeypatch, remove_the_prior_digest) == 0

    assert await _derived(sm) == 0


LEGACY = {
    "facts": consolidation.consolidate_episodic_to_semantic,
    "procedures": consolidation.consolidate_to_procedural,
}


async def _mine_digests(sm: Sessionmaker, monkeypatch, stage: str, hook: Hook) -> int:
    await allow_deep(sm)
    await add_row(sm, content=ERASED_TEXT)
    install(monkeypatch, Model(hook, at=stage), stage)
    assert (digests := await session_memory.get_unconsumed_digests(sm))
    return await LEGACY[stage](sm, digests)


@pytest.mark.parametrize("stage", LEGACY)
async def test_a_legacy_stage_stores_its_rows_without_an_erase(sm, monkeypatch, stage: str) -> None:
    assert await _mine_digests(sm, monkeypatch, stage, _nothing) == 1


@pytest.mark.parametrize("kind", ERASES)
@pytest.mark.parametrize("stage", LEGACY)
async def test_a_legacy_stage_drops_the_group_of_an_erased_digest(
    sm, monkeypatch, stage: str, kind: str
) -> None:
    assert await _mine_digests(sm, monkeypatch, stage, lambda: erase(sm, kind)) == 0

    await _assert_nothing_derived(sm)


async def _report_row(sm: Sessionmaker) -> int:
    return await add_row(
        sm,
        role="agent_reported",
        tier="agent_reported",
        content=REPORT,
        originClass="agent",
        sessionKind="subagent",
        consolidatedAt=TS,
    )


async def _always() -> bool:
    return True


async def _report_facts(sm: Sessionmaker, monkeypatch, hook: Hook) -> str:
    report_id = await _report_row(sm)
    monkeypatch.setattr(facts_stage, "agent_report_facts_enabled", lambda: True)
    monkeypatch.setattr(
        facts_stage.report_repository, "enrollment", AsyncMock(return_value=CONSENT)
    )
    job = facts_stage.ReportFactsJob(
        user_id=USER,
        project=PROJECT,
        session_id=ERASED,
        report_id=report_id,
        content=REPORT,
        ts=TS,
        subject_key="subject",
        consent=CONSENT,
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )
    return await facts_stage.extract_report_facts(
        sm,
        job,
        summarizer=Model(hook, at="single"),
        eligible=_always,
        limiter=RateLimiter(),
    )


async def test_report_facts_are_stored_without_an_erase(sm, monkeypatch) -> None:
    assert await _report_facts(sm, monkeypatch, _nothing) == "written"

    assert await _derived(sm) == 3


@pytest.mark.parametrize("kind", ERASES)
async def test_report_facts_of_an_erased_report_are_dropped(sm, monkeypatch, kind: str) -> None:
    status = await _report_facts(sm, monkeypatch, lambda: erase(sm, kind))

    assert status == "ineligible"
    await _assert_nothing_derived(sm)


async def _turn_facts(sm: Sessionmaker, monkeypatch, mode: str, hook: Hook) -> str:
    ids = await seed_turns(sm, role="assistant")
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
        session_id=ERASED,
        agent_id=AGENT,
        report_id=report_id,
        turn_ids=ids,
        ts=TS,
        consent=CONSENT,
        model="claude-haiku-4-5",
        pricing={"input": 3.0, "output": 15.0},
        cap=100.0,
        source_origins=frozenset({"agent"}),
    )
    return await turns_stage.run_subagent_turn_facts(
        sm,
        job,
        summarizer=Model(hook, at="single"),
        eligible=_always,
        limiter=RateLimiter(),
    )


@pytest.mark.parametrize("mode", ["on", "shadow"])
async def test_turn_facts_are_stored_without_an_erase(sm, monkeypatch, mode: str) -> None:
    assert await _turn_facts(sm, monkeypatch, mode, _nothing) == "written"

    assert await _derived(sm) > 1


@pytest.mark.parametrize("kind", ERASES)
@pytest.mark.parametrize("mode", ["on", "shadow"])
async def test_turn_facts_of_an_erased_run_are_dropped(
    sm, monkeypatch, mode: str, kind: str
) -> None:
    status = await _turn_facts(sm, monkeypatch, mode, lambda: erase(sm, kind))

    assert status == "ineligible"
    await _assert_nothing_derived(sm)
    assert await count(sm, SubagentTurnFactRun) == 0


@pytest.mark.parametrize("kind", ERASES)
async def test_an_agent_report_of_erased_turns_is_not_stored(sm, monkeypatch, kind: str) -> None:
    run_key = await seed_report_run(sm)

    status = await report_attempt(sm, monkeypatch, run_key, lambda: erase(sm, kind))

    assert status == "unknown"
    await _assert_nothing_derived(sm)


async def test_a_dropped_agent_report_stays_charged(sm, monkeypatch) -> None:
    run_key = await seed_report_run(sm)

    await report_attempt(sm, monkeypatch, run_key, lambda: erase(sm, "session"))

    async with sm() as session:
        assert max(await session.scalars(select(DigestSpendDaily.costUsd))) >= 0.01


ERASED_FACT = "The Quasarmarker primary on call engineer for the payments team is Maria"
KEPT_FACT = "The primary on call engineer for the payments team is Priya"


async def _seed_duplicates(sm: Sessionmaker) -> tuple[int, int]:
    """One fact from a digest of the erased session and a shorter one from the kept session. The
    sweep would fold them, and the erased row would be the survivor."""
    ids = []
    for session_id, fact in ((ERASED, ERASED_FACT), (KEPT, KEPT_FACT)):
        digest_id = await add_row(sm, sessionId=session_id, content="A digest of one session.")
        await consolidation.ingest_facts(
            sm,
            user_id=USER,
            facts=[{"text": fact, "type": "fact"}],
            source_ids=[digest_id],
            event_ts=TS,
            project=PROJECT,
        )
        async with sm() as session:
            statement = select(SessionMemory.id).where(SessionMemory.content == fact)
            ids.append(await session.scalar(statement))
    return ids[0], ids[1]


async def _sweep(sm: Sessionmaker, *, dry_run: bool = False) -> dict[str, Any]:
    return await dedup_sweep.run_dedup_sweep(sm, user_id=USER, project=PROJECT, dry_run=dry_run)


def _collect_labels(monkeypatch) -> list[str]:
    texts: list[str] = []

    async def hook(_session: Any, batch: Any) -> None:
        texts.extend(claim.text for claim in batch.claims)

    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [MemoryExtension(dedup_labels=hook)])
    return texts


async def test_the_sweep_folds_the_two_facts_without_an_erase(sm, monkeypatch) -> None:
    erased_fact, kept_fact = await _seed_duplicates(sm)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    labels = _collect_labels(monkeypatch)

    report = await _sweep(sm)

    assert report["merged"] == 1
    assert (await stored(sm, kept_fact))["supersededBy"] == erased_fact
    assert labels == [ERASED_FACT]


async def test_the_sweep_skips_a_cluster_with_an_erased_member(sm, monkeypatch) -> None:
    _erased_fact, kept_fact = await _seed_duplicates(sm)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    labels = _collect_labels(monkeypatch)
    before = await stored(sm, kept_fact)
    during(monkeypatch, dedup_sweep, "adjudicate", lambda: erase(sm, "session"))

    report = await _sweep(sm)

    assert (report["merged"], report["retired"], report["stamped"]) == (0, 0, 0)
    assert report["reported"] == 0
    assert [(c["action"], c["survivorId"], c["loserIds"]) for c in report["clusters"]] == [
        ("skipped", None, [])
    ]
    assert await stored(sm, kept_fact) == before
    assert labels == []
    assert await leaks(sm) == []


async def test_the_sweep_does_not_stamp_a_cluster_with_an_erased_member(sm, monkeypatch) -> None:
    _erased_fact, kept_fact = await _seed_duplicates(sm)
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    labels = _collect_labels(monkeypatch)
    during(monkeypatch, dedup_sweep, "adjudicate", lambda: erase(sm, "session"))

    report = await _sweep(sm)

    assert report["stamped"] == 0
    assert [c["action"] for c in report["clusters"]] == ["skipped"]
    assert (await stored(sm, kept_fact))["dedupCheckedAt"] is None
    assert labels == []


async def test_a_dry_run_hands_no_erased_claim_to_the_label_hook(sm, monkeypatch) -> None:
    await _seed_duplicates(sm)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    labels = _collect_labels(monkeypatch)
    during(monkeypatch, dedup_sweep, "adjudicate", lambda: erase(sm, "session"))

    await _sweep(sm, dry_run=True)

    assert labels == []


@pytest.mark.parametrize("worker", WORKERS)
async def test_the_source_check_comes_before_the_graph_writes(sm, monkeypatch, worker: str) -> None:
    order: list[str] = []
    check, upsert = erase_guard.surviving, graph.upsert_entities

    async def surviving(*args: Any, **kwargs: Any) -> set[int]:
        order.append("check")
        return await check(*args, **kwargs)

    async def upsert_entities(*args: Any, **kwargs: Any) -> dict[str, int]:
        order.append("graph")
        return await upsert(*args, **kwargs)

    for owner in (erase_guard, mention_pass):
        monkeypatch.setattr(owner, "surviving", surviving)
    for owner in (graph, mention_pass):
        monkeypatch.setattr(owner, "upsert_entities", upsert_entities)
    await seed(sm, worker)

    await run(sm, monkeypatch, worker, _nothing)

    assert order[0] == "check"
    assert "graph" in order


async def _job_row(sm: Sessionmaker, user: str = USER) -> ConsolidationJob:
    async with sm() as session:
        statement = select(ConsolidationJob).where(ConsolidationJob.userId == user)
        return (await session.scalars(statement)).one()


async def test_a_discarded_digest_charges_its_spend_and_releases_the_job(sm, monkeypatch) -> None:
    await seed(sm, "digest")
    await seed_turns(sm, project=OTHER_PROJECT, text=KEPT_TEXT)

    assert await run(sm, monkeypatch, "digest", lambda: erase(sm, "session")) == 0

    job = await _job_row(sm)
    assert (job.status, job.attempts, job.deferrals, job.claimedBy) == ("pending", 0, 0, None)
    assert job.lastDeferReason is None
    async with sm() as session:
        assert max(await session.scalars(select(DigestSpendDaily.costUsd))) > 0
    assert await _derived(sm) == 0

    await allow_deep(sm, project=OTHER_PROJECT)
    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    assert (await _job_row(sm)).status == "done"


async def test_the_spend_cap_stops_a_digest_whose_sources_change_on_every_call(
    sm, monkeypatch
) -> None:
    await api.set_memory_settings({"dailyDigestSpendCapUsd": 0.000001})
    await seed(sm, "digest")
    await seed(sm, "digest", session_id=KEPT, text=KEPT_TEXT, user="other-user")
    calls: list[str] = []

    async def change_the_sources() -> None:
        calls.append("digest")
        async with sm() as session, session.begin():
            await session.execute(
                update(SessionMemory)
                .where(SessionMemory.userId == USER, SessionMemory.tier == "working")
                .values(content=SessionMemory.content + "!")
            )

    assert await run(sm, monkeypatch, "digest", change_the_sources) == 1
    first_calls = len(calls)

    for _ in range(3):
        assert await consolidation.consolidate_working_to_episodic(sm) == 0

    assert len(calls) == first_calls == 2
    job = await _job_row(sm)
    assert (job.status, job.lastDeferReason) == ("pending", "budget_cap")
    assert (await _job_row(sm, "other-user")).status == "done"


def _write_lock_is_held(path: Path) -> bool:
    with contextlib.closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as other:
        try:
            other.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            return True
        other.execute("ROLLBACK")
        return False


async def test_a_session_erase_holds_the_write_lock_from_its_first_read(
    sm, monkeypatch, db_path: Path
) -> None:
    await seed(sm, "digest")
    writer, release = await start_held(lambda hold: run(sm, monkeypatch, "digest", hold))
    real = session_erasure.closure
    held: list[bool] = []

    async def closure(*args: Any, **kwargs: Any) -> Any:
        found = await real(*args, **kwargs)
        held.append(_write_lock_is_held(db_path))
        release.set()
        if not held[0]:
            await writer
        return found

    monkeypatch.setattr(session_erasure, "closure", closure)

    await erase(sm, "session")
    assert await writer == 0

    assert held == [True]
    await _assert_nothing_derived(sm)


async def test_a_writer_holds_the_write_lock_from_its_check(sm, monkeypatch, db_path: Path) -> None:
    await seed(sm, "enrichment")
    real = session_memory.insert_memories
    erasing: list[asyncio.Task[None]] = []

    async def insert(*args: Any, **kwargs: Any) -> list[int]:
        erasing.append(asyncio.ensure_future(erase(sm, "session")))
        if not _write_lock_is_held(db_path):
            await erasing[0]
        return await real(*args, **kwargs)

    monkeypatch.setattr(session_memory, "insert_memories", insert)

    await enrichment.enrich_batch(sm)
    await erasing[0]

    await _assert_nothing_derived(sm)


@pytest.mark.parametrize("table", purge.PURGE_TABLES)
@pytest.mark.parametrize("worker", WORKERS)
async def test_a_writer_between_two_tables_of_a_purge_leaves_nothing(
    sm, monkeypatch, worker: str, table: str
) -> None:
    await writer_between_two_tables(sm, monkeypatch, worker, table)

    await _assert_nothing_derived(sm)


async def test_the_kept_text_is_not_a_leak(sm) -> None:
    await seed_turns(sm, session_id=KEPT, text=KEPT_TEXT)
    assert await leaks(sm) == []
    await seed_turns(sm)
    assert await leaks(sm) == ["memory_capture_turn.content", "session_memory.content"]
