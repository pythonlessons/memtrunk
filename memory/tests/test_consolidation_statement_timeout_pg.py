"""Tier-2 integration proof that a SAVEPOINT cannot clobber the worker timeout override.

Runs ONLY against a live Postgres bed — skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set:

    MEMTRUNK_TEST_PG_DIRECT_URL   direct Postgres (no bouncer)   -> DATABASE_URL

It proves the one thing the SQLite/stub Tier-1 suite cannot: that
the two Postgres semantics this bug was made of really hold together on a real server.
The memory-pool ``after_begin`` listener fires for a SAVEPOINT begin as well as a
real one, and Postgres does NOT undo a ``SET LOCAL`` issued inside a savepoint when that
savepoint is RELEASEd — so before the guard, the fail-open GUC savepoint inside
``_apply_hnsw_scan_gucs`` silently dropped the shared digest transaction back to
the 5s default for every statement after it, and the consolidation worker's raised
``consolidationStatementTimeoutMs`` never governed the statements it exists to protect.

The effective timeout is read from ``pg_settings.setting`` rather than ``SHOW``: SHOW
renders 120000 as ``2min``, so an assertion on it would compare formatting, not value.

The module also proves the queue statements of a failing project and the charge of the mining stage.
Those cases run on a migrated scratch database with fixtures of their own.

So do the cases of the store of an early digest call (``consolidationLookahead``): its transaction
reads the known facts of now, and an erase that starts during that read waits for the store.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation, mining_spend
from memtrunk_memory.repositories import consolidation_jobs, parked_turns, session_memory
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import ConsolidationJob, SessionMemory
from memtrunk_memory.shared.platform import clock
from tests.erase_race_support import (
    PROJECT,
    USER,
    Model,
    allow_deep,
    configure,
    erase,
    install,
    seed_turns,
    waits_for_a_lock,
)
from tests.restated_support import fact
from tests.test_digest_queue_pg import PAST, _jobs, queue  # noqa: F401 (fixtures)
from tests.test_failed_digest_spend import DIGEST_COST, stored_spend
from tests.test_mining_spend import PROCEDURE_COST, _digest, _serve, _spent, _unmined
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

# Distinct from every default in play (the listener's 5000, the knob's 30000) so a stale
# value can never be mistaken for the override.
_WORKER_TIMEOUT_MS = 120_000


@pytest_asyncio.fixture
async def pg_memory_sessionmaker(monkeypatch):
    """Point settings at the live bed and yield the MEMORY sessionmaker — the only one whose
    sessions carry _MemoryPoolSession, hence the after_begin listener under test."""
    monkeypatch.setenv("DATABASE_URL", _DIRECT_URL)
    # Memory shares the bed's one database: these prove pool, lock and index behaviour, not the
    # two-database split.
    monkeypatch.setenv("MEMORY_DATABASE_URL", _DIRECT_URL)

    from memtrunk_memory.shared.platform import engine as db_engine
    from memtrunk_memory.shared.settings import get_memory_settings
    from memtrunk_memory.repositories.session_memory import reset_hnsw_capability_for_testing

    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    reset_hnsw_capability_for_testing()

    yield db_engine.get_memory_sessionmaker()

    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    reset_hnsw_capability_for_testing()
    get_memory_settings.cache_clear()


async def _statement_timeout(session) -> str:
    """This transaction's effective statement_timeout, raw milliseconds as a string."""
    sql = "SELECT setting FROM pg_settings WHERE name = 'statement_timeout'"
    return (await session.execute(text(sql))).scalar()


async def test_the_listener_bounds_a_fresh_memory_pool_transaction(pg_memory_sessionmaker) -> None:
    """Precondition for the two regressions below: the memory-pool listener really does fire on
    this bed, so a later reading of the 5s default means a re-fire — not an unbounded pool."""
    from memtrunk_memory.shared.settings import get_memory_settings

    async with pg_memory_sessionmaker() as session:
        configured = str(get_memory_settings().memory_db_statement_timeout_ms)
        assert await _statement_timeout(session) == configured


async def test_a_bare_savepoint_does_not_clobber_the_worker_override(
    pg_memory_sessionmaker,
) -> None:
    """The escape in its smallest form: any begin_nested() on the shared digest session."""
    from memtrunk_memory.ingestion.consolidation import _apply_worker_statement_timeout

    async with pg_memory_sessionmaker() as session:
        await _apply_worker_statement_timeout(session, _WORKER_TIMEOUT_MS)
        assert await _statement_timeout(session) == str(_WORKER_TIMEOUT_MS)
        async with session.begin_nested():
            pass
        assert await _statement_timeout(session) == str(_WORKER_TIMEOUT_MS)


async def test_the_real_hnsw_guc_savepoint_does_not_clobber_the_worker_override(
    pg_memory_sessionmaker,
) -> None:
    """The escape as production hits it: nearest_semantic_facts -> _apply_hnsw_scan_gucs,
    whose fail-open savepoint runs on the shared digest session."""
    from memtrunk_memory.repositories.session_memory import _apply_hnsw_scan_gucs
    from memtrunk_memory.ingestion.consolidation import _apply_worker_statement_timeout

    async with pg_memory_sessionmaker() as session:
        await _apply_worker_statement_timeout(session, _WORKER_TIMEOUT_MS)
        await _apply_hnsw_scan_gucs(session)
        assert await _statement_timeout(session) == str(_WORKER_TIMEOUT_MS)


async def _job(sm, job_id: int) -> ConsolidationJob:
    async with sm() as session:
        return await session.get(ConsolidationJob, job_id)


def _kept(job: ConsolidationJob) -> tuple[Any, ...]:
    return job.status, job.attempts, job.project, job.reviveCount, job.deadAt, job.lastError


async def test_a_success_of_another_project_keeps_the_failures(queue) -> None:
    (job_id,) = await _jobs(
        queue,
        1,
        status="claimed",
        attempts=2,
        project="/p/a",
        reviveCount=1,
        deadAt=PAST,
        lastError="Boom",
    )

    await consolidation_jobs.complete(
        queue, job_id, project="/p/b", remainder=True, failed_next=True
    )

    assert _kept(await _job(queue, job_id)) == ("pending", 2, "/p/a", 1, PAST, "Boom")
    (claimed,) = await consolidation_jobs.claim_batch(
        queue, limit=5, now=clock.now_iso(), claimed_by="w"
    )
    assert (claimed["deferrals"], claimed["lastDeferReason"]) == (1, None)
    await consolidation_jobs.complete(queue, job_id, project="/p/a", remainder=True)
    assert _kept(await _job(queue, job_id)) == ("pending", 0, "/p/a", 0, None, "Boom")


@pytest.mark.parametrize(("attempts", "named", "stored"), [
    (0, "/p/c", "/p/c"),
    (0, None, None),
    (2, "/p/c", "/p/a"),
    (2, None, "/p/a"),
])  # fmt: skip
async def test_a_gate_release_keeps_the_failing_project(
    queue, attempts: int, named: str | None, stored: str | None
) -> None:
    (job_id,) = await _jobs(queue, 1, status="claimed", attempts=attempts, project="/p/a")

    await consolidation_jobs.release(queue, job_id, reason="gate_off", project=named)

    job = await _job(queue, job_id)
    assert (job.status, job.lastDeferReason, job.project) == ("pending", "gate_off", stored)


@pytest.mark.parametrize(("attempts", "stored"), [(0, "/p/c"), (2, "/p/a")])
async def test_a_parked_job_with_failures_keeps_its_project(
    queue, attempts: int, stored: str
) -> None:
    (job_id,) = await _jobs(
        queue, 1, status="pending", lastDeferReason="gate_off", attempts=attempts, project="/p/a"
    )

    async with queue() as session:
        await parked_turns.store_project(session, [job_id], project="/p/c")
        await session.commit()

    assert (await _job(queue, job_id)).project == stored


async def test_the_mining_stage_charges_its_calls_and_skips_a_capped_user(
    queue, monkeypatch
) -> None:
    configure(monkeypatch)
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 1)
    monkeypatch.setattr(mining_spend, "effective_daily_digest_cap_usd", lambda: 1.0)
    capped = await _digest(queue, "capped-user")
    await _digest(queue, USER, minute=1)
    await _spent(queue, 1.0, "capped-user")
    server = _serve(monkeypatch)

    await consolidation._consolidate_and_mine(queue)

    assert server.calls == ["facts", "procedures"]
    assert await stored_spend(queue) == (DIGEST_COST + PROCEDURE_COST, 2)
    assert await _unmined(queue) == [capped]


class _Prompts(Model):
    """A digest model that keeps the session and the known facts of each call. Its digest has no
    graph data, because an erase refuses a relation with sources of two sessions."""

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[tuple[str, list[str]]] = []

    async def digest_session(
        self,
        turns: list[dict[str, Any]],
        *,
        known_facts: list[str] | None = None,
        progress: Any = None,
    ) -> dict[str, Any]:
        session_id = str(turns[0]["content"]).split()[0]
        self.prompts.append((session_id, list(known_facts or [])))
        return {"title": session_id, "summary": f"The user worked on {session_id}."}


async def _two_sessions(sm, monkeypatch) -> tuple[_Prompts, dict[str, int], list[str]]:
    """Two sessions of one user, each with a stored fact, and a lookahead of 2. The last list
    holds the session whose call starts early."""
    configure(monkeypatch)
    await api.set_memory_settings(
        {
            "consolidationLookahead": 2,
            "consolidationMaxConcurrency": 1,
            "consolidationMaxRequestsPerMinute": 0.0,
        }
    )
    facts = {}
    for session_id in ("s-a", "s-b"):
        await seed_turns(sm, session_id=session_id, text=session_id)
        content = f"The billing service of {session_id} keeps its invoices in the north vault."
        facts[session_id] = await fact(
            sm, content, userId=USER, sessionId=session_id, project=PROJECT
        )
    await allow_deep(sm)
    model = _Prompts()
    install(monkeypatch, model, "digest")
    early: list[str] = []
    real = consolidation._start_digest_prefetch

    def start(item: Any, *args: Any) -> Any:
        early.append(item.job["sessionId"])
        return real(item, *args)

    monkeypatch.setattr(consolidation, "_start_digest_prefetch", start)
    return model, facts, early


@pytest.fixture
def fresh_knobs():
    yield
    knob_store.reset_for_testing()


async def test_the_store_transaction_reads_the_facts_of_now(
    queue, fresh_knobs, monkeypatch
) -> None:
    model, facts, early = await _two_sessions(queue, monkeypatch)
    real = consolidation.plan_tiers
    deleted: list[str] = []

    async def plan(*args: Any, **kwargs: Any) -> Any:
        plans = await real(*args, **kwargs)
        if (session_id := kwargs["source_session_id"]) in early and not deleted:
            deleted.append(session_id)
            async with queue() as session, session.begin():
                await session.execute(
                    delete(SessionMemory).where(SessionMemory.id == facts[session_id])
                )
        return plans

    monkeypatch.setattr(consolidation, "plan_tiers", plan)

    assert await consolidation.consolidate_working_to_episodic(queue) == 2

    (session_id,) = early
    first, second = [known for session, known in model.prompts if session == session_id]
    assert deleted == early and first and second == []


async def test_an_erase_waits_for_the_store_of_an_early_result(
    queue, fresh_knobs, monkeypatch
) -> None:
    _, _, early = await _two_sessions(queue, monkeypatch)
    real = session_memory.top_known_facts
    erasing: list[asyncio.Task[None]] = []
    waited: list[bool] = []

    async def top(sm: Any, **kwargs: Any) -> Any:
        # Only the read of the store transaction brings its session.
        if kwargs.get("session") is not None and not erasing:
            erased = erase(queue, "session", session_id=kwargs["session_id"])
            erasing.append(asyncio.ensure_future(erased))
            waited.append(await waits_for_a_lock(queue, erasing[0]))
        return await real(sm, **kwargs)

    monkeypatch.setattr(session_memory, "top_known_facts", top)

    assert await consolidation.consolidate_working_to_episodic(queue) == 2
    await erasing[0]

    assert waited == [True]
    async with queue() as session:
        statement = select(SessionMemory.id).where(SessionMemory.sessionId == early[0])
        assert list(await session.scalars(statement)) == []


async def test_an_sql_error_in_the_store_read_drops_the_result_and_calls_again(
    queue, fresh_knobs, monkeypatch
) -> None:
    model, _, early = await _two_sessions(queue, monkeypatch)
    real = session_memory.top_known_facts
    failed: list[str] = []

    async def top(sm: Any, **kwargs: Any) -> Any:
        # Only the read of the store transaction brings its session.
        if (session := kwargs.get("session")) is not None and not failed:
            failed.append(kwargs["session_id"])
            await session.execute(text("SELECT 1 / 0"))
        return await real(sm, **kwargs)

    monkeypatch.setattr(session_memory, "top_known_facts", top)

    assert await consolidation.consolidate_working_to_episodic(queue) == 2

    assert failed == early
    assert len([1 for session_id, _ in model.prompts if session_id == early[0]]) == 2
    statement = select(SessionMemory.id).where(
        SessionMemory.sessionId == early[0], SessionMemory.role == "summary"
    )
    async with queue() as session:
        assert len(list(await session.scalars(statement))) == 1
