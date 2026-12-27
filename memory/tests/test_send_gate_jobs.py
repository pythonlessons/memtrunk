"""Memory goes off during a request of a digest job, so no further request of the job leaves.

The real worker runs with a real ``ApiSummarizer`` and the real embedder router, both over a mock
transport. The job goes back to the queue with no failed attempt, and only the sent calls are
charged.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from memtrunk_memory import api
from memtrunk_memory.clients import embedder_router
from memtrunk_memory.ingestion import consolidation, consolidation_memory_gate, summarizer
from memtrunk_memory.ingestion.consolidation_memory_gate import MemoryGateDiscard
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.ingestion.early_digest import EarlyResults
from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.shared.platform.clock import now_iso
from tests import test_failed_digest_spend as spend_tests
from tests.erase_race_support import (
    ERASED,
    ERASED_TEXT,
    PROJECT,
    TS,
    USER,
    Sessionmaker,
    add_row,
    allow_deep,
    during,
    seed_turns,
)
from tests.send_gate_support import (
    Embedders,
    add_person,
    after_off,
    cost,
    derived,
    job_row,
    serve_both,
    switch_memory,
)
from tests.test_failed_digest_spend import (
    ADJUDICATOR_COST,
    DIGEST_COST,
    DIGEST_ESTIMATE,
    FACT,
    NOT_A_DIGEST,
    SMALL_COST,
    VERDICT_REPLY,
    Reply,
    Server,
    answer,
    digest,
    http_error,
    install,
    model,
    stored_candidate,
)

sm = spend_tests.sm  # The database of each case.

# The row that exists before the job: the stored fact that each new claim is judged against.
NOTHING_WRITTEN = ["fact"]
BACK_IN_THE_QUEUE = ("pending", "user_memory_off", 0)


async def _job(
    sm: Sessionmaker,
    monkeypatch: pytest.MonkeyPatch,
    server: Server,
    *,
    sign_in: bool = True,
) -> Embedders:
    install(monkeypatch, server, "digest", "synthesis", "adjudicator")
    if sign_in:
        await add_person(sm, monkeypatch)
    else:
        await allow_deep(sm)
    await seed_turns(sm)
    await stored_candidate(sm, monkeypatch)
    return Embedders(monkeypatch)


async def _tick(sm: Sessionmaker) -> None:
    await consolidation.consolidate_working_to_episodic(sm)


def _two_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (1, 1))  # One turn each.
    # Concurrent chunks can pass their reads before the first request turns memory off.
    monkeypatch.setattr(summarizer, "_DIGEST_CHUNK_CONCURRENCY", 1)


SECOND_REQUESTS: dict[str, tuple[Reply, float]] = {
    "chunk": (digest(), DIGEST_COST),
    "stricter_retry": (answer(NOT_A_DIGEST, DIGEST_COST), DIGEST_COST),
    # A failed request has no known cost, so the estimate is charged.
    "failover_candidate": (http_error(500), DIGEST_ESTIMATE),
}


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
@pytest.mark.parametrize("second", SECOND_REQUESTS)
async def test_a_digest_job_sends_no_second_request_with_memory_off(
    sm, monkeypatch, second: str, off: bool
):
    first, charged = SECOND_REQUESTS[second]
    server = Server(
        digest=[after_off(sm, first) if off else first, digest(SMALL_COST)],
        adjudicator=[VERDICT_REPLY],
    )
    embedders = await _job(sm, monkeypatch, server)
    if second == "chunk":
        _two_chunks(monkeypatch)
    if second == "failover_candidate":
        serve_both(monkeypatch, "digest")

    await _tick(sm)

    if not off:
        assert server.calls.count("digest") == 2
        return
    assert (server.calls, embedders.requests) == (["digest"], [])
    assert await job_row(sm) == BACK_IN_THE_QUEUE
    assert await cost(sm) == pytest.approx(charged)
    assert await derived(sm) == NOTHING_WRITTEN


async def test_a_failed_read_sends_nothing_more(sm, monkeypatch):
    async def unread(*_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("the database is gone")

    async def break_the_read() -> Any:
        monkeypatch.setattr(consolidation_memory_gate, "read_deep_scope", unread)
        return await answer(NOT_A_DIGEST, DIGEST_COST)()

    server = Server(digest=[break_the_read, digest()], adjudicator=[VERDICT_REPLY])
    embedders = await _job(sm, monkeypatch, server)

    await _tick(sm)

    assert (server.calls, embedders.requests) == (["digest"], [])
    assert await job_row(sm) == ("pending", "turn_load_error", 0)
    assert await cost(sm) == pytest.approx(DIGEST_COST)


async def test_a_refused_first_request_owes_nothing(sm, monkeypatch):
    server = Server(digest=[digest()], adjudicator=[VERDICT_REPLY])
    embedders = await _job(sm, monkeypatch, server)
    during(
        monkeypatch, consolidation, "_known_facts_for_digest", lambda: switch_memory(sm, on=False)
    )

    await _tick(sm)

    assert (server.calls, embedders.requests) == ([], [])
    assert await job_row(sm) == BACK_IN_THE_QUEUE
    assert await cost(sm) is None


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
async def test_the_synthesis_sends_no_further_request_with_memory_off(sm, monkeypatch, off):
    failed = http_error(500)
    server = Server(
        digest=[digest(), after_off(sm, failed) if off else failed, digest(SMALL_COST)],
        adjudicator=[VERDICT_REPLY],
    )
    await api.set_memory_settings({"memorySynthesisEnabled": True})
    embedders = await _job(sm, monkeypatch, server)
    serve_both(monkeypatch, "synthesis")
    await add_row(sm, content="An earlier digest of the session.", consolidatedAt=TS)

    await _tick(sm)

    if not off:
        assert server.calls.count("digest") == 3
        return
    assert (server.calls, embedders.requests) == (["digest", "digest"], [])
    assert await job_row(sm) == BACK_IN_THE_QUEUE
    assert await cost(sm) == pytest.approx(DIGEST_COST)


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
async def test_the_adjudicator_sends_nothing_after_the_claim_embedding(sm, monkeypatch, off):
    server = Server(digest=[digest()], adjudicator=[VERDICT_REPLY])
    embedders = await _job(sm, monkeypatch, server)

    async def on_claims(texts: list[str]) -> int:
        if off and texts == [FACT]:
            await switch_memory(sm, on=False)
        return 200

    embedders.on_request = on_claims

    await _tick(sm)

    assert [texts for _url, texts in embedders.requests][1:] == [[FACT]]
    if not off:
        assert server.calls == ["digest", "adjudicator"]
        return
    assert server.calls == ["digest"]
    assert await job_row(sm) == BACK_IN_THE_QUEUE
    assert await cost(sm) == pytest.approx(DIGEST_COST)
    assert await derived(sm) == NOTHING_WRITTEN


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
async def test_no_second_embedder_endpoint_gets_the_text_with_memory_off(sm, monkeypatch, off):
    server = Server(digest=[digest()], adjudicator=[VERDICT_REPLY])
    embedders = await _job(sm, monkeypatch, server)
    recorded: list[str] = []
    resets: list[bool] = []
    weights = embedder_router.embedder_weights
    monkeypatch.setattr(weights, "record_call_latency", lambda url, _sec: recorded.append(url))
    monkeypatch.setattr(embedder_router, "reset_health_cache", lambda: resets.append(True))

    async def fail_the_first(_texts: list[str]) -> int:
        if len(embedders.requests) > 1:
            return 200
        if off:
            await switch_memory(sm, on=False)
        return 503

    embedders.on_request = fail_the_first

    await _tick(sm)

    if not off:
        assert [url for url, _texts in embedders.requests[:2]] == ["embed0.test", "embed1.test"]
        return
    assert [url for url, _texts in embedders.requests] == ["embed0.test"]
    assert server.calls == ["digest"]
    assert await job_row(sm) == BACK_IN_THE_QUEUE
    assert await derived(sm) == NOTHING_WRITTEN

    # The refusal left no state in the pool: a live call draws the same endpoint as before.
    assert (recorded, resets, embedder_router._health_cache) == ([], [], {})
    await asyncio.to_thread(embedders.router.embed_documents, ["a live query"])
    assert embedders.requests[-1] == ("embed0.test", ["a live query"])


async def test_a_refused_job_writes_nothing_when_memory_is_on_again(sm, monkeypatch):
    server = Server(digest=[digest()], adjudicator=[VERDICT_REPLY])
    embedders = await _job(sm, monkeypatch, server)

    async def off_during_the_digest_embedding(_texts: list[str]) -> int:
        await switch_memory(sm, on=False)
        return 200

    embedders.on_request = off_during_the_digest_embedding
    during(monkeypatch, consolidation, "plan_tiers", lambda: switch_memory(sm, on=True))

    await _tick(sm)

    assert (server.calls, len(embedders.requests)) == (["digest"], 1)
    assert await derived(sm) == NOTHING_WRITTEN
    assert await job_row(sm) == BACK_IN_THE_QUEUE


async def test_local_mode_runs_the_whole_job(sm, monkeypatch):
    server = Server(digest=[digest()], adjudicator=[VERDICT_REPLY])
    embedders = await _job(sm, monkeypatch, server, sign_in=False)

    await _tick(sm)

    assert (server.calls, len(embedders.requests)) == (["digest", "adjudicator"], 2)
    assert (await job_row(sm))[0] == "done"


async def test_local_mode_reads_the_project_switch_before_each_request(sm, monkeypatch):
    async def project_off() -> Any:
        async def off(*_args: Any, **_kwargs: Any) -> Any:
            return consolidation_memory_gate.DeepScope(set(), {PROJECT})

        monkeypatch.setattr(consolidation_memory_gate, "read_deep_scope", off)
        return await answer(NOT_A_DIGEST, DIGEST_COST)()

    server = Server(digest=[project_off, digest()], adjudicator=[VERDICT_REPLY])
    await _job(sm, monkeypatch, server, sign_in=False)

    await _tick(sm)

    assert server.calls == ["digest"]
    assert await job_row(sm) == ("pending", "gate_off", 0)


async def _early_call(sm: Sessionmaker) -> consolidation._DigestPrefetch:
    """Start the digest call of one claimed job ahead of the job."""
    await consolidation_jobs.enqueue_idle_sessions(sm, sessions=[(USER, ERASED)], now=now_iso())
    (job,) = await consolidation_jobs.claim_batch(sm, limit=1, now=now_iso(), claimed_by="test")
    turns = [{"id": 1, "role": "user", "content": ERASED_TEXT, "ts": TS}]
    item = consolidation._Runnable(
        job, turns, PROJECT, [model()], True, DIGEST_ESTIMATE, None, False, None
    )
    return consolidation._start_digest_prefetch(
        item, RateLimiter(), asyncio.Semaphore(1), sm, EarlyResults()
    )


async def test_the_early_call_sends_no_stricter_retry_with_memory_off(sm, monkeypatch):
    server = Server(digest=[after_off(sm, answer(NOT_A_DIGEST, DIGEST_COST)), digest()])
    await _job(sm, monkeypatch, server)

    prefetch = await _early_call(sm)
    with pytest.raises(MemoryGateDiscard):
        await prefetch.task

    assert server.calls == ["digest"]
    assert (prefetch.meter.attempts, prefetch.meter.settled, prefetch.prompt.sent) == (
        1,
        False,
        True,
    )


async def test_an_early_call_refused_before_its_request_owes_nothing(sm, monkeypatch):
    server = Server(digest=[digest()])
    await _job(sm, monkeypatch, server)
    real, reads = consolidation.require_memory_still_on, []

    async def off_after_the_last_read(*args: Any) -> None:
        await real(*args)
        reads.append(args)
        if len(reads) == 2:
            await switch_memory(sm, on=False)

    monkeypatch.setattr(consolidation, "require_memory_still_on", off_after_the_last_read)

    prefetch = await _early_call(sm)
    with pytest.raises(MemoryGateDiscard):
        await prefetch.task

    assert server.calls == []
    assert (prefetch.meter.settled, prefetch.prompt.sent) == (True, False)


@pytest.mark.parametrize("off", [True, False], ids=["off", "on"])
async def test_the_after_digest_hook_sends_nothing_with_memory_off(sm, monkeypatch, off: bool):
    server = Server(digest=[digest()], adjudicator=[VERDICT_REPLY])
    await _job(sm, monkeypatch, server)

    async def judge(_sm: Any, **_kwargs: Any) -> None:
        if off:
            await switch_memory(sm, on=False)
        await model().complete_adjudication("Judge the digest.", "stored text", max_tokens=32)

    monkeypatch.setattr(consolidation, "judge_after_digest", judge)
    monkeypatch.setattr(consolidation, "USEFULNESS_TIMEOUT_S", 5.0)

    await _tick(sm)

    hook = [] if off else ["digest"]  # The server counts an unknown system prompt as a digest.
    assert server.calls == ["digest", "adjudicator", *hook]
    # The digest is stored, so a refused hook neither releases the job nor changes its charge.
    assert (await job_row(sm))[0] == "done"
    assert len(await derived(sm)) > 1
    assert await cost(sm) == DIGEST_COST + ADJUDICATOR_COST
