"""The daily spend cap holds for each further request of a digest chunk.

Each test runs the real worker on its own SQLite file with the real ``ApiSummarizer``, and
``digest_split_support`` stands in for the model. The estimate of a job is fixed at
``JOB``, and a further request of an unpriced model reserves the floor, ``REQUEST``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import delete, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import (
    consolidation,
    digest_cap,
    digest_charge,
    summarizer,
    summarizer_resolution,
)
from memtrunk_memory.ingestion.spend_meter import SpendBasis, current_spend_meter
from memtrunk_memory.ingestion.summarizer import ApiSummarizer, FakeSummarizer
from memtrunk_memory.repositories import consolidation_jobs, digest_spend
from memtrunk_memory.shared.models import ConsolidationJob, DigestSpendDaily
from memtrunk_memory.shared.platform.clock import iso_after_seconds, now_iso
from tests import test_dead_revive as revive
from tests import test_digest_chunk_coverage as coverage
from tests.digest_split_support import (
    Reply,
    Request,
    StandIn,
    always_cut_invalid,
    cut,
    model_of,
    session_text,
    turns,
    whole,
)
from tests.erase_race_support import ERASED, USER, Sessionmaker, add_row, allow_deep, install

pytestmark = pytest.mark.asyncio

sm = coverage.sm
_job, _digests, _due = coverage._job, coverage._digests, revive._due
JOB, REQUEST = 0.01, 0.005
RUNS_TO_THE_END = revive.THRESHOLD + consolidation._QUEUE_DEFAULTS["consolidationDeadReviveMax"]


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    """A retry wait that passes midnight UTC would decide the next chance in place of the cap."""
    for key in ("consolidationBackoffBaseSec", "consolidationGateDeferSec"):
        monkeypatch.setitem(consolidation._QUEUE_DEFAULTS, key, 0.0)


async def _worker(
    monkeypatch: pytest.MonkeyPatch, reply: Reply, *, cap: float, **settings: Any
) -> StandIn:
    await api.set_memory_settings({"dailyDigestSpendCapUsd": cap, **settings})
    monkeypatch.setattr(consolidation, "_estimate_digest_cost_usd", lambda *_a, **_k: JOB)
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (60, 60))
    stand_in = StandIn(reply)
    install(monkeypatch, model_of(monkeypatch, stand_in), "digest")
    return stand_in


async def _seed(sm: Sessionmaker, session: list[dict[str, Any]], session_id: str = ERASED) -> list:
    await allow_deep(sm)
    return [
        await add_row(
            sm,
            sessionId=session_id,
            role="user",
            tier="working",
            ts=turn["ts"],
            content=turn["content"],
        )
        for turn in session
    ]


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


async def _spent(sm: Sessionmaker) -> float:
    return await digest_spend.get_daily_cost(sm, user_id=USER, bucket_day=_today())


def _next_day() -> str:
    return f"{datetime.now(UTC).date() + timedelta(days=1)}T00:00:00.000Z"


async def _failed_on_the_cap(sm: Sessionmaker) -> None:
    """The job failed one time, its turns wait, and it does not run again today."""
    job = await _job(sm)
    assert (job.status, job.attempts, job.lastError) == ("failed", 1, "SummarizerDailyCapError")
    assert job.nextAttemptAt == _next_day()
    assert await _digests(sm) == []


def _one_fact(request: Request) -> tuple[str, bool]:
    return cut(request.prompt, 1), True


async def test_a_refused_split_takes_nothing_and_a_later_day_reads_the_turns(sm, monkeypatch):
    ids = await _seed(sm, turns(1, 12_000))
    stand_in = await _worker(monkeypatch, _one_fact, cap=JOB + REQUEST / 2)

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 1
    await _failed_on_the_cap(sm)
    assert await _spent(sm) == pytest.approx(JOB)

    async with sm() as session, session.begin():
        await session.execute(delete(DigestSpendDaily))
    await _due(sm)
    await api.set_memory_settings({"dailyDigestSpendCapUsd": 1.0})
    install(monkeypatch, model_of(monkeypatch, StandIn(lambda r: (whole(r.prompt), False))), "digest")
    await consolidation.consolidate_working_to_episodic(sm)

    (digest,) = await _digests(sm)
    assert digest.sourceIds == ids


async def test_the_cap_ends_a_split_of_one_message_in_the_middle(sm, monkeypatch):
    """One further request fits. The first half goes out, and the second half does not."""
    await _seed(sm, turns(1, 12_000))
    stand_in = await _worker(monkeypatch, _one_fact, cap=JOB + 1.5 * REQUEST)

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 2
    await _failed_on_the_cap(sm)
    assert await _spent(sm) == pytest.approx(JOB + REQUEST)


async def test_the_cap_ends_a_split_of_turns_in_the_middle_and_keeps_the_first_half(
    sm, monkeypatch
):
    ids = await _seed(sm, turns(2, 6_000))

    def reply(request: Request) -> tuple[str, bool]:
        if "claim-2" in session_text(request.prompt):
            return _one_fact(request)
        return whole(request.prompt), False

    stand_in = await _worker(monkeypatch, reply, cap=JOB + 1.5 * REQUEST)

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 2
    (digest,) = await _digests(sm)
    assert digest.sourceIds == ids[:1]
    assert (await _job(sm)).nextAttemptAt == _next_day()


async def test_a_cap_stop_after_a_failed_half_names_the_cap(sm, monkeypatch):
    """The first half fails for itself, and the cap refuses the second half."""
    await _seed(sm, turns(2, 6_000))
    stand_in = await _worker(monkeypatch, always_cut_invalid, cap=JOB + 1.5 * REQUEST)

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 2
    await _failed_on_the_cap(sm)


@pytest.mark.parametrize("capped", [2, 1], ids=["each_chunk", "one_chunk"])
async def test_a_cap_stop_among_chunks_keeps_the_other_chunk_or_names_the_cap(
    sm, monkeypatch, capped
):
    ids = await _seed(sm, turns(2, 12_000))

    def reply(request: Request) -> tuple[str, bool]:
        if capped == 2 or "claim-2" in session_text(request.prompt):
            return _one_fact(request)
        return whole(request.prompt), False

    stand_in = await _worker(monkeypatch, reply, cap=JOB + REQUEST / 2)
    # One turn in each chunk.
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (1, 1))

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 2
    if capped == 2:
        await _failed_on_the_cap(sm)
    else:
        (digest,) = await _digests(sm)
        assert digest.sourceIds == ids[:1]


async def test_a_job_that_dies_on_the_cap_gets_no_new_chance_today(sm, monkeypatch):
    await _seed(sm, turns(1, 12_000))
    await _worker(
        monkeypatch, _one_fact, cap=JOB + REQUEST / 2, consolidationDeadLetterThreshold=1
    )
    # The wait for a dead job ends in the past, so only the cap decides the time.
    past = "2000-01-01T00:00:00.000Z"
    monkeypatch.setattr(consolidation_jobs.clock, "iso_after_seconds", lambda _seconds: past)

    await consolidation.consolidate_working_to_episodic(sm)

    job = await _job(sm)
    assert (job.status, job.reviveNotBefore) == ("dead", _next_day())


async def test_a_job_at_the_cap_ends_dead_after_one_request_on_each_day(sm, monkeypatch):
    await _seed(sm, turns(1, 12_000))
    stand_in = await _worker(monkeypatch, always_cut_invalid, cap=JOB + REQUEST / 2)

    for _day in range(RUNS_TO_THE_END + 5):
        await consolidation.consolidate_working_to_episodic(sm)
        await _due(sm)
        async with sm() as session, session.begin():
            await session.execute(delete(DigestSpendDaily))

    job = await _job(sm)
    assert job.status == "dead" and job.reviveCount == RUNS_TO_THE_END - revive.THRESHOLD
    assert job.lastError == "SummarizerDailyCapError"
    assert len(stand_in.requests) == RUNS_TO_THE_END


async def test_a_job_over_the_cap_waits_and_sends_nothing(sm, monkeypatch):
    await _seed(sm, turns(1, 12_000))
    stand_in = await _worker(monkeypatch, always_cut_invalid, cap=JOB + REQUEST / 2)

    for _tick in range(8):
        await consolidation.consolidate_working_to_episodic(sm)
        await _due(sm)

    # The second run is under the cap when it starts. Then the cap is passed.
    assert len(stand_in.requests) == 2
    assert await _spent(sm) == pytest.approx(2 * JOB)


async def test_the_cap_stops_the_stricter_retry_and_the_failure_counts(sm, monkeypatch):
    await _seed(sm, turns(1, 1_000))
    short = "<digest><summary>short</summary></digest>"
    stand_in = await _worker(monkeypatch, lambda r: (short, False), cap=JOB + REQUEST / 2)

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 1
    await _failed_on_the_cap(sm)


async def test_a_chunk_that_the_cap_stopped_sends_nothing_to_the_next_model(sm, monkeypatch):
    await _seed(sm, turns(1, 12_000))
    stand_in = await _worker(monkeypatch, always_cut_invalid, cap=JOB + REQUEST / 2)
    models = [model_of(monkeypatch, stand_in), model_of(monkeypatch, stand_in)]

    async def both(*_args: Any, **_kwargs: Any) -> list[Any]:
        return models

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", both)

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 1
    assert (await _job(sm)).attempts == 1


@pytest.mark.parametrize("lookahead", [1, 2])
async def test_two_jobs_of_one_person_cannot_both_take_the_last_room(sm, monkeypatch, lookahead):
    await _seed(sm, turns(1, 12_000))
    await _seed(sm, turns(1, 12_000, first=2), session_id="other")
    stand_in = await _worker(
        monkeypatch, _one_fact, cap=2 * JOB + 1.5 * REQUEST, consolidationLookahead=lookahead
    )
    model_post, both = stand_in.post, asyncio.Event()

    async def together(*args: Any, **kwargs: Any) -> tuple[str, bool]:
        """Each first request waits for the other, so both jobs reach the check together."""
        reply = await model_post(*args, **kwargs)
        if len(stand_in.requests) >= 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=10)
        return reply

    install(monkeypatch, model_of(monkeypatch, _with_post(stand_in, together)), "digest")

    # One job gets the further request and then the cap stops it. The other one gets none.
    assert await consolidation.consolidate_working_to_episodic(sm) == 0

    assert len(stand_in.requests) == 3
    assert await _spent(sm) == pytest.approx(2 * JOB + REQUEST)


def _with_post(stand_in: StandIn, post: Any) -> StandIn:
    wrapped = StandIn(stand_in.reply, stand_in.requests, stand_in.events)
    wrapped.post = post  # type: ignore[method-assign]
    return wrapped


async def test_a_charged_job_no_longer_holds_its_estimate(sm, monkeypatch):
    await _seed(sm, turns(1, 12_000))
    await _seed(sm, turns(1, 12_000, first=2), session_id="other")
    stand_in = await _worker(
        monkeypatch, _one_fact, cap=2 * JOB + 5.4 * REQUEST, consolidationMaxConcurrency=1
    )

    await consolidation.consolidate_working_to_episodic(sm)

    # Each job sends its message and both halves.
    assert len(stand_in.requests) == 6


async def _checked(sm: Sessionmaker, model: Any, cost: float | None = None) -> bool:
    with digest_cap.batch(sm, bucket_day=_today(), cap_usd=1.0, held=[]), digest_cap.person(USER):
        async with digest_cap.request(model, 1, further=True, estimate=REQUEST) as allowed:
            if cost is not None and (meter := current_spend_meter()) is not None:
                meter.begin_attempt()
                meter.record_known(cost, SpendBasis.PROVIDER_REPORTED_PRICED)
    return allowed


async def test_a_further_request_settles_with_its_cost(sm):
    assert await _checked(sm, FakeSummarizer(), cost=0.02)
    assert await _spent(sm) == pytest.approx(0.02)


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_a_further_request_that_sent_nothing_gives_its_room_back(sm, error):
    with (
        pytest.raises(error),
        digest_cap.batch(sm, bucket_day=_today(), cap_usd=1.0, held=[]),
        digest_cap.person(USER),
    ):
        async with digest_cap.request(FakeSummarizer(), 1, further=True, estimate=REQUEST):
            raise error("no request went out")

    assert await _spent(sm) == pytest.approx(0.0)


async def test_a_candidate_with_its_own_cap_stays_below_it(sm):
    model = FakeSummarizer()
    digest_cap.limit_candidate(model, REQUEST / 2)

    assert not await _checked(sm, model)
    assert await _checked(sm, FakeSummarizer())


async def test_the_resolver_gives_the_fallback_summarizer_its_cap(sm, monkeypatch):
    fallback = summarizer_resolution._Fallback(FakeSummarizer(), 0.5)
    seen: list[tuple[Any, float]] = []

    async def entitled(*_args: Any) -> Any:
        return fallback

    async def under(*_args: Any) -> bool:
        return True

    monkeypatch.setattr(summarizer_resolution, "_entitled_fallback", entitled)
    monkeypatch.setattr(summarizer_resolution, "_under_daily_cap", under)
    monkeypatch.setattr(digest_cap, "limit_candidate", lambda *args: seen.append(args))

    await summarizer_resolution.resolve_summarizer_for_user(sm, USER, "digest")

    assert seen == [(fallback.summarizer, 0.5)]


@pytest.mark.parametrize(
    ("answer", "kept"),
    [
        (httpx.Response(401, json={"error": {"message": "no such key"}}), 0.0),
        (httpx.ConnectError("no connection"), 0.0),
        (httpx.ReadTimeout("no answer"), REQUEST),
    ],
    ids=["refused", "no_connection", "no_answer"],
)
async def test_a_further_request_keeps_its_estimate_only_when_it_can_be_billed(sm, answer, kept):
    def handle(_request: httpx.Request) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        return answer

    base = "http://model.invalid"
    model = ApiSummarizer(base_url=base, api_key="k", model="m")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with (
            pytest.raises(summarizer.SummarizerError),
            digest_cap.batch(sm, bucket_day=_today(), cap_usd=1.0, held=[]),
            digest_cap.person(USER),
        ):
            async with digest_cap.request(model, 1, further=True, estimate=REQUEST):
                await model._post_once(client, base, "k", "m", "system", "prompt", 10)

    assert await _spent(sm) == pytest.approx(kept)


async def test_a_cancel_during_the_reservation_gives_the_room_back(sm, monkeypatch):
    reserve, reserved, go_on = digest_cap._reserve, asyncio.Event(), asyncio.Event()

    async def held_up(*args: Any) -> bool:
        done = await reserve(*args)
        reserved.set()
        await go_on.wait()
        return done

    monkeypatch.setattr(digest_cap, "_reserve", held_up)
    request = asyncio.create_task(_checked(sm, FakeSummarizer(), cost=0.02))
    await asyncio.wait_for(reserved.wait(), timeout=10)
    assert await _spent(sm) == pytest.approx(REQUEST)

    request.cancel()
    await asyncio.sleep(0)
    go_on.set()

    with pytest.raises(asyncio.CancelledError):
        await request
    assert await _spent(sm) == pytest.approx(0.0)


async def test_a_lost_database_stops_the_request_and_a_lost_record_keeps_the_estimate(
    sm, monkeypatch
):
    async def lost(*_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("the database is gone")

    with monkeypatch.context() as patch, pytest.raises(ConnectionError):
        patch.setattr(digest_spend, "reserve_daily_cost", lost)
        await _checked(sm, FakeSummarizer())
    assert await _spent(sm) == pytest.approx(0.0)

    monkeypatch.setattr(digest_spend, "adjust_daily_cost", lost)
    assert await _checked(sm, FakeSummarizer(), cost=0.001)
    assert await _spent(sm) == pytest.approx(REQUEST)


async def _run_that_dies_in_a_further_request(sm: Sessionmaker, session_id: str = ERASED) -> bool:
    """One run of the job of *session_id* that leaves what a dead process leaves: a claim and,
    when the job may send a further request, a reservation that no record of a cost settles."""
    await consolidation_jobs.enqueue_idle_sessions(sm, sessions=[(USER, session_id)], now=now_iso())
    (job,) = await consolidation_jobs.claim_batch(sm, limit=1, now=now_iso(), claimed_by="gone")
    with (
        digest_cap.batch(sm, bucket_day=_today(), cap_usd=1.0, held=[]),
        digest_cap.person(USER, reclaimed=digest_charge.reclaimed(job)),
    ):
        async with digest_cap.request(FakeSummarizer(), 1, further=True, estimate=REQUEST) as sent:
            pass
    return sent


async def test_repeated_crashes_of_one_job_keep_one_estimate(sm):
    sent = []
    for _run in range(4):
        sent.append(await _run_that_dies_in_a_further_request(sm))
        later = iso_after_seconds(1)
        assert await consolidation_jobs.reclaim_stale_claimed(
            sm, now_iso(), claim_cutoff_iso=later, heartbeat_cutoff_iso=later
        )

    assert sent == [True, False, False, False]
    assert await _spent(sm) == pytest.approx(REQUEST)
    # The person has the rest of the day: the cap less the one estimate that stays.
    with digest_cap.batch(sm, bucket_day=_today(), cap_usd=3 * REQUEST, held=[]):
        with digest_cap.person(USER):
            answers = []
            for chunk in range(3):
                async with digest_cap.request(
                    FakeSummarizer(), chunk, further=True, estimate=REQUEST
                ) as allowed:
                    answers.append(allowed)
    assert answers == [True, True, False]


async def test_a_reclaimed_job_loses_nothing_and_its_next_run_splits(sm, monkeypatch):
    ids = await _seed(sm, turns(1, 12_000))
    await _seed(sm, turns(1, 12_000, first=2), session_id="other")

    def reply(request: Request) -> tuple[str, bool]:
        if len(session_text(request.prompt)) > 7_000:
            return _one_fact(request)
        return whole(request.prompt), False

    stand_in = await _worker(monkeypatch, reply, cap=2 * JOB + 10 * REQUEST)
    assert await _run_that_dies_in_a_further_request(sm)
    async with sm() as session, session.begin():
        await session.execute(update(ConsolidationJob).values(claimedAt=iso_after_seconds(-3600)))

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    # The job of the dead worker sends its first request. The other job splits.
    assert len(stand_in.requests) == 4
    assert [digest.sourceIds for digest in await _digests(sm) if digest.sessionId == ERASED] == []
    job = await _job(sm)
    assert (job.lastError, job.lastDeferError) == ("SummarizerReclaimedJobError", None)
    assert job.nextAttemptAt < _next_day()

    await _due(sm)
    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    assert len(stand_in.requests) == 7
    (digest,) = [d for d in await _digests(sm) if d.sessionId == ERASED]
    assert digest.sourceIds == ids


async def test_a_deferral_keeps_the_mark_of_a_reclaimed_job(sm):
    await consolidation_jobs.enqueue_idle_sessions(sm, sessions=[(USER, ERASED)], now=now_iso())
    await consolidation_jobs.claim_batch(sm, limit=1, now=now_iso(), claimed_by="gone")
    later = iso_after_seconds(1)
    await consolidation_jobs.reclaim_stale_claimed(
        sm, now_iso(), claim_cutoff_iso=later, heartbeat_cutoff_iso=later
    )
    (job,) = await consolidation_jobs.claim_batch(sm, limit=1, now=now_iso(), claimed_by="next")

    await consolidation_jobs.release(sm, job, reason="summarizer_unavailable", error_type="Error")

    (again,) = await consolidation_jobs.claim_batch(sm, limit=1, now=now_iso(), claimed_by="third")
    assert digest_charge.reclaimed(again)


def _short(_request: Request) -> tuple[str, bool]:
    return "<digest><summary>short</summary></digest>", False


@pytest.mark.parametrize("reply", [_short, always_cut_invalid], ids=["stricter_retry", "split"])
async def test_a_reclaimed_job_that_needs_more_fails_with_its_own_name(
    sm, monkeypatch, caplog, reply
):
    await _seed(sm, turns(1, 12_000))
    stand_in = await _worker(monkeypatch, reply, cap=1.0)
    assert await _run_that_dies_in_a_further_request(sm)
    async with sm() as session, session.begin():
        await session.execute(update(ConsolidationJob).values(claimedAt=iso_after_seconds(-3600)))
    caplog.set_level(logging.INFO, logger="memtrunk_memory")

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 1
    job = await _job(sm)
    assert (job.status, job.attempts, job.lastError) == ("failed", 1, "SummarizerReclaimedJobError")
    assert "sends no further request, as its job was reclaimed" in caplog.text
    assert "daily cap" not in caplog.text


async def test_the_held_estimates_come_off_the_total_cap_only(sm):
    """A fallback cap below the sum of the held estimates still allows a further request."""
    fallback = FakeSummarizer()
    digest_cap.limit_candidate(fallback, 0.5)

    async def allowed(held: float) -> bool:
        with (
            digest_cap.batch(sm, bucket_day=_today(), cap_usd=1.0, held=[(1, USER, held)]),
            digest_cap.person(USER),
        ):
            async with digest_cap.request(fallback, 1, further=True, estimate=REQUEST) as answer:
                return answer

    assert await allowed(0.6)
    assert not await allowed(0.999)
