"""A job whose further request the cap refused waits for the next UTC day, and a database error in
the check is a fault and no cap stop.

Each test runs the real worker on its own SQLite file with the real ``ApiSummarizer``, and
``digest_split_support`` stands in for the model. The estimate of a job is fixed at ``JOB``, and a
further request of an unpriced model reserves the floor, ``REQUEST``.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import asyncpg.exceptions
import pytest
import sqlalchemy.exc
from sqlalchemy import delete

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation, digest_cap, digest_charge, summarizer
from memtrunk_memory.ingestion.spend_meter import SpendBasis, SpendMeter, current_spend_meter
from memtrunk_memory.ingestion.summarizer import FakeSummarizer
from memtrunk_memory.repositories import digest_spend, fallback_summarizer, session_memory
from memtrunk_memory.repositories.consolidation_jobs import enqueue_idle_sessions
from memtrunk_memory.shared.models import DigestSpendDaily
from memtrunk_memory.shared.platform.clock import now_iso
from tests import test_dead_revive as revive
from tests import test_digest_chunk_coverage as coverage
from tests.digest_split_support import (
    Reply,
    Request,
    StandIn,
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


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    """A retry wait that passes midnight UTC would decide the next chance in place of the cap."""
    for key in ("consolidationBackoffBaseSec", "consolidationGateDeferSec"):
        monkeypatch.setitem(consolidation._QUEUE_DEFAULTS, key, 0.0)


def _setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(consolidation, "_estimate_digest_cost_usd", lambda *_a, **_k: JOB)
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (60, 60))


async def _worker(
    monkeypatch: pytest.MonkeyPatch, reply: Reply, *, cap: float, **settings: Any
) -> StandIn:
    await api.set_memory_settings({"dailyDigestSpendCapUsd": cap, **settings})
    _setup(monkeypatch)
    stand_in = StandIn(reply)
    install(monkeypatch, model_of(monkeypatch, stand_in), "digest")
    return stand_in


async def _fallback_worker(
    monkeypatch: pytest.MonkeyPatch, reply: Reply, *, fallback_cap: float
) -> StandIn:
    """A worker with the real resolver, where the instance default is the fallback summarizer."""
    await api.set_memory_settings({"dailyDigestSpendCapUsd": 100.0})
    _setup(monkeypatch)
    monkeypatch.setattr(fallback_summarizer, "DEFAULT_DAILY_CAP_USD", fallback_cap)
    stand_in = StandIn(reply)
    monkeypatch.setattr(summarizer, "_summarizer", model_of(monkeypatch, stand_in))
    monkeypatch.setattr(summarizer, "_summarizer_loaded", True)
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


def _next_day() -> str:
    return f"{datetime.now(UTC).date() + timedelta(days=1)}T00:00:00.000Z"


async def _spent(sm: Sessionmaker) -> float:
    return await digest_spend.get_daily_cost(sm, user_id=USER, bucket_day=_today())


async def _waits_for_the_next_day(sm: Sessionmaker, session_id: str = ERASED) -> None:
    job = await _job(sm, session_id)
    assert job.nextAttemptAt[:16] == _next_day()[:16]


def _cuts(mark: str) -> Reply:
    """Cut each answer whose session text holds *mark*."""

    def reply(request: Request) -> tuple[str, bool]:
        if mark in session_text(request.prompt):
            return cut(request.prompt, 1), True
        return whole(request.prompt), False

    return reply


async def _half_refused(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch) -> tuple[list, StandIn]:
    """Two turns. The first request is cut, the first half fits under the cap of the fallback
    summarizer, and the second half does not."""
    ids = await _seed(sm, turns(2, 6_000))
    stand_in = await _fallback_worker(monkeypatch, _cuts("claim-2"), fallback_cap=1.5 * REQUEST)
    return ids, stand_in


async def test_a_run_on_the_same_day_leaves_the_refused_turns_unread(sm, monkeypatch):
    ids, stand_in = await _half_refused(sm, monkeypatch)

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 2
    (digest,) = await _digests(sm)
    assert digest.sourceIds == ids[:1]
    assert ((await _job(sm)).status, (await _job(sm)).attempts) == ("pending", 0)
    await _waits_for_the_next_day(sm)

    for _tick in range(3):
        await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 2
    assert len(await _digests(sm)) == 1


async def test_a_new_turn_of_the_session_does_not_end_the_wait(sm, monkeypatch):
    ids, stand_in = await _half_refused(sm, monkeypatch)
    await consolidation.consolidate_working_to_episodic(sm)

    (new,) = await _seed(sm, turns(1, 1_000, first=3))
    await enqueue_idle_sessions(sm, sessions=[(USER, ERASED)], now=now_iso())
    for _tick in range(3):
        await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 2
    assert len(await _digests(sm)) == 1
    await _waits_for_the_next_day(sm)

    async with sm() as session, session.begin():
        await session.execute(delete(DigestSpendDaily))
    await _due(sm)
    await consolidation.consolidate_working_to_episodic(sm)

    digest_requests = [r for r in stand_in.requests if "Digest this session:" in r.prompt]
    assert len(digest_requests) == 3
    assert (await _digests(sm))[-1].sourceIds == [ids[1], new]


def _connection_lost() -> Exception:
    """The error of a connection that asyncpg lost in the middle of an operation."""
    lost = Exception("closed")
    lost.__cause__ = asyncpg.exceptions.ConnectionDoesNotExistError("closed")
    return sqlalchemy.exc.DBAPIError("UPDATE", {}, lost)


@pytest.mark.parametrize(
    "error",
    [RuntimeError("no store"), _connection_lost(), asyncio.CancelledError()],
    ids=["counted_failure", "free_deferral", "cancelled"],
)
async def test_a_job_the_cap_stopped_waits_also_when_its_store_fails(sm, monkeypatch, error):
    _ids, stand_in = await _half_refused(sm, monkeypatch)

    async def fail(*_args: Any, **_kwargs: Any) -> None:
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(session_memory, "promote_and_stamp", fail)
        if isinstance(error, asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await consolidation.consolidate_working_to_episodic(sm)
        else:
            await consolidation.consolidate_working_to_episodic(sm)

    await _waits_for_the_next_day(sm)
    await consolidation.consolidate_working_to_episodic(sm)
    assert len(stand_in.requests) == 2
    assert await _digests(sm) == []


async def test_an_early_call_that_the_cap_stopped_makes_its_job_wait(sm, monkeypatch):
    """The second job of a person runs its call ahead of its turn."""
    await _seed(sm, turns(1, 1_000))
    ids = await _seed(sm, turns(2, 6_000, first=3), session_id="other")
    stand_in = await _worker(
        monkeypatch, _cuts("claim-4"), cap=2 * JOB + 1.5 * REQUEST, consolidationLookahead=2
    )
    for session_id in (ERASED, "other"):
        await enqueue_idle_sessions(sm, sessions=[(USER, session_id)], now=now_iso())
    early: list[str] = []
    start, ended, post = consolidation._start_digest_prefetch, asyncio.Event(), stand_in.post

    def spy(item: Any, *args: Any) -> Any:
        early.append(item.job["sessionId"])
        prefetch = start(item, *args)
        prefetch.task.add_done_callback(lambda _task: ended.set())
        return prefetch

    async def front_waits(*args: Any, **kwargs: Any) -> tuple[str, bool]:
        """The call of the first job ends after the early call, so no charge races the check."""
        if "claim-1 " in args[5]:
            await asyncio.wait_for(ended.wait(), timeout=10)
        return await post(*args, **kwargs)

    monkeypatch.setattr(consolidation, "_start_digest_prefetch", spy)
    stand_in.post = front_waits  # type: ignore[method-assign]
    install(monkeypatch, model_of(monkeypatch, stand_in), "digest")

    await consolidation.consolidate_working_to_episodic(sm)

    assert early == ["other"]
    assert len(stand_in.requests) == 3
    (digest,) = await _digests(sm, "other")
    assert digest.sourceIds == ids[:1]
    await _waits_for_the_next_day(sm, "other")


async def test_a_later_call_of_a_job_starts_with_no_cap_stop(sm):
    with digest_cap.batch(sm, bucket_day=_today(), cap_usd=REQUEST / 2, held=[]):
        with digest_cap.person(USER, job_id=7):
            async with digest_cap.request(
                FakeSummarizer(), 1, further=True, estimate=REQUEST
            ) as allowed:
                assert not allowed
        assert digest_charge.not_before(7) == _next_day()
        assert digest_charge.not_before(8) is None
        with digest_cap.person(USER, job_id=7):
            pass
        assert digest_charge.not_before(7) is None


def _lost_reservation(
    monkeypatch: pytest.MonkeyPatch, error: Exception, *, times: int = 100
) -> None:
    """Each of the first *times* reservations ends with *error*."""
    reserve, calls = digest_spend.reserve_daily_cost, []

    async def lost(*args: Any, **kwargs: Any) -> bool:
        calls.append(None)
        if len(calls) <= times:
            raise error
        return await reserve(*args, **kwargs)

    monkeypatch.setattr(digest_spend, "reserve_daily_cost", lost)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (sqlalchemy.exc.OperationalError("UPDATE", {}, Exception()), ("failed", 1, None)),
        (_connection_lost(), ("pending", 0, "connection_lost")),
    ],
    ids=["counted_failure", "free_deferral"],
)
async def test_a_database_error_in_the_reservation_is_the_fault_of_the_job(
    sm, monkeypatch, error, expected
):
    await _seed(sm, turns(1, 12_000))
    stand_in = await _worker(monkeypatch, _cuts("claim-1"), cap=100.0)
    _lost_reservation(monkeypatch, error)

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 1
    job = await _job(sm)
    assert (job.status, job.attempts, job.lastDeferReason) == expected
    assert "SummarizerDailyCapError" not in (job.lastError, job.lastDeferError)
    assert job.nextAttemptAt < _next_day()
    assert await _digests(sm) == []
    assert await _spent(sm) == pytest.approx(JOB)


async def test_a_database_error_in_one_chunk_stores_nothing_of_the_other(sm, monkeypatch):
    await _seed(sm, turns(2, 12_000))
    stand_in = await _worker(monkeypatch, _cuts("claim-2"), cap=100.0)
    # One turn in each chunk.
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (1, 1))
    _lost_reservation(monkeypatch, sqlalchemy.exc.OperationalError("UPDATE", {}, Exception()))

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 2
    job = await _job(sm)
    assert (job.status, job.lastError) == ("failed", "OperationalError")
    assert await _digests(sm) == []


async def test_after_a_database_error_no_model_gets_a_request(sm, monkeypatch):
    await _seed(sm, turns(2, 12_000))
    stand_in = await _worker(monkeypatch, _cuts("claim-"), cap=100.0)
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (1, 1))
    models = [model_of(monkeypatch, stand_in), model_of(monkeypatch, stand_in)]

    async def both(*_args: Any, **_kwargs: Any) -> list[Any]:
        return models

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", both)
    _lost_reservation(monkeypatch, sqlalchemy.exc.OperationalError("UPDATE", {}, Exception()))

    await consolidation.consolidate_working_to_episodic(sm)

    # The first request of each chunk to the first model, which went out before the error.
    assert len(stand_in.requests) == 2
    assert (await _job(sm)).lastError == "OperationalError"


async def test_a_job_with_a_database_error_frees_its_held_estimate(sm, monkeypatch):
    """The second job of the person needs the room that the first one held."""
    await _seed(sm, turns(1, 12_000))
    await _seed(sm, turns(1, 12_000, first=2), session_id="other")
    stand_in = await _worker(
        monkeypatch,
        _cuts_long_text,
        cap=2 * JOB + 2.4 * REQUEST,
        consolidationMaxConcurrency=1,
    )
    for session_id in (ERASED, "other"):
        await enqueue_idle_sessions(sm, sessions=[(USER, session_id)], now=now_iso())
    _lost_reservation(
        monkeypatch, sqlalchemy.exc.OperationalError("UPDATE", {}, Exception()), times=1
    )

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 4
    assert (await _job(sm)).lastError == "OperationalError"
    assert (await _job(sm, "other")).status == "done"


def _cuts_long_text(request: Request) -> tuple[str, bool]:
    if len(session_text(request.prompt)) > 7_000:
        return cut(request.prompt, 1), True
    return whole(request.prompt), False


def _refuses_first(request: Request) -> tuple[str, bool]:
    """The provider refuses the request of the first session and bills nothing."""
    if "claim-1 " in request.prompt:
        current_spend_meter().record_known(0.0, SpendBasis.NOT_BILLED)
        raise RuntimeError("refused")
    return _cuts_long_text(request)


async def test_a_job_that_fails_with_no_cost_frees_its_held_estimate(sm, monkeypatch):
    """The second job of the person needs the room that the first one held."""
    await _seed(sm, turns(1, 12_000))
    await _seed(sm, turns(1, 12_000, first=2), session_id="other")
    stand_in = await _worker(
        monkeypatch,
        _refuses_first,
        cap=2 * JOB + 1.5 * REQUEST,
        consolidationMaxConcurrency=1,
    )
    for session_id in (ERASED, "other"):
        await enqueue_idle_sessions(sm, sessions=[(USER, session_id)], now=now_iso())

    await consolidation.consolidate_working_to_episodic(sm)

    assert len(stand_in.requests) == 4
    assert (await _job(sm)).lastError == "RuntimeError"
    assert (await _job(sm, "other")).status == "done"


@pytest.mark.parametrize("settled", [False, True], ids=["no_call", "settled_meter"])
async def test_a_charge_of_nothing_frees_the_estimate_and_keeps_the_wait(sm, settled):
    """The cap stops the job on its own estimate. Then the job ends with nothing to charge."""
    job = {"id": 7, "userId": USER}
    with digest_cap.batch(sm, bucket_day=_today(), cap_usd=REQUEST, held=[(7, USER, JOB)]):
        with digest_cap.person(USER, job_id=7):
            async with digest_cap.request(
                FakeSummarizer(), 1, further=True, estimate=REQUEST
            ) as allowed:
                assert not allowed
        await digest_charge.charge_failed_digest(
            sm, SpendMeter(settled=settled), job=job, estimate=JOB, bucket_day=_today()
        )
        assert digest_charge.not_before(7) == _next_day()
        with digest_cap.person(USER, job_id=8):
            async with digest_cap.request(
                FakeSummarizer(), 1, further=True, estimate=REQUEST
            ) as allowed:
                assert allowed


async def test_a_cancel_of_a_reservation_that_fails_stays_a_cancel(sm, monkeypatch):
    started, go_on = asyncio.Event(), asyncio.Event()

    async def lost(*_args: Any, **_kwargs: Any) -> bool:
        started.set()
        await go_on.wait()
        raise ConnectionError("the database is gone")

    monkeypatch.setattr(digest_spend, "reserve_daily_cost", lost)

    async def send() -> None:
        with (
            digest_cap.batch(sm, bucket_day=_today(), cap_usd=1.0, held=[]),
            digest_cap.person(USER),
        ):
            async with digest_cap.request(FakeSummarizer(), 1, further=True, estimate=REQUEST):
                raise AssertionError("no request may go out")

    request = asyncio.create_task(send())
    await asyncio.wait_for(started.wait(), timeout=10)
    request.cancel()
    await asyncio.sleep(0)
    go_on.set()

    with pytest.raises(asyncio.CancelledError):
        await request
    assert await _spent(sm) == pytest.approx(0.0)
