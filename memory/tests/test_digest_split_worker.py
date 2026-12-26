"""The split of a cut digest chunk, through the real worker and job queue.

Each test runs on its own SQLite file with the real ``ApiSummarizer``. ``digest_split_support``
stands in for the model. No test waits: ``_due`` moves each retry time into the past.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.ingestion import consolidation, dead_revive, digest_split, summarizer
from tests import test_dead_revive as revive
from tests import test_digest_chunk_coverage as coverage
from tests.digest_split_support import (
    MARK,
    Reply,
    Request,
    StandIn,
    always_cut_invalid,
    fits,
    model_of,
    session_text,
    slow,
    turns,
)
from tests.erase_race_support import ERASED, Sessionmaker, add_row, allow_deep, install

pytestmark = pytest.mark.asyncio

sm = coverage.sm
_job, _digests, _due = coverage._job, coverage._digests, revive._due
REVIVE_MAX = consolidation._QUEUE_DEFAULTS["consolidationDeadReviveMax"]
# The counted failures before the job is dead, and one run for each later chance.
RUNS_TO_THE_END = coverage.DEAD_THRESHOLD + REVIVE_MAX


def _worker(monkeypatch: pytest.MonkeyPatch, reply: Reply) -> StandIn:
    def digests_only(request: Request) -> tuple[str, bool]:
        if "Digest this session:" not in request.prompt:
            return "", False
        return reply(request)

    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (60, 60))
    stand_in = StandIn(digests_only)
    install(monkeypatch, model_of(monkeypatch, stand_in), "digest")
    return stand_in


async def _seed(sm: Sessionmaker, session: list[dict[str, Any]]) -> list[int]:
    await allow_deep(sm)
    return [
        await add_row(
            sm,
            sessionId=ERASED,
            role="user",
            tier="working",
            ts=turn["ts"],
            content=turn["content"],
        )
        for turn in session
    ]


async def _run(sm: Sessionmaker, ticks: int) -> None:
    for _ in range(ticks):
        await consolidation.consolidate_working_to_episodic(sm)
        await _due(sm)


def _dead_for_good(job: Any) -> bool:
    return job.status == "dead" and job.reviveCount == REVIVE_MAX


async def test_a_slow_model_gets_a_stored_digest_and_no_later_run_sends_a_request(sm, monkeypatch):
    ids = await _seed(sm, turns(6, 2_000))
    stand_in = _worker(monkeypatch, slow())

    await _run(sm, 3)

    (digest,) = await _digests(sm)
    assert digest.sourceIds == ids
    assert (await _job(sm)).status == "done"
    assert [request.max_tokens for request in stand_in.requests] == [4096, 4096, 4096]


async def test_an_answer_that_is_not_cut_stores_the_digest_from_one_request(sm, monkeypatch):
    ids = await _seed(sm, turns(6, 2_000))
    stand_in = _worker(monkeypatch, fits(100))

    await _run(sm, 3)

    (digest,) = await _digests(sm)
    assert digest.sourceIds == ids
    assert len(stand_in.requests) == 1


async def test_one_long_message_that_always_fails_ends_after_a_fixed_number_of_requests(
    sm, monkeypatch
):
    await _seed(sm, turns(1, 100_000))
    stand_in = _worker(monkeypatch, always_cut_invalid)

    await _run(sm, 40)

    assert _dead_for_good(await _job(sm))
    # The message, its first half and the first quarter. A failed part of one message ends it.
    assert len(stand_in.requests) == 3 * RUNS_TO_THE_END
    await _run(sm, 10)
    assert len(stand_in.requests) == 3 * RUNS_TO_THE_END


async def test_a_half_that_always_fails_is_named_and_ends_after_a_fixed_number_of_runs(
    sm, monkeypatch
):
    ids = await _seed(sm, turns(1, 6_000) + turns(1, 20_000, first=2))

    def reply(request: Request) -> tuple[str, bool]:
        if "claim-2" in session_text(request.prompt):
            return always_cut_invalid(request)
        return fits(100)(request)

    stand_in = _worker(monkeypatch, reply)

    await _run(sm, 40)

    (digest,) = await _digests(sm)
    assert digest.sourceIds == ids[:1]
    assert _dead_for_good(await _job(sm))
    sent = len(stand_in.requests)
    assert sent <= (1 + RUNS_TO_THE_END) * digest_split.MAX_CHUNK_REQUESTS
    assert sum(MARK.findall(session_text(r.prompt)) == ["1"] for r in stand_in.requests) == 1
    await _run(sm, 10)
    assert len(stand_in.requests) == sent


async def test_the_revive_limit_is_the_default(sm) -> None:
    assert dead_revive.effective_revive_max(consolidation._QUEUE_DEFAULTS) == REVIVE_MAX == 5
