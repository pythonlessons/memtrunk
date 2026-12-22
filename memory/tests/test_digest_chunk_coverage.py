"""A chunked digest keeps the turns of a failed chunk for a later run.

Each test runs the real worker on its own SQLite file with a scripted LLM summarizer. The real
``ApiSummarizer.digest_session`` packs and merges the chunks. A chunk holds 2 turns, and only the
model call of one chunk is scripted, so no test opens a socket.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, update

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.ingestion import consolidation, summarizer
from memtrunk_memory.ingestion.summarizer import (
    SummarizerPermanentError,
    SummarizerTransientError,
    SummarizerUnavailableError,
)
from memtrunk_memory.shared.models import ConsolidationJob, SessionMemory
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from tests.erase_race_support import (
    ERASED,
    KEPT,
    Sessionmaker,
    add_row,
    allow_deep,
    configure,
    during,
    install,
)

DEAD_THRESHOLD = consolidation._QUEUE_DEFAULTS["consolidationDeadLetterThreshold"]
QUIET = {
    "consolidationMaxRequestsPerMinute": 0.0,
    "memorySynthesisEnabled": False,
    "memoryKnownFactsEnabled": False,
}


@pytest_asyncio.fixture
async def sm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Sessionmaker]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'coverage.db'}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    configure(monkeypatch)
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (2, 60))
    reset_memory_engine_for_testing()
    async with hooks_cli.local_memory():
        await api.set_memory_settings(QUIET)
        yield get_memory_sessionmaker()


def _numbers(turns: list[dict[str, Any]]) -> list[int]:
    return [int(re.search(r"turn(\d+)", t["content"])[1]) for t in turns]  # type: ignore[index]


class ChunkModel(summarizer.ApiSummarizer):
    """Fails each chunk that holds a turn in *failing* and records the turns of each call."""

    def __init__(self, *failing: int, error: type[Exception] = SummarizerTransientError) -> None:
        super().__init__()
        self.failing = set(failing)
        self.error = error
        self.calls: list[list[int]] = []
        self.synthesized: list[list[str]] = []

    async def _digest_one(
        self,
        turns: list[dict[str, Any]],
        *,
        observation_date: str = "",
        known_facts: list[str] | None = None,
    ) -> dict[str, Any]:
        numbers = _numbers(turns)
        self.calls.append(numbers)
        if self.failing & set(numbers):
            raise self.error("scripted failure")
        return summarizer._empty_digest() | {
            "title": "Billing",
            "summary": f"The user talked about the billing service in turns {numbers}.",
        }

    async def summarize_session(self, turns: list[dict[str, Any]]) -> str:
        self.synthesized.append([t["ts"] for t in turns])
        return "The session covered the billing service over two parts of the work."


def _ts(n: int) -> str:
    return f"2020-01-01T00:{n:02d}:00.000Z"


async def _seed(
    sm: Sessionmaker, *, session_id: str = ERASED, numbers: range = range(1, 7)
) -> dict[int, int]:
    """Working turns of one idle session, by turn number. Returns the row id of each."""
    await allow_deep(sm)
    return {
        n: await add_row(
            sm,
            sessionId=session_id,
            role="user",
            tier="working",
            ts=_ts(n),
            content=f"The user wrote turn{n} about the billing service.",
            importance=n / 10,
        )
        for n in numbers
    }


async def _tick(sm: Sessionmaker) -> int:
    done = await consolidation.consolidate_working_to_episodic(sm)
    async with sm() as session, session.begin():
        await session.execute(update(ConsolidationJob).values(nextAttemptAt=_ts(0)))
    return done


async def _digests(sm: Sessionmaker, session_id: str = ERASED) -> list[SessionMemory]:
    statement = (
        select(SessionMemory)
        .where(SessionMemory.role == "summary", SessionMemory.sessionId == session_id)
        .order_by(SessionMemory.id)
    )
    async with sm() as session:
        return list(await session.scalars(statement))


async def _unread(sm: Sessionmaker, ids: dict[int, int]) -> list[int]:
    """The numbers of the turns that are still in the working tier with no stamp."""
    statement = select(SessionMemory).where(SessionMemory.id.in_(ids.values()))
    async with sm() as session:
        rows = {row.id: row for row in await session.scalars(statement)}
    untouched = {
        row.id for row in rows.values() if row.tier == "working" and row.consolidatedAt is None
    }
    promoted = {row.id for row in rows.values() if row.tier == "episodic" and row.consolidatedAt}
    assert untouched | promoted == set(rows), "a turn is neither unread nor consolidated"
    return [n for n, row_id in ids.items() if row_id in untouched]


async def _job(sm: Sessionmaker, session_id: str = ERASED) -> ConsolidationJob:
    async with sm() as session:
        return (
            await session.scalars(
                select(ConsolidationJob).where(ConsolidationJob.sessionId == session_id)
            )
        ).one()


async def test_the_turns_of_a_failed_chunk_stay_for_a_later_run(sm, monkeypatch) -> None:
    ids = await _seed(sm)
    model = ChunkModel(5)
    install(monkeypatch, model, "digest")

    assert await _tick(sm) == 1

    assert await _unread(sm, ids) == [5, 6]
    (digest,) = await _digests(sm)
    assert digest.sourceIds == [ids[n] for n in (1, 2, 3, 4)]
    assert digest.ts == _ts(4)
    assert digest.importance == pytest.approx(0.25)


async def test_a_chunk_that_recovers_is_digested_and_no_turn_is_digested_twice(
    sm, monkeypatch
) -> None:
    ids = await _seed(sm)
    model = ChunkModel(3)
    install(monkeypatch, model, "digest")
    await _tick(sm)
    assert await _unread(sm, ids) == [3, 4]
    model.failing.clear()
    model.calls.clear()

    assert await _tick(sm) == 1
    assert await _tick(sm) == 0

    assert model.calls == [[3, 4]]
    assert await _unread(sm, ids) == []
    first, second = await _digests(sm)
    assert first.sourceIds == [ids[n] for n in (1, 2, 5, 6)]
    assert second.sourceIds == [ids[n] for n in (3, 4)]


# One failing chunk takes the single-call path on a retry. Two take the all-chunks-failed path.
# A free defer of an unavailable summarizer runs the threshold again before each counted failure.
@pytest.mark.parametrize("failing", [(5,), (1, 5)], ids=["one_chunk", "two_chunks"])
@pytest.mark.parametrize(
    ("error", "retries"),
    [
        (SummarizerTransientError, DEAD_THRESHOLD),
        (SummarizerUnavailableError, DEAD_THRESHOLD * (DEAD_THRESHOLD + 1)),
        (SummarizerPermanentError, DEAD_THRESHOLD),
    ],
)
async def test_a_chunk_that_always_fails_ends_in_the_dead_letter_state(
    sm, monkeypatch, failing: tuple[int, ...], error: type[Exception], retries: int
) -> None:
    ids = await _seed(sm)
    healthy = await _seed(sm, session_id=KEPT, numbers=range(7, 9))
    model = ChunkModel(*failing, error=error)
    install(monkeypatch, model, "digest")
    lost = [n for n in ids if (n + 1) // 2 in {(f + 1) // 2 for f in failing}]

    await _tick(sm)
    first_run = len(model.calls)
    for _ in range(retries + 5):
        await _tick(sm)

    assert (await _job(sm)).status == "dead"
    assert await _unread(sm, ids) == lost
    retried = model.calls[first_run:]
    assert len(retried) == retries * len(failing)
    assert sorted({n for call in retried for n in call}) == lost
    assert len(await _digests(sm)) == 1
    assert await _unread(sm, healthy) == []


async def test_new_turns_between_runs_are_digested_and_reset_the_failure_count(
    sm, monkeypatch
) -> None:
    ids = await _seed(sm)
    install(monkeypatch, ChunkModel(5), "digest")
    await _tick(sm)
    for first in (7, 9, 11):
        ids |= await _seed(sm, numbers=range(first, first + 2))
        assert await _tick(sm) == 1
        job = await _job(sm)
        assert (job.status, job.attempts) == ("done", 0)
        assert await _unread(sm, ids) == [5, 6]

    for _ in range(DEAD_THRESHOLD + 2):
        await _tick(sm)

    assert (await _job(sm)).status == "dead"
    covered = [i for digest in await _digests(sm) for i in digest.sourceIds]
    assert sorted(covered) == sorted(row_id for n, row_id in ids.items() if n not in (5, 6))


async def test_a_withheld_turn_next_to_a_failed_chunk_is_stamped_and_never_read(
    sm, monkeypatch
) -> None:
    ids = await _seed(sm)
    withheld = await add_row(
        sm,
        role="assistant",
        tier="working",
        sessionKind="subagent",
        ts="2020-01-01T00:04:30.000Z",
        content="The user wrote turn99 about the billing service.",
    )
    model = ChunkModel(5)
    install(monkeypatch, model, "digest")
    await _tick(sm)
    assert await _unread(sm, ids) == [5, 6]
    async with sm() as session:
        row = await session.get(SessionMemory, withheld)
    assert (row.tier, row.consolidatedAt is not None) == ("working", True)
    model.failing.clear()

    await _tick(sm)

    assert all(99 not in call for call in model.calls)
    assert withheld not in [i for digest in await _digests(sm) for i in digest.sourceIds]


async def test_the_synthesis_input_of_a_retry_is_in_time_order(sm, monkeypatch) -> None:
    await api.set_memory_settings({"memorySynthesisEnabled": True})
    await _seed(sm)
    model = ChunkModel(1)
    install(monkeypatch, model, "digest", "synthesis")
    await _tick(sm)
    assert model.synthesized == []
    model.failing.clear()

    await _tick(sm)

    assert model.synthesized == [[_ts(2), _ts(6)]]


async def test_the_prefetched_digest_call_keeps_the_turns_of_a_failed_chunk(
    sm, monkeypatch
) -> None:
    await api.set_memory_settings({"consolidationLookahead": 3})
    first = await _seed(sm, numbers=range(1, 5))
    second = await _seed(sm, session_id=KEPT, numbers=range(5, 9))
    install(monkeypatch, ChunkModel(3, 7), "digest")
    prefetched: list[str] = []
    real = consolidation._start_digest_prefetch

    def start(item: Any, *args: Any) -> Any:
        prefetched.append(item.job["sessionId"])
        return real(item, *args)

    monkeypatch.setattr(consolidation, "_start_digest_prefetch", start)

    assert await _tick(sm) == 2

    assert len(prefetched) == 1
    assert await _unread(sm, first) == [3, 4]
    assert await _unread(sm, second) == [7, 8]
    for session_id, ids, numbers in ((ERASED, first, (1, 2)), (KEPT, second, (5, 6))):
        (digest,) = await _digests(sm, session_id)
        assert digest.sourceIds == [ids[n] for n in numbers]


async def test_the_synthesis_input_and_the_judge_cutoff_use_the_covered_turns(
    sm, monkeypatch
) -> None:
    await api.set_memory_settings({"memorySynthesisEnabled": True})
    ids = await _seed(sm)
    await add_row(sm, ts=_ts(0), content="An earlier part set up the billing service.")
    model = ChunkModel(5)
    install(monkeypatch, model, "digest", "synthesis")
    cutoffs: list[str] = []

    async def judge(_sm: Any, **kwargs: Any) -> None:
        cutoffs.append(kwargs["cutoff_iso"])

    monkeypatch.setattr(consolidation, "judge_after_digest", judge)
    monkeypatch.setattr(consolidation, "USEFULNESS_TIMEOUT_S", 30.0)

    await _tick(sm)

    assert model.synthesized == [[_ts(0), _ts(4)]]
    assert cutoffs == [_ts(4)]
    rollup = (await _digests(sm))[-1]
    assert (rollup.ts, await _unread(sm, ids)) == (_ts(4), [5, 6])


async def test_the_erase_check_still_covers_an_uncovered_turn(sm, monkeypatch) -> None:
    ids = await _seed(sm)
    model = ChunkModel(5)
    install(monkeypatch, model, "digest")

    async def erase_an_uncovered_turn() -> None:
        async with sm() as session, session.begin():
            await session.execute(delete(SessionMemory).where(SessionMemory.id == ids[5]))

    during(monkeypatch, model, "digest_session", erase_an_uncovered_turn)

    assert await _tick(sm) == 0

    assert await _digests(sm) == []


@pytest.mark.parametrize("with_ids", [True, False])
async def test_the_digest_names_the_turns_of_a_failed_chunk(monkeypatch, with_ids: bool) -> None:
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (2, 60))
    turns = [
        {"ts": _ts(n), "role": "user", "content": f"turn{n}"} | ({"id": n} if with_ids else {})
        for n in range(1, 7)
    ]

    digest = await asyncio.wait_for(ChunkModel(3).digest_session(turns), 30)

    assert digest.get("uncovered_turn_ids") == ([3, 4] if with_ids else None)


async def test_a_digest_with_no_failed_chunk_has_the_same_keys_as_before(monkeypatch) -> None:
    monkeypatch.setattr(summarizer, "digest_chunk_settings", lambda: (2, 60))
    turns = [{"id": n, "ts": _ts(n), "role": "user", "content": f"turn{n}"} for n in range(1, 7)]

    digest = await ChunkModel().digest_session(turns)

    assert set(digest) == set(summarizer._empty_digest())
