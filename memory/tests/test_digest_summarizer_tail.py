"""The digest of a user who stored a summarizer never ends in a non-LLM summarizer.

A non-LLM digest holds no facts and no procedures, and it stamps the turns. So no later LLM run
reads them. A user with no stored digest summarizer and no serving fallback keeps the extractive
digests.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import select

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.ingestion import consolidation, summarizer, summarizer_resolution
from memtrunk_memory.ingestion.summarizer import (
    ApiSummarizer,
    ExtractiveSummarizer,
    SummarizerTransientError,
    SummarizerUnavailableError,
    build_api_summarizer,
)
from memtrunk_memory.repositories import digest_spend, fallback_summarizer, summarizer_config
from memtrunk_memory.shared.models import ConsolidationJob, SessionMemory
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from tests.erase_race_support import USER, Sessionmaker, add_row, allow_deep, configure

OTHER_TASKS = ("synthesis", "facts", "procedures", "adjudicator")


@pytest_asyncio.fixture
async def sm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Sessionmaker]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'tail.db'}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    configure(monkeypatch)
    reset_memory_engine_for_testing()
    async with hooks_cli.local_memory():
        await api.set_memory_settings({"consolidationMaxRequestsPerMinute": 0.0})
        yield get_memory_sessionmaker()


def _instance_default(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """An instance LLM that this user has no access to, or the extractive default."""
    default = (
        build_api_summarizer(
            provider="anthropic", base_url=None, api_key="instance-key", model="instance-model"
        )
        if kind == "llm"
        else ExtractiveSummarizer()
    )
    monkeypatch.setattr(summarizer_resolution, "get_summarizer", lambda: default)

    async def denied(*_args: Any) -> bool:
        return False

    monkeypatch.setattr(fallback_summarizer, "user_entitled", denied)


async def _store_chain(sm: Sessionmaker, *, model: str | None = "own-model") -> None:
    """One stored candidate for each task. A candidate with no model cannot be built."""
    candidate = {
        "provider": "anthropic",
        "model": model,
        "apiKey": "own-key",
        "maxTokens": 1024,
        "keySource": "raw",
    }
    async with sm() as session, session.begin():
        for task in ("digest", *OTHER_TASKS):
            await summarizer_config.upsert_chain(session, USER, task, [candidate])


def _failing_llm(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    async def fail(self: Any, turns: Any, **_kwargs: Any) -> Any:
        raise error("scripted failure")

    monkeypatch.setattr(summarizer.ApiSummarizer, "digest_session", fail)


async def _seed(sm: Sessionmaker) -> int:
    await allow_deep(sm)
    return await add_row(
        sm,
        role="user",
        tier="working",
        content="We decided to keep the billing service in Frankfurt for the next year.",
    )


async def _state(sm: Sessionmaker, turn_id: int) -> tuple[str, bool, int, str, str | None]:
    """Turn tier, whether it is stamped, the digest count, the job status and its defer reason."""
    async with sm() as session:
        turn = await session.get(SessionMemory, turn_id)
        assert turn is not None
        digests = list(
            await session.scalars(select(SessionMemory).where(SessionMemory.role == "summary"))
        )
        job = (await session.scalars(select(ConsolidationJob))).one()
    stamped = turn.consolidatedAt is not None
    return turn.tier, stamped, len(digests), job.status, job.lastDeferReason


@pytest.mark.parametrize("default", ["llm", "extractive"])
@pytest.mark.parametrize(
    ("error", "job"),
    [
        (SummarizerUnavailableError, ("pending", "summarizer_unavailable")),
        (SummarizerTransientError, ("failed", None)),
    ],
)
async def test_a_failed_own_chain_leaves_the_turns_unread(
    sm, monkeypatch, default: str, error: type[Exception], job: tuple[str, str | None]
) -> None:
    _instance_default(monkeypatch, default)
    await _store_chain(sm)
    _failing_llm(monkeypatch, error)
    turn_id = await _seed(sm)

    assert await consolidation.consolidate_working_to_episodic(sm) == 0

    assert await _state(sm, turn_id) == ("working", False, 0, *job)


@pytest.mark.parametrize("default", ["llm", "extractive"])
async def test_stored_candidates_that_all_fail_to_build_leave_the_turns_unread(
    sm, monkeypatch, default: str
) -> None:
    _instance_default(monkeypatch, default)
    await _store_chain(sm, model=None)
    turn_id = await _seed(sm)

    assert await consolidation.consolidate_working_to_episodic(sm) == 0

    assert await _state(sm, turn_id) == ("working", False, 0, "pending", "no_summarizer")


@pytest.mark.parametrize("default", ["llm", "extractive"])
async def test_a_user_with_no_stored_summarizer_keeps_the_extractive_digest(
    sm, monkeypatch, default: str
) -> None:
    _instance_default(monkeypatch, default)
    turn_id = await _seed(sm)

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    assert await _state(sm, turn_id) == ("episodic", True, 1, "done", None)


@pytest.mark.parametrize("default", ["llm", "extractive"])
async def test_only_the_digest_chain_loses_the_non_llm_tail(sm, monkeypatch, default) -> None:
    _instance_default(monkeypatch, default)
    await _store_chain(sm)

    chains = {
        task: [
            type(c) for c in await summarizer_resolution.resolve_summarizer_for_user(sm, USER, task)
        ]
        for task in ("digest", *OTHER_TASKS)
    }

    assert chains.pop("digest") == [ApiSummarizer]
    assert chains == dict.fromkeys(OTHER_TASKS, [ApiSummarizer, ExtractiveSummarizer])


def _fallback_over_an_extractive_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fallback LLM that serves this user below 1 USD a day, after an extractive default."""
    fallback = build_api_summarizer(
        provider="anthropic", base_url=None, api_key="fallback-key", model="fallback-model"
    )

    async def entitled(*_args: Any) -> Any:
        return summarizer_resolution._Fallback(fallback, 1.0)

    monkeypatch.setattr(summarizer_resolution, "get_summarizer", ExtractiveSummarizer)
    monkeypatch.setattr(summarizer_resolution, "_entitled_fallback", entitled)


async def test_the_fallback_still_follows_the_own_candidates(sm, monkeypatch) -> None:
    _fallback_over_an_extractive_default(monkeypatch)
    await _store_chain(sm)

    chain = await summarizer_resolution.resolve_summarizer_for_user(sm, USER, "digest")

    assert [getattr(c, "_model", None) for c in chain] == ["own-model", "fallback-model"]


@pytest.mark.parametrize(
    ("error", "job"),
    [
        (SummarizerUnavailableError, ("pending", "summarizer_unavailable")),
        (SummarizerTransientError, ("failed", None)),
    ],
)
async def test_a_failed_fallback_leaves_the_turns_unread(
    sm, monkeypatch, error: type[Exception], job: tuple[str, str | None]
) -> None:
    _fallback_over_an_extractive_default(monkeypatch)
    _failing_llm(monkeypatch, error)
    turn_id = await _seed(sm)

    assert await consolidation.consolidate_working_to_episodic(sm) == 0

    assert await _state(sm, turn_id) == ("working", False, 0, *job)


async def test_a_fallback_at_its_cap_leaves_the_extractive_digest(sm, monkeypatch) -> None:
    _fallback_over_an_extractive_default(monkeypatch)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    await digest_spend.add_daily_cost(sm, user_id=USER, bucket_day=today, cost_usd=1.0)
    turn_id = await _seed(sm)

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    assert await _state(sm, turn_id) == ("episodic", True, 1, "done", None)


async def test_the_other_tasks_keep_the_tail_behind_a_fallback(sm, monkeypatch) -> None:
    _fallback_over_an_extractive_default(monkeypatch)

    for task in OTHER_TASKS:
        chain = await summarizer_resolution.resolve_summarizer_for_user(sm, USER, task)
        assert [type(c) for c in chain] == [ApiSummarizer, ExtractiveSummarizer], task
