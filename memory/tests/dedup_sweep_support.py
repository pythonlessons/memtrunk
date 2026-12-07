"""Shared helpers for the retro dedup sweep tests.

The fake embedder's cosines hold for these exact texts: MARIA and PRIYA 0.9231, DEPLOY_MAIN and
DEPLOY_DEVELOP 0.8750, REGION_FRANKFURT and REGION_DUBLIN 0.9000. Every cross-topic pair stays at
most 0.51. Each pair sits above the 0.78 candidate floor and under the 0.995 verbatim ceiling,
and the pairs stay invisible to each other. Three seeded pairs therefore make three clusters.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import asyncpg.exceptions
import pytest
import sqlalchemy.exc
from sqlalchemy import select

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import consolidation, dedup_sweep
from memtrunk_memory.ingestion.summarizer import (
    FakeSummarizer,
    _xml_blocks,
    reset_summarizer_for_testing,
)
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

TS = "2026-01-01T10:00:00.000Z"
LATER_TS = "2026-02-01T10:00:00.000Z"

MARIA = "The primary on call engineer for the payments team is Maria"
PRIYA = "The primary on call engineer for the payments team is Priya"
DEPLOY_MAIN = "The deploy branch for production is main today"
DEPLOY_DEVELOP = "The deploy branch for production is develop today"
REGION_FRANKFURT = "The staging cluster region for billing services is Frankfurt today"
REGION_DUBLIN = "The staging cluster region for billing services is Dublin today"

# Structural debris: a list fragment that the census counts and the sweep never retires.
DEBRIS = "- ran the migration and it worked"

USER = "u1"


@pytest.fixture(autouse=True)
def fake_providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    reset_summarizer_for_testing()
    yield
    reset_models_for_testing()
    reset_summarizer_for_testing()
    reset_settings_caches()


def settings(monkeypatch, **overrides: Any) -> None:
    """Pin the admin knob snapshot. A key that is absent here falls back to its env default."""
    monkeypatch.setattr(
        knob_store, "knob_snapshot", lambda: {"memoryDedupSweepEnabled": True} | overrides
    )


def stored_refs(pair_body: str) -> list[int]:
    return [int(attrs["id"]) for attrs, _body in _xml_blocks(pair_body, "stored")]


def verdict_per_pair(decision: str, *, confidence: float = 0.99) -> Callable[[str], str]:
    """A reply with one verdict per pair that the prompt carries, naming the first stored ref of
    that pair. Reading the refs from the prompt keeps the test honest: a hardcoded ref would
    still pass if the prompt never offered it."""

    def build(prompt: str) -> str:
        verdicts = [
            f'<verdict pair="{attrs["index"]}" stored="{stored_refs(body)[0]}" '
            f'decision="{decision}" confidence="{confidence}"/>'
            for attrs, body in _xml_blocks(prompt, "pair")
        ]
        return "<adjudication>\n" + "\n".join(verdicts) + "\n</adjudication>"

    return build


def script(monkeypatch, reply: Any, *, prompts: list[str] | None = None) -> None:
    """Point the fake summarizer's adjudication seam at *reply* and record every prompt in
    *prompts*. The prompt ledger shows that a call spent nothing."""

    async def _complete(_self, _system: str, prompt: str, *, max_tokens: int) -> str:
        if prompts is not None:
            prompts.append(prompt)
        return reply(prompt) if callable(reply) else reply

    monkeypatch.setattr(FakeSummarizer, "complete_adjudication", _complete)


async def seed(
    texts: list[str],
    *,
    user_id: str = USER,
    project: str | None = None,
    event_ts: str = TS,
) -> int:
    """Store *texts* as latest semantic rows through the real ingest path. The unpatched fake
    summarizer answers DISTINCT for every pair, so nothing folds while seeding."""
    return await consolidation.ingest_facts(
        get_memory_sessionmaker(),
        user_id=user_id,
        facts=[{"text": text, "type": "fact"} for text in texts],
        source_ids=[99],
        event_ts=event_ts,
        project=project,
    )


async def seed_two_pairs() -> None:
    await seed([MARIA, DEPLOY_MAIN])
    await seed([PRIYA, DEPLOY_DEVELOP], event_ts=LATER_TS)


async def sweep(
    *,
    project: str | None = None,
    dry_run: bool = False,
    user_id: str = USER,
    after_id: int | None = None,
) -> dict:
    kwargs = {} if after_id is None else {"after_id": after_id}
    return await dedup_sweep.run_dedup_sweep(
        get_memory_sessionmaker(), user_id=user_id, project=project, dry_run=dry_run, **kwargs
    )


async def rows(user_id: str | None = None) -> list[SessionMemory]:
    stmt = select(SessionMemory).order_by(SessionMemory.id)
    if user_id is not None:
        stmt = stmt.where(SessionMemory.userId == user_id)
    async with get_memory_sessionmaker()() as session:
        return list((await session.scalars(stmt)).all())


async def row_ids() -> set[int]:
    return {row.id for row in await rows()}


def sweep_bucket_day() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d") + dedup_sweep._SPEND_BUCKET_SUFFIX


def statement_timeout_exc() -> sqlalchemy.exc.DBAPIError:
    """The error that the memory pool's `SET LOCAL statement_timeout` produces: a bare DBAPIError
    whose `.orig.__cause__` is the QueryCanceledError of asyncpg."""
    orig = Exception("canceling statement due to statement timeout")
    orig.__cause__ = asyncpg.exceptions.QueryCanceledError(
        "canceling statement due to statement timeout"
    )
    return sqlalchemy.exc.DBAPIError("SELECT ...", {}, orig)


def fail_seed_queries(monkeypatch, fail: Callable[[int], Exception | None]) -> list[int]:
    """Wrap the neighbour query of each seed. Call N raises `fail(N)` when that is not None,
    otherwise it runs the real query. Returns one entry per seed queried."""
    real = session_memory.nearest_semantic_facts
    calls: list[int] = []

    async def _nearest(*args: Any, **kwargs: Any) -> Any:
        calls.append(len(calls) + 1)
        if (exc := fail(len(calls))) is not None:
            raise exc
        return await real(*args, **kwargs)

    monkeypatch.setattr(session_memory, "nearest_semantic_facts", _nearest)
    return calls
