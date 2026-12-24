"""Facts, decisions, procedures and the session roll-up are credential-scrubbed like the digest.

The canary is synthetic: it matches the ``sk-`` credential shape that ``scrub_secrets_text``
redacts and is not a real credential.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import select

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.ingestion import consolidation, ingest_plan, summarizer
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared.models import MemoryConcept, SessionMemory
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from memtrunk_memory.shared.text_scrub import scrub_secrets_text
from tests.erase_race_support import Sessionmaker, add_row, allow_deep, configure, install

_CANARY_TAIL = "Zq7Xk2Mv9Rt4Lp8Wd3Bn6Hs1"
_CANARY = f"sk-ant-api03-{_CANARY_TAIL}"
FACT = f"The staging deploy of the billing service signs requests with {_CANARY} today."
DECISION = f"The team decided that the importer authenticates with {_CANARY} until May."
PROCEDURE = f"Export {_CANARY} in the shell before you start the billing service deploy."
ROLLUP = f"The session rotated the billing deploy to the credential {_CANARY} for staging."


@pytest_asyncio.fixture
async def sm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Sessionmaker]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'scrub.db'}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    configure(monkeypatch)
    reset_memory_engine_for_testing()
    async with hooks_cli.local_memory():
        await api.set_memory_settings({"consolidationMaxRequestsPerMinute": 0.0})
        yield get_memory_sessionmaker()


class LeakingModel(summarizer.ApiSummarizer):
    async def digest_session(self, turns: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
        return summarizer._empty_digest() | {
            "title": "Deploy",
            "summary": "The user worked on the deploy of the billing service.",
            "key_decisions": [DECISION],
            "facts": [{"text": FACT, "type": "setup"}],
            "procedures": [PROCEDURE],
        }

    async def summarize_session(self, turns: list[dict[str, Any]]) -> str:
        return ROLLUP

    async def extract_procedures(self, texts: list[str]) -> list[str]:
        return [PROCEDURE]


def _record_embeds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    real = consolidation.embed_documents_off_loop

    async def embed(embedder: Any, texts: list[str], **kwargs: Any) -> Any:
        seen.extend(texts)
        return await real(embedder, texts, **kwargs)

    monkeypatch.setattr(consolidation, "embed_documents_off_loop", embed)
    return seen


async def _stored(sm: Sessionmaker) -> dict[str, list[str]]:
    """The content of each row by role, with every stored concept under ``concept``."""
    async with sm() as session:
        rows = list(await session.scalars(select(SessionMemory)))
        concepts = list(await session.scalars(select(MemoryConcept.concept)))
    found: dict[str, list[str]] = {"concept": concepts}
    for row in rows:
        found.setdefault(row.role, []).append(row.content)
    return found


def _assert_scrubbed(stored: dict[str, list[str]], embedded: list[str]) -> None:
    tail = _CANARY_TAIL.lower()
    assert [t for texts in (*stored.values(), embedded) for t in texts if tail in t.lower()] == []


async def test_the_facts_decisions_and_procedures_of_a_digest_are_scrubbed(sm, monkeypatch) -> None:
    await allow_deep(sm)
    await add_row(sm, role="user", tier="working", content="Deploy the billing service.")
    install(monkeypatch, LeakingModel(), "digest")
    embedded = _record_embeds(monkeypatch)

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    stored = await _stored(sm)
    assert len(stored["fact"]) == 2
    assert len(stored["procedure"]) == 1
    assert all("***redacted***" in text for text in (*stored["fact"], *stored["procedure"]))
    _assert_scrubbed(stored, embedded)


async def test_the_session_roll_up_is_scrubbed(sm, monkeypatch) -> None:
    await allow_deep(sm)
    await add_row(sm, content="An earlier part set up the billing service.")
    await add_row(sm, role="user", tier="working", content="Deploy the billing service.")
    install(monkeypatch, LeakingModel(), "digest", "synthesis")
    embedded = _record_embeds(monkeypatch)

    await consolidation.consolidate_working_to_episodic(sm)

    stored = await _stored(sm)
    assert [t for t in stored["summary"] if t.startswith("The session rotated")] == [
        scrub_secrets_text(ROLLUP)
    ]
    _assert_scrubbed(stored, embedded)


async def test_the_legacy_procedure_mining_is_scrubbed(sm, monkeypatch) -> None:
    await allow_deep(sm)
    digest_id = await add_row(sm, content="The user deployed the billing service.")
    rows = await session_memory.get_unconsumed_digests(sm, limit=5)
    assert [r["id"] for r in rows] == [digest_id]
    install(monkeypatch, LeakingModel(), "procedures")
    embedded = _record_embeds(monkeypatch)

    assert await consolidation.consolidate_to_procedural(sm, rows) == 1

    stored = await _stored(sm)
    assert stored["procedure"] == [scrub_secrets_text(PROCEDURE)]
    _assert_scrubbed(stored, embedded)


async def _plan(
    monkeypatch: pytest.MonkeyPatch, claim: str, *, stored: str
) -> tuple[ingest_plan.IngestPlan, list[str]]:
    """``plan_ingest`` of one claim with one stored neighbour, and the texts it embedded."""
    embedded: list[str] = []

    async def embed(_embedder: Any, texts: list[str], **_kwargs: Any) -> list[list[float]]:
        embedded.extend(texts)
        return [[0.1] * 8 for _ in texts]

    async def neighbours(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"id": 7, "content": stored, "similarity": 0.5}]

    async def existing(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def adjudicate(*_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    monkeypatch.setattr(session_memory, "nearest_semantic_facts", neighbours)
    monkeypatch.setattr(session_memory, "get_semantic_facts", existing)
    plan = await ingest_plan.plan_ingest(
        get_memory_sessionmaker(),
        user_id="u1",
        facts=[{"text": claim, "type": "setup"}],
        event_ts="2020-01-01T00:00:00.000Z",
        project=None,
        tier="semantic",
        role="fact",
        importance=0.6,
        hooks=ingest_plan.PlanHooks(
            embed=embed,
            get_embedder=object,
            current_model=lambda: "test-model",
            adjudicate=adjudicate,
        ),
    )
    return plan, embedded


async def test_the_plan_scrubs_a_claim_before_the_embedding_and_the_adjudicator(
    db_engine, monkeypatch
) -> None:
    plan, embedded = await _plan(monkeypatch, FACT, stored="The billing service runs on staging.")

    (row,) = plan.new_rows
    (pair,) = plan.claim_pairs
    assert row["content"] == pair.text == embedded[0] == scrub_secrets_text(FACT)
    assert _CANARY_TAIL.lower() not in " ".join(row["concepts"]).lower()


async def test_the_plan_scrubs_a_claim_before_the_duplicate_match(db_engine, monkeypatch) -> None:
    plan, _embedded = await _plan(monkeypatch, FACT, stored=scrub_secrets_text(FACT))

    assert plan.new_rows == []
    assert [row["id"] for row in plan.verbatim_folds] == [7]


@pytest.mark.parametrize(
    "text",
    [
        FACT,
        f"Send Authorization: Bearer {_CANARY} with each call of the importer.",
        f"Use bearer {_CANARY_TAIL} for the importer.",
        f"Keys {_CANARY},{_CANARY} rotate each week.",
    ],
)
async def test_a_claim_that_a_caller_already_scrubbed_does_not_change(
    db_engine, monkeypatch, text: str
) -> None:
    once = scrub_secrets_text(text)
    assert _CANARY_TAIL not in once

    plan, _embedded = await _plan(monkeypatch, once, stored="The billing service runs on staging.")

    assert [row["content"] for row in plan.new_rows] == [once]
