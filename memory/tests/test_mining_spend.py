"""The fact and procedure calls of the mining stage count for the daily spend of the user.

The tests drive the real mining stage with a real ``ApiSummarizer`` over a stub HTTP transport, so
the cost of a reply goes through the real meter. They read the stored ``digest_spend_daily`` row.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.consolidation_memory_gate import MemoryGateDiscard
from memtrunk_memory.ingestion.summarizer import ExtractiveSummarizer
from memtrunk_memory.repositories import digest_spend
from memtrunk_memory.shared.models import SessionMemory
from tests.erase_race_support import (
    OTHER_PROJECT,
    PROJECT,
    USER,
    Sessionmaker,
    add_row,
    allow_deep,
)
from tests.held_call_support import wait_for_entry
from tests.test_failed_digest_spend import (  # noqa: F401 (fixtures)
    ADJUDICATOR_COST,
    DIGEST_COST,
    DIGEST_ESTIMATE,
    FACT,
    PROCEDURE,
    VERDICT_REPLY,
    Reply,
    Server,
    answer,
    held,
    hold_a_charge_write,
    http_error,
    install,
    sm,
    stored_candidate,
    stored_spend,
)

PROCEDURE_COST = 0.02
OTHER_USER = "other-user"
DIGEST_TEXT = "The session explains how the memory service stores the history of its schema."


class MiningServer(Server):
    """Answers the facts, procedures and adjudicator calls of the mining stage."""

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        system = str(json.loads(request.content).get("system"))
        if system.startswith("Extract durable facts"):
            kind = "facts"
        elif system.startswith("Extract reusable how-to"):
            kind = "procedures"
        else:
            kind = "adjudicator"
        self.calls.append(kind)
        self.bodies.append(request.content.decode())
        queue = self.replies[kind]
        return await (queue.pop(0) if len(queue) > 1 else queue[0])()


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    *,
    facts: Reply | None = None,
    procedures: Reply | None = None,
    candidate: Any = None,
) -> MiningServer:
    server = MiningServer(
        facts=[facts or answer(FACT, DIGEST_COST)],
        procedures=[procedures or answer(PROCEDURE, PROCEDURE_COST)],
        adjudicator=[VERDICT_REPLY],
    )
    install(monkeypatch, server, "facts", "procedures", "adjudicator", candidate=candidate)
    return server


async def _digest(
    sm: Sessionmaker, user: str = USER, *, minute: int = 0, project: str = PROJECT
) -> int:
    await allow_deep(sm, user, project)
    return await add_row(
        sm,
        userId=user,
        role="summary",
        tier="episodic",
        ts=f"2020-01-01T00:{minute:02d}:00.000Z",
        content=DIGEST_TEXT,
        project=project,
    )


async def _mine(sm: Sessionmaker) -> None:
    async with asyncio.timeout(30):
        await consolidation._consolidate_and_mine(sm)


async def _unmined(sm: Sessionmaker) -> list[int]:
    statement = select(SessionMemory.id).where(
        SessionMemory.role == "summary", SessionMemory.consolidatedAt.is_(None)
    )
    async with sm() as session:
        return sorted(await session.scalars(statement))


async def _spent(sm: Sessionmaker, amount: float, user: str = USER) -> None:
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    await digest_spend.add_daily_cost(sm, user_id=user, bucket_day=day, cost_usd=amount)


def _rows(digest_id: int, user: str = USER) -> list[dict[str, Any]]:
    stamp = "2020-01-01T00:00:00.000Z"
    return [
        {"id": digest_id, "userId": user, "ts": stamp, "content": DIGEST_TEXT, "project": PROJECT}
    ]


async def test_each_extraction_call_is_charged_one_time(sm, monkeypatch) -> None:
    await _digest(sm)
    server = _serve(monkeypatch)

    await _mine(sm)

    assert server.calls == ["facts", "procedures"]
    assert await stored_spend(sm) == (DIGEST_COST + PROCEDURE_COST, 2)
    assert await _unmined(sm) == []


async def test_the_adjudicator_call_of_a_group_is_charged_one_time(sm, monkeypatch) -> None:
    await _digest(sm)
    await stored_candidate(sm, monkeypatch)
    server = _serve(monkeypatch, procedures=answer("", PROCEDURE_COST))

    await _mine(sm)

    assert server.calls == ["facts", "adjudicator", "procedures"]
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST + PROCEDURE_COST, 3)


async def test_a_failed_extraction_call_is_charged(sm, monkeypatch) -> None:
    await _digest(sm)
    _serve(monkeypatch, facts=http_error(503))

    await _mine(sm)

    assert await stored_spend(sm) == (DIGEST_ESTIMATE + PROCEDURE_COST, 2)


@pytest.mark.parametrize("stage", ["facts", "procedures"])
async def test_a_discarded_group_is_charged(sm, monkeypatch, stage: str) -> None:
    digest_id = await _digest(sm)
    _serve(monkeypatch)
    real = consolidation.require_memory_on
    checks: list[int] = []

    async def withdrawn(*args: Any, **kwargs: Any) -> None:
        checks.append(1)
        if len(checks) == (1 if stage == "facts" else 2):
            raise MemoryGateDiscard
        await real(*args, **kwargs)

    monkeypatch.setattr(consolidation, "require_memory_on", withdrawn)

    await _mine(sm)

    spent = (DIGEST_COST, 1) if stage == "facts" else (DIGEST_COST + PROCEDURE_COST, 2)
    assert await stored_spend(sm) == spent
    assert await _unmined(sm) == [digest_id]


@pytest.mark.parametrize("stage", ["facts", "procedures"])
async def test_a_cancelled_extraction_call_is_charged(sm, monkeypatch, stage: str) -> None:
    digest_id = await _digest(sm)
    entered = asyncio.Event()
    _serve(monkeypatch, **{stage: held(entered)})

    running = asyncio.create_task(_mine(sm))
    await wait_for_entry(entered, running)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    spent = (DIGEST_ESTIMATE, 1) if stage == "facts" else (DIGEST_COST + DIGEST_ESTIMATE, 2)
    assert await stored_spend(sm) == spent
    assert await _unmined(sm) == [digest_id]


async def test_a_cancel_during_the_adjudicator_call_charges_it_with_the_group(
    sm, monkeypatch
) -> None:
    await _digest(sm)
    await stored_candidate(sm, monkeypatch)
    entered = asyncio.Event()
    server = _serve(monkeypatch)
    server.replies["adjudicator"] = [held(entered)]

    running = asyncio.create_task(_mine(sm))
    await wait_for_entry(entered, running)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    # The cost of the held call is unknown, so the group pays the larger of the two amounts.
    assert await stored_spend(sm) == (max(DIGEST_ESTIMATE, DIGEST_COST), 1)


async def test_a_cancel_during_the_charge_of_a_group_keeps_the_charge(sm, monkeypatch) -> None:
    await _digest(sm)
    server = _serve(monkeypatch)
    entered, release = hold_a_charge_write(monkeypatch)

    running = asyncio.create_task(_mine(sm))
    await wait_for_entry(entered, running)
    running.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert server.calls == ["facts"]
    assert await stored_spend(sm) == (DIGEST_COST, 1)


async def test_an_extractive_summarizer_charges_nothing(sm, monkeypatch) -> None:
    await _digest(sm)
    server = _serve(monkeypatch, candidate=ExtractiveSummarizer())

    await _mine(sm)

    assert server.calls == []
    assert await stored_spend(sm) is None
    assert await _unmined(sm) == []


@pytest.mark.parametrize("stage", ["facts", "procedures"])
@pytest.mark.parametrize("gate", ["capped", "unread"])
async def test_no_call_for_a_capped_or_unread_spend(sm, monkeypatch, stage: str, gate: str) -> None:
    digest_id = await _digest(sm)
    server = _serve(monkeypatch)
    await api.set_memory_settings({"dailyDigestSpendCapUsd": 1.0})
    if gate == "capped":
        await _spent(sm, 1.0)
    else:
        failed = AsyncMock(side_effect=RuntimeError("read failed"))
        monkeypatch.setattr(digest_spend, "get_daily_cost", failed)
    run = (
        consolidation.consolidate_episodic_to_semantic
        if stage == "facts"
        else consolidation.consolidate_to_procedural
    )
    retry: set[int] = set()

    await run(sm, _rows(digest_id), retry=retry)

    assert server.calls == []
    assert retry == {digest_id}


@pytest.mark.parametrize("gate", ["capped", "unread"])
async def test_the_tick_leaves_the_digests_of_a_capped_user(sm, monkeypatch, gate: str) -> None:
    digest_id = await _digest(sm)
    server = _serve(monkeypatch)
    await api.set_memory_settings({"dailyDigestSpendCapUsd": 1.0})
    if gate == "capped":
        await _spent(sm, 1.0)
    else:
        failed = AsyncMock(side_effect=RuntimeError("read failed"))
        monkeypatch.setattr(digest_spend, "get_daily_cost", failed)

    await _mine(sm)

    assert server.calls == []
    assert await _unmined(sm) == [digest_id]


async def test_capped_digests_do_not_hold_back_another_user(sm, monkeypatch) -> None:
    monkeypatch.setattr(consolidation, "_DIGEST_BATCH", 2)
    capped = [await _digest(sm, minute=minute) for minute in range(3)]
    second = await _digest(sm, "second-capped", minute=4)
    await _digest(sm, OTHER_USER, minute=5)
    server = _serve(monkeypatch)
    await api.set_memory_settings({"dailyDigestSpendCapUsd": 1.0})
    await _spent(sm, 1.0)
    await _spent(sm, 1.0, "second-capped")

    await _mine(sm)

    assert server.calls == ["facts", "procedures"]
    assert await _unmined(sm) == [*capped, second]


@pytest.mark.parametrize("gate", ["capped", "unread"])
async def test_a_group_with_paid_facts_stores_its_procedures_at_the_cap(
    sm, monkeypatch, gate: str
) -> None:
    """The fact call of the first group reaches the cap, or the spend cannot be read after it."""
    await _digest(sm)
    second = await _digest(sm, minute=1, project=OTHER_PROJECT)
    server = _serve(monkeypatch)
    await api.set_memory_settings({"dailyDigestSpendCapUsd": DIGEST_COST})
    if gate == "unread":
        real = digest_spend.get_daily_cost

        async def unread(*args: Any, **kwargs: Any) -> float:
            if server.calls:
                raise RuntimeError("read failed")
            return await real(*args, **kwargs)

        monkeypatch.setattr(digest_spend, "get_daily_cost", unread)

    await _mine(sm)

    assert server.calls == ["facts", "procedures"]
    assert await stored_spend(sm) == (DIGEST_COST + PROCEDURE_COST, 2)
    async with sm() as session:
        statement = select(SessionMemory).where(SessionMemory.role == "procedure")
        rows = list(await session.scalars(statement))
    assert [(row.project, row.content) for row in rows] == [(PROJECT, PROCEDURE)]
    assert await _unmined(sm) == [second]


@pytest.mark.parametrize("facts", ["failed", "extractive"])
async def test_the_digest_stays_at_the_cap_when_no_facts_were_paid_for(
    sm, monkeypatch, facts: str
) -> None:
    digest_id = await _digest(sm)
    paid: set[int] = set()
    if facts == "failed":
        _serve(monkeypatch, facts=http_error(503))
    else:
        _serve(monkeypatch, candidate=ExtractiveSummarizer())

    await consolidation.consolidate_episodic_to_semantic(sm, _rows(digest_id), paid=paid)

    assert paid == set()
    await api.set_memory_settings({"dailyDigestSpendCapUsd": 1.0})
    await _spent(sm, 1.0)
    retry: set[int] = set()
    await consolidation.consolidate_to_procedural(sm, _rows(digest_id), retry=retry, paid=paid)
    assert retry == {digest_id}
