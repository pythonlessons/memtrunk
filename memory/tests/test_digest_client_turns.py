"""A user turn that a client program wrote reaches no digest and no derived row.

Each test runs the real worker on its own SQLite file. The summarizer builds its real prompts and
parses a scripted reply. Each client turn carries the marker word, so a search of each column of
each memory table shows where its text went.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.shared.models import SessionMemory
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import (
    ERASED,
    KEPT,
    MARKER,
    PromptModel,
    Sessionmaker,
    add_row,
    allow_deep,
    install,
    leaks,
)

_digests, _job, _tick, _ts = coverage._digests, coverage._job, coverage._tick, coverage._ts
sm = coverage.sm

# One text for each kind of client turn, from the literals of the client's own requests.
CLIENT_TEXTS = (
    f"Output token limit hit. Resume directly — no apology, no recap of what you were doing. {MARKER}",
    f"Perform a web search for the query: {MARKER}",
    f"This session is being continued from a previous conversation that ran out of context. {MARKER}",
    f"[SUGGESTION MODE: Suggest what the user might naturally type next into Claude Code.] {MARKER}",
)
PERSON = "The billing service sends the invoices of the month."
ANSWER = "Output token limit hit. Resume directly — no apology, no recap of what you were doing."


async def _turns(sm: Sessionmaker, *turns: tuple[str, str], session_id: str = ERASED) -> list[int]:
    await allow_deep(sm)
    return [
        await add_row(
            sm,
            sessionId=session_id,
            role=role,
            tier="working",
            ts=_ts(n),
            content=content,
            importance=1.0 if content in CLIENT_TEXTS else 0.2,
            originClass="owner",
            sessionKind="interactive",
        )
        for n, (role, content) in enumerate(turns, start=1)
    ]


async def _rows(sm: Sessionmaker, ids: list[int]) -> list[SessionMemory]:
    statement = select(SessionMemory).where(SessionMemory.id.in_(ids)).order_by(SessionMemory.id)
    async with sm() as session:
        return list(await session.scalars(statement))


async def test_the_digest_reads_no_client_text_and_keeps_the_answers(sm, monkeypatch) -> None:
    client = [("user", text) for text in CLIENT_TEXTS]
    ids = await _turns(sm, ("user", PERSON), ("assistant", ANSWER), *client)
    model = PromptModel()
    install(monkeypatch, model, "digest")

    assert await _tick(sm) == 1

    (prompt,) = model.prompts
    assert MARKER not in prompt and PERSON in prompt and ANSWER in prompt
    assert await leaks(sm) == ["session_memory.content"]
    (digest,) = await _digests(sm)
    assert digest.sourceIds == ids[:2]
    assert (digest.ts, digest.importance) == (_ts(2), pytest.approx(0.2))
    rows = await _rows(sm, ids)
    assert [(row.tier, bool(row.consolidatedAt)) for row in rows] == [
        ("episodic", True),
        ("episodic", True),
        *[("working", True)] * len(CLIENT_TEXTS),
    ]
    assert await _tick(sm) == 0


async def test_the_prefetch_of_the_lookahead_reads_no_client_text(sm, monkeypatch) -> None:
    for session_id in (ERASED, KEPT):
        await _turns(sm, ("user", PERSON), ("user", CLIENT_TEXTS[0]), session_id=session_id)
    await api.set_memory_settings({"consolidationLookahead": 2})
    model = PromptModel()
    install(monkeypatch, model, "digest")

    assert await _tick(sm) == 2

    assert len(model.prompts) == 2
    assert not any(MARKER in prompt for prompt in model.prompts)


@pytest.mark.parametrize("mode", ["calendar-days", "active-days"])
async def test_a_session_of_client_turns_costs_no_call_and_expires(
    sm, monkeypatch, mode: str
) -> None:
    ids = await _turns(sm, *[("user", text) for text in CLIENT_TEXTS])
    model = PromptModel()
    install(monkeypatch, model, "digest")
    charged: list[Any] = []
    monkeypatch.setattr(
        "memtrunk_memory.repositories.digest_spend.add_daily_cost",
        lambda *args, **kwargs: charged.append(kwargs),
    )

    assert await _tick(sm) == 1

    assert (model.prompts, charged, await _digests(sm)) == ([], [], [])
    assert (await _job(sm)).status == "done"
    if mode == "active-days":
        # One newer active day, so the day of the client turns is outside a window of 1 day.
        await add_row(
            sm, sessionId=KEPT, role="user", tier="working", ts="2020-02-01T00:00:00.000Z"
        )
    await api.set_memory_settings({"memoryRetentionDays": 1, "memoryRetentionMode": mode})
    await enrichment.run_memory_sweep(sm)

    assert await _rows(sm, ids) == []


async def test_a_turn_of_a_person_stays_until_a_digest_covers_it(sm) -> None:
    ids = await _turns(sm, ("user", PERSON))
    await api.set_memory_settings(
        {"memoryRetentionDays": 1, "memoryRetentionMode": "calendar-days"}
    )

    await enrichment.run_memory_sweep(sm)

    assert [row.id for row in await _rows(sm, ids)] == ids
