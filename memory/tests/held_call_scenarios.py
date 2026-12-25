"""Changes that commit while a writer waits for a slow call, with the checks of the result.

The SQLite tests and the PostgreSQL tests share these scenarios. The writers are in
held_call_support.py.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.ingestion import consolidation, consolidation_memory_gate
from memtrunk_memory.shared.models import DigestSpendDaily, SessionMemory
from tests.erase_race_support import (
    ERASED,
    PROJECT,
    USER,
    Sessionmaker,
    erase,
    leaks,
    stored,
)
from tests.held_call_support import (
    BASE,
    CANDIDATE,
    CLAIM,
    MARK,
    OTHER_SOURCE_TEXT,
    WITHDRAWALS,
    Calls,
    Writer,
    _source,
    graph_rows,
    job_states,
    ledger_rows,
    unmined_digests,
    writer,
)
from tests.restated_support import derived, row
from tests.settings_support import reset_settings_caches

PLANNING_CALLS = ("claim_embedding", "adjudicator")
CHANGED = f"{BASE} develop otterthird"
LATER = "2020-05-01T00:00:00.000Z"
# What each writer answers when its consent check stops the write.
_REFUSED = {"report": "ineligible", "turns": "ineligible", "shadow": "ineligible"}
_RELEASE = {"user": "user_memory_off", "forbid": "user_memory_off", "project": "gate_off"}


async def nothing_written(sm: Sessionmaker) -> None:
    """No claim, no digest, no graph row and no ledger row of the writer is stored."""
    assert await leaks(sm, MARK) == []
    assert await graph_rows(sm) == 0
    assert await ledger_rows(sm) == 0


async def erase_inside(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str, point: str, kind: str
) -> None:
    calls = Calls(on={point: lambda: erase(sm, kind)})
    job = await writer(sm, monkeypatch, place, calls)

    await job.run()

    assert calls.on == {}, f"the writer made no call {point}"
    await nothing_written(sm)


async def _held(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str, calls: Calls
) -> tuple[Writer, dict[str, Any] | None]:
    """A writer in multi-tenant mode, and its stored fact as it is before the run."""
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    job = await writer(sm, monkeypatch, place, calls)
    return job, await stored(sm, job.candidate)


async def withdraw_inside(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str, point: str, withdrawal: str
) -> None:
    calls = Calls(on={point: lambda: WITHDRAWALS[withdrawal](sm)})
    job, before = await _held(sm, monkeypatch, place, calls)

    result = await job.run()

    assert calls.on == {}, f"the writer made no call {point}"
    await nothing_written(sm)
    assert await stored(sm, job.candidate) == before
    if place == "digest":
        assert await job_states(sm) == [("pending", _RELEASE[withdrawal])]
    elif place == "mining":
        assert await unmined_digests(sm) == 1
    else:
        assert result == _REFUSED[place]


async def _charged(sm: Sessionmaker) -> list[tuple[float, int]]:
    """The cost and the count of the paid operations of the day, without the family buckets."""
    async with sm() as session:
        statement = select(DigestSpendDaily).where(
            DigestSpendDaily.userId == USER, DigestSpendDaily.bucketDay.not_like("%#%")
        )
        return [(r.costUsd, r.digestCount) for r in await session.scalars(statement)]


# The paid operations up to each call. This module checks no charge for a call that is not here.
_PAID = {"digest": 1, "synthesis": 2, "single": 1}


async def withdraw_early(
    sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str, call: str, withdrawal: str
) -> None:
    """The consent goes during the first model call. No model call or embedding call follows."""
    calls = Calls(on={call: lambda: WITHDRAWALS[withdrawal](sm)})
    job, before = await _held(sm, monkeypatch, place, calls)

    result = await job.run()

    assert calls.on == {}, f"the writer made no call {call}"
    assert calls.seen[calls.seen.index(call) + 1 :] == []
    if paid := _PAID.get(call):
        ((cost, operations),) = await _charged(sm)
        assert cost > 0 and operations == paid
    if call == "procedures":
        # The semantic stage committed before the withdrawal.
        assert {r.tier for r in await derived(sm)} <= {"semantic", "restated"}
        assert await unmined_digests(sm) == 1
        return
    await nothing_written(sm)
    assert await stored(sm, job.candidate) == before
    if place == "digest":
        assert await job_states(sm) == [("pending", _RELEASE[withdrawal])]
    elif place == "mining":
        assert await unmined_digests(sm) == 1
    else:
        assert result == _REFUSED[place]


async def unread_consent(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str) -> None:
    """The consent read in the write transaction fails."""

    async def fail(*_args: Any) -> Any:
        raise RuntimeError("gate store down")

    async def break_the_gate() -> None:
        monkeypatch.setattr(consolidation_memory_gate, "load_deep_scope", fail)

    calls = Calls(on={"adjudicator": break_the_gate})
    job, before = await _held(sm, monkeypatch, place, calls)

    await job.run()

    assert calls.on == {}
    await nothing_written(sm)
    assert await stored(sm, job.candidate) == before
    if place == "digest":
        assert await job_states(sm) == [("pending", "turn_load_error")]
    else:
        assert await unmined_digests(sm) == 1


async def _ingest(sm: Sessionmaker, text: str, ts: str) -> int:
    """Another writer states *text* from one more source of the same session."""
    source = await _source(sm, content=f"{OTHER_SOURCE_TEXT} Again.")
    await consolidation.ingest_facts(
        sm,
        user_id=USER,
        facts=[{"text": text, "type": "fact"}],
        source_ids=[source],
        event_ts=ts,
        project=PROJECT,
    )
    return source


async def concurrent_fold(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str) -> None:
    """Another writer folds into the candidate after this writer read it."""
    others: list[int] = []

    async def fold() -> None:
        others.append(await _ingest(sm, CANDIDATE, LATER))

    calls = Calls(on={"adjudicator": fold})
    job = await writer(sm, monkeypatch, place, calls, procedures=[])
    (first,) = (await stored(sm, job.candidate))["sourceIds"]

    await job.run()

    fact = await row(sm, CANDIDATE)
    assert fact.reinforcements == 2
    assert fact.confidence == pytest.approx(0.676)
    assert fact.importance == pytest.approx(0.8)
    assert {first, others[0]} < set(fact.sourceIds)
    assert len(fact.sourceIds) == 3
    async with sm() as session:
        own = await session.get(SessionMemory, max(fact.sourceIds))
        assert own.sessionId == ERASED


async def closed_target(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, place: str) -> None:
    """Another writer corrects the candidate after this writer read it. This writer corrects it
    too, and must leave the first successor."""
    calls = Calls()
    calls.on["adjudicator"] = lambda: _ingest(sm, CHANGED, LATER)
    job = await writer(sm, monkeypatch, place, calls, procedures=[], verdict="CORRECTION")

    await job.run()

    assert calls.on == {}
    successor = await row(sm, CHANGED)
    closed = await row(sm, CANDIDATE)
    assert (closed.isLatest, closed.supersededBy, closed.tvalidEnd) == (False, successor.id, LATER)
    own = await row(sm, CLAIM)
    assert (own.tier, own.isLatest, own.supersededBy) == ("semantic", True, None)
    assert [r.id for r in await derived(sm) if not r.isLatest] == [closed.id]
