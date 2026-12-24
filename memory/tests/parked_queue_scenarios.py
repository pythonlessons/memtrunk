"""Many waiting jobs when a Deep memory switch opens. The SQLite and PostgreSQL tests share this.

Three users own ten sessions each. A session holds turns of up to three projects in different
orders, and some hold turns with no project. Each job waits as an earlier build left it: the reason
``gate_off`` and no stored project. Then project ``alpha`` goes on, and later project ``beta``.
Project ``gamma`` stays off. Each text names the project that owns its turn.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pytest
from sqlalchemy import select, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation, summarizer
from memtrunk_memory.repositories import consolidation_jobs
from memtrunk_memory.shared.models import ConsolidationJob, SessionMemory
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import Sessionmaker, add_row, install

USERS = ("u-1", "u-2", "u-3")
A, B, C = "/p/alpha", "/p/beta", "/p/gamma"
SHAPES: tuple[tuple[str | None, ...], ...] = (
    (A, B),
    (B, A),
    (C, A, B),
    (C, B, A),
    (A, C, A, B),
    (C, C, A),
    (B,),
    (C,),
    (A, None, C, None, B, None),
    (None, B, None, A),
)
_NAMES = {A: "alpha", B: "beta", C: "gamma", None: "nowhere"}
_WORD = re.compile(r"\b(alpha|beta|gamma|nowhere)\b")


def _words(*texts: str) -> set[str]:
    return {word for text in texts for word in _WORD.findall(text)}


class _Model(coverage.ChunkModel):
    """Records the texts of each prompt, and writes one fact from each digest."""

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[list[str]] = []

    async def _digest_one(
        self,
        turns: list[dict[str, Any]],
        *,
        observation_date: str = "",
        known_facts: list[str] | None = None,
    ) -> dict[str, Any]:
        texts = [str(turn["content"]) for turn in turns]
        self.prompts.append(texts + list(known_facts or []))
        owner = " ".join(sorted(_words(*texts)))
        number = coverage._numbers(turns)[0]
        return summarizer._empty_digest() | {
            "title": "Billing",
            "summary": " ".join(texts),
            "facts": [{"text": f"The {owner} service listens on port {number}.", "type": "fact"}],
        }

    async def complete_single_attempt(
        self, system: str, prompt: str, *, max_tokens: int, no_persist: bool = False
    ) -> str:
        self.prompts.append([prompt])
        return ""


async def _seed(sm: Sessionmaker) -> dict[int, tuple[str, str, str]]:
    """The turns and their waiting jobs. Returns (user, session, owner) by turn id."""
    turns: dict[int, tuple[str, str, str]] = {}
    number = 0
    for user in USERS:
        for project in (A, B, C):
            await parked.switch(sm, on=False, user=user, project=project)
        for shape, projects in enumerate(SHAPES):
            session_id, owner = f"s-{user}-{shape}", None
            for place, project in enumerate(projects):
                number += 1
                owner = project or owner
                row_id = await add_row(
                    sm,
                    userId=user,
                    sessionId=session_id,
                    project=project,
                    role="user",
                    tier="working",
                    ts=f"2020-01-01T{shape:02d}:{place:02d}:00.000Z",
                    content=f"The user wrote turn{number} about the {_NAMES[owner]} service.",
                )
                turns[row_id] = (user, session_id, _NAMES[owner])
            await parked.park(sm, session_id, userId=user, project=None)
    return turns


async def _wait_is_over(sm: Sessionmaker) -> None:
    async with sm() as session, session.begin():
        await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.status == "pending")
            .values(nextAttemptAt=coverage._ts(0))
        )


async def _run_until_nothing_is_due(sm: Sessionmaker, claims: Counter[int]) -> None:
    """Tick until no work is due. No tick count over 20 is needed, else a job loops."""
    await _wait_is_over(sm)
    claims.clear()
    for _ in range(20):
        if not await consolidation.consolidation_work_due(sm):
            return
        await consolidation.consolidate_working_to_episodic(sm)
    raise AssertionError("work stays due")


async def _rows(sm: Sessionmaker) -> tuple[list[SessionMemory], list[ConsolidationJob]]:
    async with sm() as session:
        rows = list(await session.scalars(select(SessionMemory)))
        jobs = list(await session.scalars(select(ConsolidationJob)))
    return rows, jobs


def _check(
    turns: dict[int, tuple[str, str, str]],
    rows: list[SessionMemory],
    jobs: list[ConsolidationJob],
    open_projects: set[str],
) -> None:
    sources: Counter[int] = Counter()
    for row in (row for row in rows if row.id not in turns):
        name = _NAMES[row.project]
        assert name in open_projects, row.content
        assert _words(row.content) == {name}, row.content
        if row.role == "summary":
            assert {turns[i][1:] for i in row.sourceIds or []} == {(row.sessionId, name)}
            sources.update(row.sourceIds or [])
    assert sources == Counter(
        turn_id for turn_id, (_, _, owner) in turns.items() if owner in open_projects
    )
    for row in (row for row in rows if row.id in turns):
        read = turns[row.id][2] in open_projects
        assert (row.tier, row.consolidatedAt is not None) == (
            ("episodic", True) if read else ("working", False)
        )
    waiting = {
        (user, session) for user, session, owner in turns.values() if owner not in open_projects
    }
    for job in jobs:
        if (job.userId, job.sessionId) in waiting:
            assert (job.status, job.lastDeferReason) == ("pending", "gate_off"), job.sessionId
        else:
            assert (job.status, job.lastDeferReason) == ("done", None), job.sessionId


async def many_waiting_jobs(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch) -> None:
    await api.set_memory_settings(
        coverage.QUIET | {"memoryKnownFactsEnabled": True, "dailyDigestSpendCapUsd": 1000.0}
    )
    model = _Model()
    install(monkeypatch, model, "digest")
    claims: Counter[int] = Counter()
    real = consolidation_jobs.claim_batch

    async def counted(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        claimed = await real(*args, **kwargs)
        claims.update(job["id"] for job in claimed)
        return claimed

    monkeypatch.setattr(consolidation_jobs, "claim_batch", counted)
    turns = await _seed(sm)

    await _run_until_nothing_is_due(sm, claims)
    assert model.prompts == []
    assert set(claims.values()) == {1} and len(claims) == len(USERS) * len(SHAPES)
    _check(turns, *await _rows(sm), set())

    open_projects: set[str] = set()
    for project in (A, B):
        for user in USERS:
            await parked.switch(sm, on=True, user=user, project=project)
        open_projects.add(_NAMES[project])
        await _run_until_nothing_is_due(sm, claims)
        # One claim for the run of the newly open project, and at most one more to wait again.
        assert max(claims.values()) <= 2, claims
        _check(turns, *await _rows(sm), open_projects)

    assert model.prompts
    assert all(len(_words(*prompt)) == 1 for prompt in model.prompts), model.prompts
