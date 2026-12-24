"""The reads that place each unread turn in a project: their rule and their growth.

The growth case counts the steps of the SQLite virtual machine, so it reads no clock. 8 times the
turns cost about 8 times the steps. A search for each turn costs about 64 times the steps. The
limit lies between the two.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from memtrunk_memory.repositories import unread_turns
from memtrunk_memory.shared.models import SessionMemory
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import USER, Sessionmaker

sm = coverage.sm
A, B = "/p/alpha", "/p/beta"
_GROWTH = 8
_RATIO_LIMIT = 24
_STEP = 100


def _ts(minute: int) -> str:
    return f"2020-01-01T00:{minute:02d}:00.000Z"


def _random_rows(seed: int, sessions: int) -> list[SessionMemory]:
    """Sessions with few event times, so that many rows share one."""
    rng = random.Random(seed)
    return [
        SessionMemory(
            userId=USER,
            sessionId=f"s-{n}",
            project=rng.choice((None, None, None, A, B)),
            role=rng.choice(("user", "user", "assistant", "summary", "fact", "agent_reported")),
            tier=rng.choice(("working", "working", "episodic")),
            sessionKind=rng.choice((None, None, "interactive", "subagent")),
            ts=_ts(rng.randint(0, 5)),
            content="x" * rng.randint(1, 9),
            consolidatedAt=rng.choice((None, None, None, _ts(9))),
            enrichedAt=_ts(0),
        )
        for n in range(sessions)
        for _ in range(rng.randint(1, 30))
    ]


def _unread(row: SessionMemory) -> bool:
    return row.tier == "working" and row.consolidatedAt is None


def _project_of(row: SessionMemory, rows: list[SessionMemory]) -> str | None:
    """The rule in plain code. At one time a turn places before a digest, then the higher id."""
    if row.project is not None:
        return row.project
    earlier = [
        (other.ts, other.role != "summary", other.id, other.project)
        for other in rows
        if other.sessionId == row.sessionId
        and other.project is not None
        and other.role in ("user", "assistant", "summary")
        and other.sessionKind != "subagent"
        and (other.ts, other.id) < (row.ts, row.id)
    ]
    return max(earlier)[3] if earlier else None


async def follows_the_rule(sm: Sessionmaker, seed: int) -> None:
    """The three reads against ``_project_of`` on random sessions. The PostgreSQL tests use it."""
    async with sm() as session, session.begin():
        rows = _random_rows(seed, 20)
        session.add_all(rows)
        await session.flush()
    ids = sorted({row.sessionId for row in rows})
    placed = {row.id: _project_of(row, rows) for row in rows if _unread(row)}
    ordered = sorted((row for row in rows if _unread(row)), key=lambda row: (row.ts, row.id))
    expected: dict[str, dict[str | None, list[SessionMemory]]] = {}
    for row in ordered:
        expected.setdefault(str(row.sessionId), {}).setdefault(placed[row.id], []).append(row)

    async with sm() as session:
        grouped = await unread_turns.unread_projects(session, user_id=USER, session_ids=ids)
        loose = await unread_turns.loose_places(session, user_id=USER, session_ids=ids)
        of_project: dict[tuple[str, str], list[int]] = {
            (session_id, project): await unread_turns.placed_ids(
                session, user_id=USER, session_id=session_id, project=project, limit=None
            )
            for session_id in ids
            for project in (A, B)
        }

    # The oldest turn orders the projects. The lowest id of each decides a tie.
    assert grouped == {
        session_id: [
            unread_turns.ProjectTurns(
                project,
                turns[0].ts,
                turns[-1].ts,
                len(turns),
                sum(len(turn.content) for turn in turns),
            )
            for project, turns in sorted(
                projects.items(),
                key=lambda item: (item[1][0].ts, min(turn.id for turn in item[1])),
            )
        ]
        for session_id, projects in expected.items()
    }
    assert sorted(loose) == sorted(
        (row.id, row.sessionId, placed[row.id]) for row in ordered if row.project is None
    )
    assert of_project == {
        (session_id, project): [row.id for row in expected.get(session_id, {}).get(project, [])]
        for session_id, project in of_project
    }


@pytest.mark.parametrize("seed", range(6))
async def test_the_reads_follow_the_rule_on_random_sessions(sm, monkeypatch, seed: int) -> None:
    monkeypatch.setattr(unread_turns, "SESSIONS_PER_PASS", 7)
    await follows_the_rule(sm, seed)


async def _steps(sm: Sessionmaker, session_id: str) -> int:
    """The steps of the virtual machine for the grouped read and the read of one run."""
    done: list[None] = []
    async with sm() as session:
        raw = await (await session.connection()).get_raw_connection()
        driver: Any = raw.driver_connection
        await driver.set_progress_handler(lambda: done.append(None), _STEP)
        try:
            await unread_turns.unread_projects(session, user_id=USER, session_ids=[session_id])
            await unread_turns.loose_places(session, user_id=USER, session_ids=[session_id])
            await unread_turns.placed_ids(
                session, user_id=USER, session_id=session_id, project=A, limit=100
            )
        finally:
            await driver.set_progress_handler(None, 0)
    return len(done)


async def _add_session(sm: Sessionmaker, turns: int, first: str | None) -> str:
    async with sm() as session, session.begin():
        session.add_all(
            SessionMemory(
                userId=USER,
                sessionId=f"s-{turns}",
                project=first if n == 0 else None,
                role="user",
                tier="working",
                ts=f"2020-01-01T{n // 3600:02d}:{n // 60 % 60:02d}:{n % 60:02d}.000Z",
                content="The user wrote about the billing service.",
                enrichedAt=_ts(0),
            )
            for n in range(turns)
        )
    return f"s-{turns}"


@pytest.mark.parametrize("first", [None, A], ids=["no_project", "a_project_on_the_first_turn"])
async def test_the_reads_grow_in_proportion_to_the_session(sm, first: str | None) -> None:
    """The large session comes after the first count. So a scan of the whole table for each turn
    shows too."""
    base = await _steps(sm, await _add_session(sm, 200, first))
    grown = await _steps(sm, await _add_session(sm, 200 * _GROWTH, first))

    assert base > 0
    assert grown < base * _RATIO_LIMIT, (base, grown)
