"""Agent-report run selection and stamping against real file databases.

Both SQLite journal modes, separate connections per session. ``clock`` pins the 'now' that
``ready_runs`` derives its idle cutoff from; row timestamps are offsets from the same instant.
"""

from __future__ import annotations

import asyncio
import math

import pytest
import sqlalchemy as sa

from memtrunk_memory.shared.models import IMPORTED_SIDECHAIN_AGENT_ID, SessionMemory
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.ingestion import agent_report_selection as selection
from memtrunk_memory.ingestion.agent_report_selection import load_turns, ready_runs
from tests.agent_report_support import (
    CONSOLIDATED,
    PROJECT,
    add_turns_bulk,
    ts_before_now,
)
from tests.attempt_fence_support import START_MS, USER

IDLE_BEFORE = ts_before_now(900)
OLD = ts_before_now(7_200)


async def pending(db, **kwargs):
    async with db.sm() as session:
        return await session_memory.pending_agent_runs(
            session, user_id=USER, idle_before=IDLE_BEFORE, **kwargs
        )


async def ready(db, user: str = USER, **kwargs):
    return await ready_runs(db.sm, user_id=user, **kwargs)


async def stamp(db, ids, stamp_iso: str = "stamp", user: str = USER) -> int:
    async with db.sm() as session, session.begin():
        return await session_memory.stamp_agent_report(
            session, user_id=user, memory_ids=ids, stamp_iso=stamp_iso
        )


def keys(runs):
    return [(run.session_id, run.agent_id) for run in runs]


@pytest.mark.parametrize(
    "violation",
    [
        {"tier": "episodic"},
        {"session_kind": "interactive"},
        {"session_kind": None},
        {"consolidated_at": None},
        {"agent_report_at": "2026-02-02T00:00:00.000Z"},
    ],
    ids=["tier", "kind-interactive", "kind-null", "unconsolidated", "already-reported"],
)
async def test_a_row_must_satisfy_all_four_predicates_to_be_pending(selector_db, violation):
    await selector_db.seed(ts=OLD, agent="good")
    await selector_db.seed(ts=OLD, agent="bad", **violation)
    assert keys(await pending(selector_db)) == [("s1", "good")]


async def test_pending_runs_group_turns_by_session_agent_and_project(selector_db):
    for offset in (5_000, 4_000, 3_000):
        await selector_db.seed(ts=ts_before_now(offset))
    await selector_db.seed(ts=OLD, agent="B")
    await selector_db.seed(ts=OLD, session="s2")
    await selector_db.seed(ts=OLD, project=None)
    runs = await pending(selector_db)
    assert sorted(
        ((run.session_id, run.agent_id, run.project, run.turn_count) for run in runs),
        key=lambda item: (item[0], item[1], item[2] or ""),
    ) == [
        ("s1", "A", None, 1),
        ("s1", "A", PROJECT, 3),
        ("s1", "B", PROJECT, 1),
        ("s2", "A", PROJECT, 1),
    ]
    grouped = next(run for run in runs if run.turn_count == 3)
    assert (grouped.oldest_ts, grouped.newest_ts) == (ts_before_now(5_000), ts_before_now(3_000))


async def test_pending_runs_are_scoped_to_the_user_and_optionally_the_project(selector_db):
    await selector_db.seed(ts=OLD, agent="mine")
    await selector_db.seed(ts=OLD, agent="theirs", user="user-2")
    await selector_db.seed(ts=OLD, agent="elsewhere", project="/w/other")
    assert sorted(run.agent_id for run in await pending(selector_db)) == ["elsewhere", "mine"]
    assert keys(await pending(selector_db, project=PROJECT)) == [("s1", "mine")]


async def test_sidechain_and_agentless_rows_are_never_runs_but_are_listed_as_unreconstructable(
    selector_db,
):
    good = await selector_db.seed(ts=OLD, agent="good")
    sidechain = await selector_db.seed(ts=OLD, agent=IMPORTED_SIDECHAIN_AGENT_ID)
    agentless = await selector_db.seed(ts=OLD, agent=None)
    async with selector_db.sm() as session, session.begin():
        orphan = SessionMemory(
            userId=USER,
            sessionId="s1",
            project=PROJECT,
            ts=OLD,
            role="assistant",
            content="x",
            enrichedAt=OLD,
            tier="working",
            consolidatedAt=CONSOLIDATED,
            sessionKind="subagent",
        )
        session.add(orphan)
        await session.flush()
        orphan_id = orphan.id
    assert keys(await pending(selector_db)) == [("s1", "good")]
    async with selector_db.sm() as session:
        unreachable = await session_memory.unreconstructable_pending_ids(session, user_id=USER)
        total = await session_memory.count_pending_agent_turns(session, user_id=USER)
        in_project = await session_memory.count_pending_agent_turns(
            session, user_id=USER, project=PROJECT
        )
    assert unreachable == sorted([sidechain, agentless, orphan_id])
    assert good not in unreachable
    assert total == in_project == 4


async def test_a_run_without_a_session_id_is_its_own_unit_and_is_fully_readable(selector_db, clock):
    ids = [
        await selector_db.seed(ts=ts_before_now(5_000 - index), session=None) for index in range(2)
    ]
    await selector_db.seed(ts=ts_before_now(5_000), session="s1")
    runs = {run.session_id: run for run in await ready(selector_db)}
    assert set(runs) == {None, "s1"} and runs[None].turn_count == 2
    async with selector_db.sm() as session:
        turns = await load_turns(session, runs[None], user_id=USER)
    assert [turn.id for turn in turns] == ids


OTHER = "user-2"


async def test_run_turns_never_include_another_users_rows_with_the_same_session_and_agent(
    selector_db, clock
):
    mine = await selector_db.seed(ts=ts_before_now(5_000), content="mine")
    await selector_db.seed(ts=ts_before_now(5_100), content="theirs-1", user=OTHER)
    await selector_db.seed(ts=ts_before_now(4_900), content="theirs-2", user=OTHER)
    [run] = await ready(selector_db)
    async with selector_db.sm() as session:
        raw = await session_memory.agent_run_turns(
            session, user_id=USER, session_id="s1", agent_id="A", project=PROJECT
        )
        turns = await load_turns(session, run, user_id=USER)
    assert [row["id"] for row in raw] == [turn.id for turn in turns] == [mine]
    assert [turn.content for turn in turns] == ["mine"]


async def test_unreconstructable_ids_never_include_another_users_rows(selector_db):
    mine = await selector_db.seed(ts=OLD, agent=None)
    await selector_db.seed(ts=OLD, agent=None, user=OTHER)
    await selector_db.seed(ts=OLD, agent=IMPORTED_SIDECHAIN_AGENT_ID, user=OTHER)
    async with selector_db.sm() as session:
        assert await session_memory.unreconstructable_pending_ids(session, user_id=USER) == [mine]
        assert len(await session_memory.unreconstructable_pending_ids(session, user_id=OTHER)) == 2


async def test_pending_counts_never_include_another_users_rows(selector_db):
    await selector_db.seed(ts=OLD)
    for agent in ("A", "B", None):
        await selector_db.seed(ts=OLD, agent=agent, user=OTHER)
    async with selector_db.sm() as session:
        assert await session_memory.count_pending_agent_turns(session, user_id=USER) == 1
        assert await session_memory.count_pending_agent_turns(session, user_id=OTHER) == 3
        assert (
            await session_memory.count_pending_agent_turns(session, user_id=USER, project=PROJECT)
            == 1
        )


async def test_unreconstructable_rows_leave_the_pending_set_when_stamped(selector_db):
    sidechain = await selector_db.seed(ts=OLD, agent=IMPORTED_SIDECHAIN_AGENT_ID)
    agentless = await selector_db.seed(ts=OLD, agent=None)
    assert await stamp(selector_db, [sidechain, agentless]) == 2
    async with selector_db.sm() as session:
        assert await session_memory.unreconstructable_pending_ids(session, user_id=USER) == []
        assert await session_memory.count_pending_agent_turns(session, user_id=USER) == 0


async def test_the_idle_gate_is_strict_and_applies_to_the_newest_pending_turn(selector_db, clock):
    await selector_db.seed(ts=IDLE_BEFORE, agent="at-boundary")
    await selector_db.seed(ts=ts_before_now(900.001), agent="just-before")
    await selector_db.seed(ts=ts_before_now(10), agent="recent")
    await selector_db.seed(ts=OLD, agent="mixed")
    await selector_db.seed(ts=ts_before_now(10), agent="mixed")
    assert [run.agent_id for run in await ready(selector_db)] == ["just-before"]
    assert [run.agent_id for run in await pending(selector_db)] == ["just-before"]


async def test_the_idle_cutoff_moves_with_the_clock(selector_db, clock):
    await selector_db.seed(ts=ts_before_now(600))
    assert await ready(selector_db) == []
    clock.advance(301)
    assert keys(await ready(selector_db)) == [("s1", "A")]


@pytest.mark.parametrize(
    ("blocker", "blocks"),
    [
        ({"consolidated_at": None}, True),
        ({"consolidated_at": None, "agent": "other"}, False),
        ({"consolidated_at": None, "user": "user-2"}, False),
        ({"consolidated_at": None, "session": "s2"}, False),
        ({"consolidated_at": None, "tier": "episodic"}, False),
        ({"enriched": False, "ts": IDLE_BEFORE}, True),
        ({"enriched": False, "ts": ts_before_now(10)}, True),
        ({"enriched": False, "ts": ts_before_now(900.001)}, False),
        ({"enriched": False, "ts": ts_before_now(10), "agent": "other"}, False),
        ({"enriched": False, "ts": ts_before_now(10), "user": "user-2"}, False),
        ({"enriched": False, "ts": ts_before_now(10), "session": "s2"}, False),
    ],
    ids=[
        "unconsolidated-same-run",
        "unconsolidated-other-agent",
        "unconsolidated-other-user",
        "unconsolidated-other-session",
        "unconsolidated-non-working-tier",
        "capture-at-cutoff",
        "capture-recent",
        "capture-just-before-cutoff",
        "capture-other-agent",
        "capture-other-user",
        "capture-other-session",
    ],
)
async def test_a_run_is_ready_only_when_nothing_of_it_is_in_flight(selector_db, blocker, blocks):
    await selector_db.seed(ts=OLD)
    await selector_db.seed(**({"ts": OLD} | blocker))
    async with selector_db.sm() as session:
        is_ready = await session_memory.agent_run_ready(
            session,
            user_id=USER,
            session_id="s1",
            agent_id="A",
            project=PROJECT,
            idle_before=IDLE_BEFORE,
        )
    assert is_ready is not blocks


@pytest.mark.parametrize(
    ("project", "other_project"),
    [(PROJECT, "/w/other"), (PROJECT, None), (None, PROJECT)],
    ids=["named-projects", "named-vs-null", "null-vs-named"],
)
@pytest.mark.parametrize("blocker", ["unconsolidated", "recent-capture"])
async def test_cross_project_collisions_do_not_block_run_readiness(
    selector_db, clock, project, other_project, blocker
):
    await selector_db.seed(ts=OLD, project=project)
    if blocker == "unconsolidated":
        await selector_db.seed(ts=OLD, project=other_project, consolidated_at=None)
    else:
        await selector_db.seed(ts=ts_before_now(10), project=other_project, enriched=False)
    [run] = await ready(selector_db)
    assert (run.session_id, run.agent_id, run.project, run.turn_count) == ("s1", "A", project, 1)
    if project is not None:
        assert await ready(selector_db, project=project) == [run]


async def test_ready_runs_skip_a_busy_run_but_still_return_the_idle_ones(selector_db, clock):
    await selector_db.seed(ts=ts_before_now(9_000), agent="busy")
    await selector_db.seed(ts=ts_before_now(8_000), agent="busy", consolidated_at=None)
    await selector_db.seed(ts=ts_before_now(7_000), agent="idle")
    assert [run.agent_id for run in await ready(selector_db)] == ["idle"]
    assert [run.agent_id for run in await pending(selector_db)] == ["busy", "idle"]


async def test_runs_are_ordered_by_their_oldest_pending_turn(selector_db, clock):
    await selector_db.seed(ts=ts_before_now(10_000), agent="x")
    await selector_db.seed(ts=ts_before_now(3_000), agent="x")
    await selector_db.seed(ts=ts_before_now(9_000), agent="y")
    await selector_db.seed(ts=ts_before_now(8_000), agent="y")
    await selector_db.seed(ts=ts_before_now(9_500), agent="z")
    assert [run.agent_id for run in await ready(selector_db)] == ["x", "z", "y"]


def test_the_selection_bounds_are_the_contract_numbers():
    assert (
        selection.AGENT_RUN_IDLE_S,
        selection.CANDIDATE_RUNS_PER_QUERY,
        selection.MAX_RUNS_PER_TICK,
        selection.MAX_TURNS_PER_RUN,
    ) == (900, 100, 25, 2_000)


async def test_a_tick_takes_at_most_25_runs_oldest_first(selector_db, clock):
    for index in range(30):
        await selector_db.seed(ts=ts_before_now(20_000 - index * 10), agent=f"a{index:02}")
    runs = await ready(selector_db)
    assert [run.agent_id for run in runs] == [f"a{index:02}" for index in range(25)]
    assert [run.agent_id for run in await ready(selector_db, limit=2)] == ["a00", "a01"]


async def test_the_candidate_scan_is_bounded_before_readiness_is_checked(
    selector_db, clock, monkeypatch
):
    for index in range(5):
        await selector_db.seed(ts=ts_before_now(20_000 - index * 10), agent=f"a{index}")
        if index < 3:
            await selector_db.seed(ts=ts_before_now(100), agent=f"a{index}", consolidated_at=None)
    monkeypatch.setattr(selection, "CANDIDATE_RUNS_PER_QUERY", 3)
    assert await ready(selector_db) == []
    monkeypatch.setattr(selection, "CANDIDATE_RUNS_PER_QUERY", 5)
    assert [run.agent_id for run in await ready(selector_db)] == ["a3", "a4"]


async def test_pending_runs_honour_their_own_limit(selector_db):
    for index in range(3):
        await selector_db.seed(ts=ts_before_now(9_000 - index), agent=f"a{index}")
    assert [run.agent_id for run in await pending(selector_db, limit=2)] == ["a0", "a1"]


async def test_ready_runs_are_scoped_to_the_user_and_project(selector_db, clock):
    await selector_db.seed(ts=OLD, agent="mine")
    await selector_db.seed(ts=OLD, agent="theirs", user="user-2")
    await selector_db.seed(ts=OLD, agent="elsewhere", project="/w/other")
    assert sorted(run.agent_id for run in await ready(selector_db)) == ["elsewhere", "mine"]
    assert [run.agent_id for run in await ready(selector_db, project=PROJECT)] == ["mine"]
    assert [run.agent_id for run in await ready(selector_db, user="user-2")] == ["theirs"]


async def test_a_run_is_read_back_as_ordered_turns_with_their_tool_names(selector_db, clock):
    second = await selector_db.seed(
        ts=ts_before_now(5_000),
        content="second",
        tool_uses='[{"name": "Edit", "input": {}}]',
        correlation_id="req-2",
    )
    first = await selector_db.seed(ts=ts_before_now(6_000), content="first")
    await selector_db.seed(ts=ts_before_now(5_500), agent="other", content="not mine")
    await selector_db.seed(ts=ts_before_now(4_000), consolidated_at=None, content="in flight")
    [run] = [run for run in await pending(selector_db) if run.agent_id == "A"]
    async with selector_db.sm() as session:
        turns = await load_turns(session, run, user_id=USER)
    assert [(turn.id, turn.content, turn.tool_names, turn.correlation_id) for turn in turns] == [
        (first, "first", (), None),
        (second, "second", ("Edit",), "req-2"),
    ]


@pytest.mark.parametrize(
    ("project", "other_project"),
    [(PROJECT, "/w/other"), (PROJECT, None), (None, PROJECT)],
    ids=["named-projects", "named-vs-null", "null-vs-named"],
)
async def test_cross_project_collisions_do_not_mix_pending_turns(
    selector_db, clock, project, other_project
):
    other = await selector_db.seed(ts=ts_before_now(7_000), project=other_project, content="other")
    second = await selector_db.seed(ts=ts_before_now(5_000), project=project, content="second")
    first = await selector_db.seed(ts=ts_before_now(6_000), project=project, content="first")
    runs = {run.project: run for run in await ready(selector_db)}
    assert set(runs) == {project, other_project}
    async with selector_db.sm() as session:
        turns = await load_turns(session, runs[project], user_id=USER)
        other_turns = await load_turns(session, runs[other_project], user_id=USER)
    assert [(turn.id, turn.content) for turn in turns] == [(first, "first"), (second, "second")]
    assert [turn.id for turn in other_turns] == [other]
    assert await stamp(selector_db, [turn.id for turn in turns]) == 2
    assert (await selector_db.stamps())[other] is None


async def test_a_run_is_read_in_chunks_of_2000_turns_and_the_remainder_reappears(
    selector_db, clock
):
    start_ms = START_MS - 7_200_000
    ids = await add_turns_bulk(selector_db, 2_001, session="big", agent="A", start_ms=start_ms)
    [run] = await ready(selector_db)
    assert run.turn_count == 2_001
    async with selector_db.sm() as session:
        first_chunk = await load_turns(session, run, user_id=USER)
    assert [turn.id for turn in first_chunk] == ids[:2_000]
    assert await stamp(selector_db, [turn.id for turn in first_chunk]) == 2_000
    [rest] = await ready(selector_db)
    assert (rest.session_id, rest.turn_count) == ("big", 1)
    async with selector_db.sm() as session:
        assert [turn.id for turn in await load_turns(session, rest, user_id=USER)] == ids[2_000:]


@pytest.mark.parametrize("count", [0, 1, 25, 26, 51])
async def test_stamping_runs_in_slices_of_25_ids_and_sums_the_rowcounts(selector_db, count):
    ids = (
        await add_turns_bulk(selector_db, count, session="s", agent="A", start_ms=START_MS - 10**7)
        if count
        else []
    )
    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("UPDATE session_memory"):
            statements.append(statement)

    sa.event.listen(selector_db.engine.sync_engine, "before_cursor_execute", capture)
    try:
        assert await stamp(selector_db, ids) == count
        assert len(statements) == math.ceil(count / 25)
        assert await stamp(selector_db, ids, "again") == 0
    finally:
        sa.event.remove(selector_db.engine.sync_engine, "before_cursor_execute", capture)
    assert set((await selector_db.stamps()).values()) <= {"stamp"}


async def test_stamping_only_touches_the_users_still_pending_rows(selector_db):
    mine = await selector_db.seed(ts=OLD)
    already = await selector_db.seed(ts=OLD, agent_report_at="earlier")
    theirs = await selector_db.seed(ts=OLD, user="user-2")
    in_flight = await selector_db.seed(ts=OLD, consolidated_at=None)
    episodic = await selector_db.seed(ts=OLD, tier="episodic")
    interactive = await selector_db.seed(ts=OLD, session_kind="interactive")
    everything = [mine, already, theirs, in_flight, episodic, interactive]
    assert await stamp(selector_db, everything) == 1
    stamps = await selector_db.stamps()
    assert stamps[mine] == "stamp" and stamps[already] == "earlier"
    assert [stamps[row] for row in (theirs, in_flight, episodic, interactive)] == [None] * 4


async def test_a_stamped_run_stops_being_pending(selector_db, clock):
    ids = [await selector_db.seed(ts=ts_before_now(5_000 - i)) for i in range(3)]
    assert len(await ready(selector_db)) == 1
    assert await stamp(selector_db, ids) == 3
    assert await ready(selector_db) == []
    async with selector_db.sm() as session:
        assert await session_memory.count_pending_agent_turns(session, user_id=USER) == 0


@pytest.mark.parametrize("stampers", [2, 3])
async def test_concurrent_stampers_of_the_same_rows_stamp_each_row_exactly_once(
    selector_db, stampers
):
    ids = await add_turns_bulk(selector_db, 60, session="s", agent="A", start_ms=START_MS - 10**7)
    counts = await asyncio.gather(
        *(stamp(selector_db, ids, f"stamper-{index}") for index in range(stampers))
    )
    assert sum(counts) == len(ids)
    assert sorted(counts) == [0] * (stampers - 1) + [len(ids)]
    assert len(set((await selector_db.stamps()).values())) == 1


async def test_concurrent_stampers_with_overlapping_rows_split_them_without_double_counting(
    selector_db,
):
    ids = await add_turns_bulk(selector_db, 50, session="s", agent="A", start_ms=START_MS - 10**7)
    first, second = await asyncio.gather(
        stamp(selector_db, ids[:35], "first"), stamp(selector_db, ids[15:], "second")
    )
    assert (await selector_db.pending_ids()) == set()
    assert first + second == len(ids)
