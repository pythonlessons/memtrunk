"""Selector -> attempt fence -> stamp, composed end to end.

No production worker calls the selector yet, so this test IS the consumer: it shows the two pieces
compose. A run ``assemble_run`` skips is stamped with no fence row and no spend; a run it keeps
goes through ``guarded_attempt`` with a fake completion, and its source rows are stamped in the
settle transaction, so a paid-but-unpersisted result is fenced across a restart.
"""

from __future__ import annotations

import pytest

from memtrunk_memory.shared.platform import clock as platform_clock
from memtrunk_memory.shared.models import MemoryAttemptFence
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.ingestion.agent_report_selection import (
    AgentDigest,
    assemble_run,
    load_turns,
    ready_runs,
    render_agent_report_content,
)
from memtrunk_memory.ingestion.attempt_guard import guarded_attempt
from memtrunk_memory.repositories import attempt_fence
from tests.agent_report_support import (
    LONG_REPORT,
    ts_before_now,
)
from tests.attempt_fence_support import CAP, DAY, FAMILY, SHARE, USER

PRICE = 0.25


class Worker:
    """A stand-in for a memory worker that calls the selector: one tick over the ready runs."""

    def __init__(self, db, *, max_attempts=1, cap=CAP, completion_error=None, persist_error=None):
        self.db = db
        self.max_attempts = max_attempts
        self.cap = cap
        self.completion_error = completion_error
        self.persist_error = persist_error
        self.completions: list[str] = []
        self.rendered: list[str] = []

    async def stamp(self, session, ids):
        return await session_memory.stamp_agent_report(
            session, user_id=USER, memory_ids=ids, stamp_iso=platform_clock.now_iso()
        )

    async def tick(self) -> dict[str, str]:
        outcomes = {}
        for run in await ready_runs(self.db.sm, user_id=USER):
            async with self.db.sm() as session:
                turns = await load_turns(session, run, user_id=USER)
            ids = [turn.id for turn in turns]
            if (inp := assemble_run(turns, (), globs=[], agent_type=None)) is None:
                async with self.db.sm() as session, session.begin():
                    await self.stamp(session, ids)
                outcomes[run.agent_id] = "skipped"
                continue

            async def complete(agent=run.agent_id, inp=inp):
                self.completions.append(agent)
                if self.completion_error:
                    raise self.completion_error
                return AgentDigest("Reviewed the change", "It is fine.", ("ship it",))

            async def persist(session, digest, ids=ids, inp=inp):
                if self.persist_error:
                    raise self.persist_error
                self.rendered.append(render_agent_report_content(inp, digest))
                await self.stamp(session, ids)

            outcome = await guarded_attempt(
                self.db.sm,
                user_id=USER,
                family=FAMILY,
                subject_key=attempt_fence.subject_key(run.session_id, run.agent_id, run.project),
                max_attempts=self.max_attempts,
                request_prices_usd=[PRICE],
                daily_cap_usd=self.cap,
                family_share_pct=SHARE,
                call=complete,
                candidate_count=1,
                persist=persist,
                session_id=run.session_id,
                project=run.project,
            )
            outcomes[run.agent_id] = outcome.status
        return outcomes


async def seed_runs(db):
    work = [
        await db.seed(
            ts=ts_before_now(5_000),
            agent="work",
            content="applying the fix",
            tool_uses='[{"name": "Edit", "input": {}}]',
        ),
        await db.seed(ts=ts_before_now(4_900), agent="work", content=LONG_REPORT),
    ]
    chatter = [await db.seed(ts=ts_before_now(4_800), agent="chatter", content="Reading the file")]
    return work, chatter


async def spent(db) -> float | None:
    return await db.bucket(DAY)


async def fence_rows(db) -> int:
    return await db.count(MemoryAttemptFence)


async def test_a_skipped_run_is_stamped_with_no_fence_row_and_no_spend_and_a_paid_run_settles(
    selector_db, clock
):
    work, chatter = await seed_runs(selector_db)
    worker = Worker(selector_db)
    assert await worker.tick() == {"work": "completed", "chatter": "skipped"}
    assert worker.completions == ["work"]
    assert worker.rendered and worker.rendered[0].startswith("Reviewed the change\nIt is fine.")
    stamps = await selector_db.stamps()
    assert all(stamps[row] for row in [*work, *chatter])
    assert await fence_rows(selector_db) == 1
    assert await spent(selector_db) == PRICE
    assert await worker.tick() == {}


async def test_a_skipped_run_needs_no_budget_even_when_a_paid_run_is_refused(selector_db, clock):
    work, chatter = await seed_runs(selector_db)
    worker = Worker(selector_db, cap=0.0)
    assert await worker.tick() == {"work": "over_budget", "chatter": "skipped"}
    assert worker.completions == []
    stamps = await selector_db.stamps()
    assert [stamps[row] for row in work] == [None, None]
    assert all(stamps[row] for row in chatter)
    assert await fence_rows(selector_db) == 0
    assert await spent(selector_db) is None


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
async def test_a_paid_run_whose_result_was_lost_is_not_re_sent_under_strict_single_attempt(
    selector_db, clock, restart
):
    work, _ = await seed_runs(selector_db)
    worker = Worker(selector_db, completion_error=ConnectionResetError())
    assert (await worker.tick())["work"] == "unknown"
    if restart:
        await selector_db.restart()
    clock.advance(10_000)
    assert (await worker.tick())["work"] == "exhausted"
    assert worker.completions == ["work"]
    assert await spent(selector_db) == PRICE
    row = await selector_db.fence(attempt_fence.subject_key("s1", "work", "/w/acme"))
    assert (row.status, row.attempts, row.lastError) == ("unknown", 1, "ConnectionResetError")
    stamps = await selector_db.stamps()
    assert [stamps[row] for row in work] == [None, None]


async def test_a_failed_product_write_settles_unknown_and_leaves_the_rows_pending(
    selector_db, clock
):
    work, _ = await seed_runs(selector_db)
    worker = Worker(selector_db, persist_error=RuntimeError("write failed"))
    assert (await worker.tick())["work"] == "unknown"
    assert await spent(selector_db) == PRICE
    stamps = await selector_db.stamps()
    assert [stamps[row] for row in work] == [None, None]
    assert (await worker.tick())["work"] == "exhausted"
    assert worker.completions == ["work"]


async def test_bounded_retries_spend_per_attempt_and_stop_once_the_run_is_stamped(
    selector_db, clock
):
    work, _ = await seed_runs(selector_db)
    worker = Worker(selector_db, max_attempts=2, completion_error=TimeoutError())
    assert (await worker.tick())["work"] == "unknown"
    await selector_db.restart()
    worker.completion_error = None
    assert (await worker.tick())["work"] == "completed"
    assert worker.completions == ["work", "work"]
    assert await spent(selector_db) == 2 * PRICE
    stamps = await selector_db.stamps()
    assert all(stamps[row] for row in work)
    assert "work" not in await worker.tick()
    assert worker.completions == ["work", "work"]
    row = await selector_db.fence(attempt_fence.subject_key("s1", "work", "/w/acme"))
    assert (row.status, row.attempts, row.maxAttempts) == ("settled", 2, 2)
