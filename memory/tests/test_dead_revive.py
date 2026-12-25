"""A dead digest job gets a limited number of later chances.

Each test runs the real queue and worker on its own SQLite file with a scripted LLM summarizer. No
test waits: it moves the time of the next attempt and of the next chance into the past.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select, update

from memtrunk_memory import api
from memtrunk_memory.admin import consolidation as admin_consolidation
from memtrunk_memory.admin.envelope import AdminCall
from memtrunk_memory.ingestion import consolidation, dead_revive
from memtrunk_memory.ingestion.consolidation_backoff import _defer_streak
from memtrunk_memory.ingestion.summarizer import (
    SummarizerTransientError,
    SummarizerUnavailableError,
)
from memtrunk_memory.repositories import consolidation_jobs, consolidation_revive, events
from memtrunk_memory.shared.models import ConsolidationJob
from memtrunk_memory.shared.platform import clock
from memtrunk_memory.shared.platform.migrations import run_memory_migrations_upgrade_head
from tests import test_digest_chunk_coverage as coverage
from tests.erase_race_support import ERASED, USER, Sessionmaker, install
from tests.settings_support import reset_settings_caches

ChunkModel, _job, _seed, _ts = coverage.ChunkModel, coverage._job, coverage._seed, coverage._ts
sm = coverage.sm
PAST = "2020-01-01T00:00:00.000Z"
THRESHOLD = coverage.DEAD_THRESHOLD


async def _row(sm: Sessionmaker, session_id: str = ERASED, **fields: Any) -> int:
    stamp = clock.now_iso()
    values = {"status": "dead", "attempts": THRESHOLD, "createdAt": stamp, "updatedAt": stamp}
    async with sm() as session, session.begin():
        job = ConsolidationJob(userId=USER, sessionId=session_id, **(values | fields))
        session.add(job)
        await session.flush()
        return job.id


def _unclaimed(job_id: int) -> dict[str, Any]:
    """The claim of a row that ``_row`` wrote with no claim time and no claimer."""
    return {"id": job_id, "claimedAt": None, "claimedBy": None}


async def _due(sm: Sessionmaker) -> None:
    """End the delay of every job: of its next attempt and of its next chance."""
    async with sm() as session, session.begin():
        await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.status != "dead")
            .values(nextAttemptAt=PAST)
        )
        await session.execute(
            update(ConsolidationJob)
            .where(ConsolidationJob.status == "dead")
            .values(reviveNotBefore=PAST)
        )


async def _run_until_quiet(sm: Sessionmaker, model: Any, ticks: int = 60) -> None:
    for _ in range(ticks):
        await consolidation.consolidate_working_to_episodic(sm)
        await _due(sm)


def _seconds_from_now(iso: str) -> float:
    return (datetime.fromisoformat(iso.replace("Z", "+00:00")) - datetime.now(UTC)).total_seconds()


@pytest.mark.parametrize(("revived", "base", "delay"), [
    (0, 3600, 3600),
    (1, 3600, 7200),
    (3, 3600, 28_800),
    (5, 3600, 86_400),
    (2, 60, 240),
])  # fmt: skip
async def test_the_delay_doubles_with_each_revive_up_to_one_day(
    sm, revived: int, base: int, delay: int
) -> None:
    job_id = await _row(sm, status="claimed", attempts=THRESHOLD - 1, reviveCount=revived)

    assert await consolidation_jobs.fail(
        sm,
        _unclaimed(job_id),
        "Boom",
        backoff_base=1,
        backoff_max=1,
        dead_threshold=THRESHOLD,
        revive_backoff_sec=base,
    )

    job = await _job(sm)
    assert job.deadAt == job.updatedAt
    assert _seconds_from_now(job.reviveNotBefore) == pytest.approx(delay, abs=30)


async def test_a_revived_job_dies_at_its_first_failure_also_under_a_higher_threshold(sm) -> None:
    job_id = await _row(sm, status="claimed", attempts=THRESHOLD, reviveCount=1)

    assert await consolidation_jobs.fail(
        sm, _unclaimed(job_id), "Boom", backoff_base=1, backoff_max=1, dead_threshold=THRESHOLD + 50
    )

    assert (await _job(sm)).status == "dead"


@pytest.mark.parametrize(("revive_max", "calls"), [(0, THRESHOLD), (5, THRESHOLD + 5), (2, 7)])
async def test_a_poison_job_costs_a_bounded_number_of_digests(
    sm, monkeypatch, revive_max: int, calls: int
) -> None:
    await _seed(sm, numbers=range(1, 3))
    await api.set_memory_settings({"consolidationDeadReviveMax": revive_max})
    model = ChunkModel(1)
    install(monkeypatch, model, "digest")

    await _run_until_quiet(sm, model)

    job = await _job(sm)
    assert (job.status, job.reviveCount, len(model.calls)) == ("dead", revive_max, calls)


@pytest.mark.parametrize("revive_max", [0, 3])
async def test_one_alert_tells_the_first_death_and_one_the_last(
    sm, monkeypatch, revive_max: int
) -> None:
    """Each alert is acked at once, so the dedupe key alone would not hide a repeat."""
    await _seed(sm, numbers=range(1, 3))
    await api.set_memory_settings({"consolidationDeadReviveMax": revive_max})
    model = ChunkModel(1)
    install(monkeypatch, model, "digest")
    seen: list[str] = []

    for _ in range(40):
        await consolidation.consolidate_working_to_episodic(sm)
        await _due(sm)
        waiting = await events.list_unacked(sm, 50)
        seen += [event.message for event in waiting if event.kind == "consolidation_dead_letter"]
        await events.ack(sm, [event.id for event in waiting])

    assert len(seen) == (2 if revive_max else 1)
    assert seen[0].endswith("at most 3 more time(s)." if revive_max else "An admin can requeue it.")
    assert seen[-1].endswith("An admin can requeue it.")


async def test_a_job_is_not_revived_before_its_delay_is_over(sm) -> None:
    await _row(sm, reviveNotBefore="2999-01-01T00:00:00.000Z")

    assert (
        await consolidation_revive.revive_dead(sm, now=clock.now_iso(), revive_max=5, limit=20) == 0
    )
    assert not await consolidation_revive.has_revivable(sm, now=clock.now_iso(), revive_max=5)
    assert (await _job(sm)).status == "dead"


async def test_a_revive_keeps_the_attempts_and_raises_the_count(sm) -> None:
    await _row(sm, reviveNotBefore=PAST, deadAt=PAST, lastError="Boom")
    now = clock.now_iso()

    assert await consolidation_revive.revive_dead(sm, now=now, revive_max=5, limit=20) == 1

    job = await _job(sm)
    assert (job.status, job.attempts, job.reviveCount) == ("pending", THRESHOLD, 1)
    assert (job.nextAttemptAt, job.reviveNotBefore, job.deadAt) == (now, None, PAST)


async def test_a_success_sets_the_count_to_0_and_so_do_a_requeue_and_new_turns(
    sm, monkeypatch
) -> None:
    await _seed(sm, numbers=range(1, 3))
    await _row(sm, reviveCount=2, deadAt=PAST, reviveNotBefore=PAST)
    model = ChunkModel()
    install(monkeypatch, model, "digest")

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    job = await _job(sm)
    assert (job.status, job.reviveCount, job.deadAt, job.reviveNotBefore) == ("done", 0, None, None)

    async with sm() as session, session.begin():
        await session.execute(update(ConsolidationJob).values(status="done", reviveCount=4))
    await consolidation_jobs.enqueue_idle_sessions(
        sm, sessions=[(USER, ERASED)], now=clock.now_iso()
    )
    assert (await _job(sm)).reviveCount == 0

    async with sm() as session, session.begin():
        await session.execute(update(ConsolidationJob).values(status="dead", reviveCount=4))
    assert await consolidation_jobs.requeue(sm, job.id)
    assert (await _job(sm)).reviveCount == 0


async def test_jobs_that_were_dead_before_the_columns_get_their_chances_20_at_a_time(sm) -> None:
    ids = [
        await _row(sm, f"s-{n:02d}", updatedAt=f"2020-01-01T00:{n:02d}:00.000Z") for n in range(25)
    ]

    assert (
        await consolidation_revive.revive_dead(
            sm, now=clock.now_iso(), revive_max=5, limit=dead_revive.REVIVES_PER_TICK
        )
        == 20
    )

    async with sm() as session:
        revived = list(
            await session.scalars(
                select(ConsolidationJob.id).where(ConsolidationJob.status == "pending")
            )
        )
    assert sorted(revived) == ids[:20]


async def test_one_tick_revives_at_most_20_jobs(sm) -> None:
    for n in range(25):
        await _row(sm, f"s-{n:02d}")
    await api.set_memory_settings({"consolidationBatchSize": 1})

    await consolidation.consolidate_working_to_episodic(sm)

    assert (await consolidation_jobs.status_counts(sm))["dead"] == 5


async def test_a_due_dead_job_is_work_for_the_local_mode(sm) -> None:
    await _row(sm, reviveNotBefore=PAST)

    assert await consolidation.consolidation_work_due(sm)
    await api.set_memory_settings({"consolidationDeadReviveMax": 0})
    assert not await consolidation.consolidation_work_due(sm)


async def test_the_dead_letter_view_shows_the_count_and_the_next_chance(sm) -> None:
    await _row(sm, "s-waits", reviveCount=1, reviveNotBefore="2999-01-01T00:00:00.000Z")
    await _row(sm, "s-spent", reviveCount=5, reviveNotBefore="2999-01-01T00:00:00.000Z")

    view = (await admin_consolidation.dead_letter(None, AdminCall())).body

    seen = {
        row["sessionId"]: (row["reviveCount"], row["nextReviveAt"]) for row in view["deadLetter"]
    }
    assert seen == {"s-waits": (1, "2999-01-01T00:00:00.000Z"), "s-spent": (5, None)}
    assert view["counts"] == {"dead": 2}


@pytest.mark.parametrize(("stored", "used"), [(-3, 0), (0, 0), (5, 5), (500, 50)])
def test_the_revive_maximum_stays_inside_0_and_50(stored: int, used: int) -> None:
    assert dead_revive.effective_revive_max({"consolidationDeadReviveMax": stored}) == used


@pytest.mark.parametrize(("stored", "used"), [(1, 60), (7200, 7200), (10**6, 86_400)])
def test_the_revive_delay_base_stays_inside_60_and_86400(stored: int, used: int) -> None:
    cfg = {"consolidationDeadReviveBackoffSec": stored}
    assert dead_revive.effective_revive_backoff_sec(cfg) == used


def test_the_defaults_are_5_revives_and_one_hour() -> None:
    assert consolidation._QUEUE_DEFAULTS["consolidationDeadReviveMax"] == 5
    assert consolidation._QUEUE_DEFAULTS["consolidationDeadReviveBackoffSec"] == 3600


class Alternating(coverage.ChunkModel):
    """Each call fails in the other of two ways that both take a free retry."""

    async def _digest_one(self, turns: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        self.calls.append(coverage._numbers(turns))
        if len(self.calls) % 2:
            raise SummarizerUnavailableError("scripted outage", status=None)
        raise SummarizerTransientError("scripted timeout")


async def test_two_kinds_of_free_retry_in_turn_still_end_in_a_dead_job(sm, monkeypatch) -> None:
    """A streak for each kind would start again at each change, and the job would never count."""
    await _seed(sm, numbers=range(1, 3))
    monkeypatch.setattr(consolidation, "is_statement_timeout", lambda exc: "timeout" in str(exc))
    model = Alternating()
    install(monkeypatch, model, "digest")

    await _run_until_quiet(sm, model, ticks=200)

    job = await _job(sm)
    assert (job.status, job.reviveCount) == ("dead", 5)
    # Each life of the job takes a few free retries and one counted failure.
    assert len(model.calls) <= (THRESHOLD + 5) * THRESHOLD


@pytest.mark.parametrize(("previous", "reason", "streak"), [
    ("stalled", "connection_lost", 3),
    ("statement_timeout", "summarizer_unavailable", 3),
    ("gate_off", "stalled", 0),
    ("stalled", "no_summarizer", 0),
    ("budget_error", "budget_error", 3),
])  # fmt: skip
async def test_the_releases_after_a_paid_call_share_one_streak(
    sm, previous: str, reason: str, streak: int
) -> None:
    job_id = await _row(sm, status="claimed", lastDeferReason=previous, deferrals=3)

    assert _defer_streak({"lastDeferReason": previous, "deferrals": 3}, reason) == streak
    await consolidation_jobs.release(sm, _unclaimed(job_id), reason=reason)

    assert (await _job(sm)).deferrals == (4 if streak else 1)


@pytest.mark.parametrize(("attempts", "named", "stored"), [
    (0, {}, "/p/stored"),
    (0, {"project": "/p/other"}, "/p/other"),
    (0, {"project": None}, None),
    (1, {"project": "/p/other"}, "/p/stored"),
    (1, {"project": None}, "/p/stored"),
], ids=["not_named", "named", "none", "failing_named", "failing_none"])  # fmt: skip
async def test_a_gate_release_changes_the_project_only_when_the_caller_names_one(
    sm, attempts: int, named: dict[str, str | None], stored: str | None
) -> None:
    job_id = await _row(sm, status="claimed", project="/p/stored", attempts=attempts)

    await consolidation_jobs.release(sm, _unclaimed(job_id), reason="gate_off", **named)

    assert (await _job(sm)).project == stored


def test_an_older_sqlite_file_gains_the_columns_with_a_count_of_0(
    tmp_path: Path, monkeypatch
) -> None:
    file = tmp_path / "older.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    reset_settings_caches()
    run_memory_migrations_upgrade_head()
    with closing(sqlite3.connect(file)) as conn, conn:
        for column in ("reviveCount", "deadAt", "reviveNotBefore"):
            conn.execute(f"ALTER TABLE consolidation_job DROP COLUMN {column}")
        conn.execute(
            'INSERT INTO consolidation_job ("userId", "sessionId", status, attempts, deferrals, '
            "\"createdAt\", \"updatedAt\") VALUES ('u', 's', 'dead', 5, 0, ?, ?)",
            (_ts(0), _ts(0)),
        )

    run_memory_migrations_upgrade_head()

    with closing(sqlite3.connect(file)) as conn:
        query = 'SELECT "reviveCount", "deadAt", "reviveNotBefore" FROM consolidation_job'
        assert conn.execute(query).fetchall() == [(0, None, None)]
