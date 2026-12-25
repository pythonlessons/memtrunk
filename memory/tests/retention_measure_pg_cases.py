"""Temporary measurement of the retention sweep on PostgreSQL.

``test_memory_retention_pg.py`` imports and runs it, with its database fixtures. To remove it, delete
this file and that import.
"""

from __future__ import annotations

import statistics
import time
import warnings
from collections import defaultdict

from sqlalchemy import delete, event, insert, text

from memtrunk_memory.ingestion import enrichment, parked_expiry
from memtrunk_memory.repositories import parked_turns, session_memory
from memtrunk_memory.shared import knob_store, settings_store
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    MemoryPrincipal,
    MemoryPrincipalOrg,
    MemoryPrincipalProject,
    SessionMemory,
)
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_memory_retention_batches import _stamp


async def test_measure_the_retention_sweep_on_postgresql(pg_sessionmaker, monkeypatch) -> None:
    """It reports numbers as warnings, so a passing run shows them. It asserts only that the
    sweep did the work that the numbers describe."""
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    get_memory_settings.cache_clear()
    statements: list[str] = []

    def record(_conn, _cursor, statement, *_rest) -> None:
        statements.append(statement)

    event.listen(pg_sessionmaker.kw["bind"].sync_engine, "before_cursor_execute", record)

    async def timed(call):
        before, started = len(statements), time.perf_counter()
        result = await call
        return result, statements[before:], (time.perf_counter() - started) * 1000

    def spread(values) -> str:
        ordered = sorted(values)
        p90 = ordered[(len(ordered) - 1) * 9 // 10]
        return (
            f"min {ordered[0]:.1f}, median {statistics.median(ordered):.1f}, p90 {p90:.1f}, "
            f"max {ordered[-1]:.1f}, sum {sum(ordered):.0f}"
        )

    async def configure(mode: str) -> None:
        values = {"memoryRetentionDays": 7, "memoryRetentionMode": mode}
        async with pg_sessionmaker() as session:
            for key, value in (values | {"memoryConsolidationEnabled": True}).items():
                await settings_store.upsert_key(session, key, value)
            await session.commit()
        await knob_store.reload()

    async def store(rows: list[dict]) -> None:
        async with pg_sessionmaker() as session, session.begin():
            await session.execute(insert(SessionMemory), rows)
        async with pg_sessionmaker() as session, session.begin():
            await session.execute(text("ANALYZE session_memory"))
            await session.execute(text("ANALYZE memory_capture_turn"))

    def row(user: str, session_id: str, project: str | None, days_ago: int, **extra) -> dict:
        values = {
            "userId": user,
            "sessionId": session_id,
            "project": project,
            "ts": _stamp(days_ago),
            "role": "user",
            "tier": "working",
            "content": "The user asked about the invoices of the billing service.",
            "consolidatedAt": None,
            "enrichedAt": _stamp(days_ago),
        }
        return values | extra

    def pair_rows(number: int) -> list[dict]:
        """The turns of pair *number*. From 200 on, a digest covers the old ones."""
        covered = number >= 200
        user, project = f"u{number % 60:02d}", f"/work/project-{number:03d}"
        old = {"tier": "episodic", "consolidatedAt": _stamp(29)} if covered else {}
        found = [row(user, f"s{number}-{n % 4}", project, 30 + n % 2, **old) for n in range(40)]
        found += [row(user, f"s{number}-new", project, day) for day in range(7)]
        if covered:
            digest = {"role": "summary", "tier": "episodic"}
            found += [row(user, f"s{number}-{n}", project, 29, **digest) for n in range(4)]
        return found

    def parked_rows(user: str, project: str) -> list[dict]:
        """Twenty old turns of the parked session of *user*. Half of them have no project."""
        session_id = f"s-{user}"
        return [row(user, session_id, project, 31) for _ in range(10)] + [
            row(user, session_id, None, 30) for _ in range(10)
        ]

    async def park(projects: dict[str, str]) -> None:
        """For each user of *projects*, the mirror rows of one org, the closed project and the
        parked job."""
        stamp = _stamp(40)
        async with pg_sessionmaker() as session, session.begin():
            for model in (
                ConsolidationJob,
                MemoryPrincipalProject,
                MemoryPrincipal,
                MemoryPrincipalOrg,
            ):
                await session.execute(delete(model))
            session.add(
                MemoryPrincipalOrg(orgId="org-1", memoryEnabled=True, active=True, syncedAt=stamp)
            )
            for user, project in projects.items():
                session.add(
                    MemoryPrincipal(
                        userId=user,
                        orgId="org-1",
                        enabled=True,
                        memoryEnabled=True,
                        memorySelfEnabled=True,
                        memoryAdminEnabled=True,
                        syncedAt=stamp,
                    )
                )
                session.add(
                    MemoryPrincipalProject(userId=user, project=project, deepMemoryDisabled=True)
                )
                session.add(
                    ConsolidationJob(
                        userId=user,
                        sessionId=f"s-{user}",
                        status="pending",
                        lastDeferReason="gate_off",
                        nextAttemptAt="2999-01-01T00:00:00.000Z",
                        createdAt=stamp,
                        updatedAt=stamp,
                    )
                )

    # Part A: 200 pairs whose old turns no digest covers, and 100 pairs whose old turns one does.
    await configure("active-days")
    rows = [turn for number in range(300) for turn in pair_rows(number)]
    await store(rows)

    cutoff_reads: list[tuple[int, int, float]] = []
    pairs: dict[str, list[tuple[int, float, int]]] = {"not covered": [], "covered": []}
    real_cutoffs, real_drain = session_memory.activity_cutoffs, enrichment._drain_batches

    async def cutoffs(*args, **kwargs):
        result, seen, ms = await timed(real_cutoffs(*args, **kwargs))
        cutoff_reads.append((len(result), len(seen), ms))
        return result

    async def drain(sm, budget, delete_batch, share=None):
        result, seen, ms = await timed(real_drain(sm, budget, delete_batch, share))
        number = int(delete_batch.keywords["project"].rsplit("-", 1)[1])
        pairs["covered" if number >= 200 else "not covered"].append((len(seen), ms, result[0]))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(session_memory, "activity_cutoffs", cutoffs)
        patch.setattr(enrichment, "_drain_batches", drain)
        deleted, seen, ms = await timed(enrichment._sweep_live_memory(pg_sessionmaker))

    ((pair_count, cutoff_statements, cutoff_ms),) = cutoff_reads
    report = [
        f"RETENTION-MEASURE A: {len(rows)} rows, {pair_count} pairs, {deleted} rows deleted, "
        f"one sweep {ms:.0f} ms and {len(seen)} statements",
        f"activity_cutoffs: {cutoff_statements} statements, {cutoff_ms:.1f} ms",
    ]
    for group, calls in pairs.items():
        report.append(f"{group} ({len(calls)} pairs), statements: {spread(c[0] for c in calls)}")
        report.append(f"{group} ({len(calls)} pairs), ms: {spread(c[1] for c in calls)}")
    warnings.warn("\n".join(report), stacklevel=1)
    assert [len(calls) for calls in pairs.values()] == [200, 100]
    assert [{c[2] for c in calls} for calls in pairs.values()] == [{0}, {40}]

    # Part B: 100 users of one org, each with one closed project and 20 old turns in one parked
    # session. Half of the turns have no project.
    async with pg_sessionmaker() as session, session.begin():
        await session.execute(delete(SessionMemory))
    monkeypatch.setenv("AUTH_ENABLED", "true")
    get_memory_settings.cache_clear()
    await configure("calendar-days")
    users = [f"m{n:03d}" for n in range(100)]
    await park(dict.fromkeys(users, "/work/project-a"))
    await store([turn for user in users for turn in parked_rows(user, "/work/project-a")])

    steps: dict[str, list[tuple[str, list[str], float]]] = defaultdict(list)
    first_reads: list[tuple[int, float]] = []
    real_first_read = parked_turns.old_parked_turns

    async def first_read(*args, **kwargs):
        result, seen, ms = await timed(real_first_read(*args, **kwargs))
        first_reads.append((len(seen), ms))
        return result

    def measure(patch, name: str, user_of) -> None:
        real = getattr(parked_expiry, name)

        async def wrapper(*args):
            result, seen, ms = await timed(real(*args))
            steps[user_of(args)].append((name, seen, ms))
            return result

        patch.setattr(parked_expiry, name, wrapper)

    with monkeypatch.context() as patch:
        patch.setattr(parked_turns, "old_parked_turns", first_read)
        measure(patch, "_place", lambda args: args[1].user_id)
        measure(patch, "_wake_open", lambda args: args[1])
        measure(patch, "_expire_of_user", lambda args: args[0].user_id)
        deleted, seen, ms = await timed(enrichment._sweep_live_memory(pg_sessionmaker))

    kinds = {
        "statements": lambda s: True,
        "switch reads": lambda s: "FROM memory_principal" in s and "FOR SHARE" not in s,
        "switch row locks": lambda s: "FROM memory_principal" in s and "FOR SHARE" in s,
        "SET statements": lambda s: s.startswith("SET "),
    }
    ((first_statements, first_ms),) = first_reads
    report = [
        f"RETENTION-MEASURE B: {len(users)} users, {deleted} rows deleted, one sweep {ms:.0f} ms "
        f"and {len(seen)} statements, first read {first_statements} statements {first_ms:.1f} ms",
        f"ms per user: {spread(sum(step[2] for step in calls) for calls in steps.values())}",
    ]
    for kind, matches in kinds.items():
        per_user = [
            sum(matches(s) for _, seen, _ in calls for s in seen) for calls in steps.values()
        ]
        report.append(f"{kind} per user: {spread(per_user)}")
    for name in ("_place", "_wake_open", "_expire_of_user"):
        calls = [step for user_steps in steps.values() for step in user_steps if step[0] == name]
        counts = [
            f"{kind} {sum(matches(s) for step in calls for s in step[1]) / len(users):.1f}"
            for kind, matches in kinds.items()
        ]
        report.append(
            f"{name}, mean per user: {', '.join(counts)}, "
            f"{sum(step[2] for step in calls) / len(users):.1f} ms"
        )
    warnings.warn("\n".join(report), stacklevel=1)
    assert (len(steps), deleted) == (100, 2000)

    # Part C: one sweep with the line and both parts. Pairs 0 to 99 belong to 100 users with a
    # parked session. Pairs 100 to 199 delete nothing, and pairs 200 to 299 are covered.
    async with pg_sessionmaker() as session, session.begin():
        await session.execute(delete(SessionMemory))
    await configure("active-days")
    projects = {user: f"/work/project-{number:03d}" for number, user in enumerate(users)}
    await park(projects)
    rows = [turn for number in range(100, 300) for turn in pair_rows(number)]
    for user, project in projects.items():
        rows += parked_rows(user, project)
        rows += [row(user, f"s-new-{user}", project, day) for day in range(7)]
    await store(rows)
    try:
        deleted, seen, ms = await timed(enrichment._sweep_live_memory(pg_sessionmaker))
    finally:
        async with pg_sessionmaker() as session, session.begin():
            await session.execute(delete(MemoryPrincipal))
            await session.execute(delete(MemoryPrincipalOrg))
    warnings.warn(
        f"RETENTION-MEASURE C: 300 pairs and 100 parked users, {len(rows)} rows, {deleted} rows "
        f"deleted, one sweep {ms:.0f} ms and {len(seen)} statements",
        stacklevel=1,
    )
    assert deleted == 6000
