"""Cases of the line of the pairs and of the read of the switches, on PostgreSQL.

``test_memory_retention_pg.py`` imports and runs them, with its database fixtures.
"""

from __future__ import annotations

from sqlalchemy import delete, event, func, select

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation_memory_gate, enrichment, scope_expiry
from memtrunk_memory.shared.models import (
    MemoryPrincipal,
    MemoryPrincipalOrg,
    MemoryPrincipalProject,
    SessionMemory,
)
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_memory_retention_batches import _seed, _stamp, _turn


async def test_the_pairs_take_turns_over_two_sweeps_on_postgresql(
    pg_sessionmaker, monkeypatch
) -> None:
    """Four pairs, two rows for each sweep and one row for each turn of a pair."""
    await api.set_memory_settings(
        {
            "memoryRetentionDays": 1,
            "memoryRetentionMode": "active-days",
            "memoryRetentionAction": "delete",
            "memoryConsolidationEnabled": True,
        }
    )
    monkeypatch.setattr(enrichment, "_SWEEP_BATCH", 1)
    monkeypatch.setattr(enrichment, "_SWEEP_MAX_BATCHES", 2)
    monkeypatch.setattr(scope_expiry, "_PAIR_BATCHES", 1)
    projects = [f"/work/project-{n}" for n in range(4)]
    for project in projects:
        old = [
            _turn(f"old-{n}", days_ago=10, project=project, consolidatedAt=_stamp(9))
            for n in range(3)
        ]
        await _seed(*old, _turn("new", days_ago=0, project=project))

    for _ in range(2):
        assert await enrichment.run_memory_sweep(pg_sessionmaker) == 2

    async with pg_sessionmaker() as session:
        stmt = select(SessionMemory.project, func.count()).group_by(SessionMemory.project)
        left = {project: count for project, count in await session.execute(stmt)}
    assert left == dict.fromkeys(projects, 3)


async def test_one_read_of_the_switches_takes_two_statements_after_the_locks_on_postgresql(
    pg_sessionmaker, monkeypatch
) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    get_memory_settings.cache_clear()
    stamp = _stamp(1)
    statements: list[str] = []

    def record(_conn, _cursor, statement, *_rest) -> None:
        statements.append(statement)

    try:
        async with pg_sessionmaker() as session, session.begin():
            session.add(
                MemoryPrincipalOrg(orgId="org-1", memoryEnabled=True, active=True, syncedAt=stamp)
            )
            session.add(
                MemoryPrincipal(
                    userId="a",
                    orgId="org-1",
                    enabled=True,
                    memoryEnabled=True,
                    memorySelfEnabled=True,
                    memoryAdminEnabled=True,
                    syncedAt=stamp,
                )
            )
            session.add(
                MemoryPrincipalProject(userId="a", project="/work/on", deepMemoryEnabled=True)
            )
            session.add(
                MemoryPrincipalProject(userId="a", project="/work/off", deepMemoryDisabled=True)
            )
        event.listen(pg_sessionmaker.kw["bind"].sync_engine, "before_cursor_execute", record)

        async with pg_sessionmaker() as session:
            scope = await consolidation_memory_gate.read_expiry_scope(session, "a")
        read = list(statements)
    finally:
        async with pg_sessionmaker() as session, session.begin():
            await session.execute(delete(MemoryPrincipal))
            await session.execute(delete(MemoryPrincipalOrg))

    assert scope is not None
    assert (scope.enabled, scope.disabled) == ({"/work/on"}, {"/work/off"})
    assert scope.expires("/work/off") and not scope.expires("/work/on")
    switches = [statement for statement in read if "FROM memory_principal" in statement]
    # The two locks, then the principal row with its org, then the project switches.
    assert ["FOR SHARE" in statement for statement in switches][:4] == [True, True, False, False]
    assert len(switches) == 4
