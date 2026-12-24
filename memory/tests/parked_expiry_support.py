"""Parked sessions and their retention sweep. The SQLite and PostgreSQL tests share them."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.shared.models import (
    ConsolidationJob,
    MemoryPrincipalProject,
    SessionMemory,
    SessionMemoryArchive,
)
from tests.erase_race_support import ERASED, PROJECT, USER, Sessionmaker, add_row

MODES = ("calendar-days", "active-days")
ACTIONS = ("delete", "retain-inactive")
OLD = "2020-01-01T00:00:00.000Z"
NEWER = "2020-02-01T00:00:00.000Z"


async def settings(mode: str = "calendar-days", action: str = "delete") -> None:
    await api.set_memory_settings(
        {
            "memoryRetentionDays": 1,
            "memoryRetentionMode": mode,
            "memoryRetentionAction": action,
        }
    )


async def switch(sm: Sessionmaker, *, on: bool, user: str = USER, project: str = PROJECT) -> None:
    async with sm() as session, session.begin():
        if (row := await session.get(MemoryPrincipalProject, (user, project))) is None:
            row = MemoryPrincipalProject(userId=user, project=project)
            session.add(row)
        row.deepMemoryEnabled, row.deepMemoryDisabled = on, not on


async def turn(sm: Sessionmaker, **fields: Any) -> int:
    values: dict[str, Any] = {
        "role": "user",
        "tier": "working",
        "ts": OLD,
        "content": "The user asked about the invoices of the billing service.",
    }
    return await add_row(sm, **(values | fields))


async def newer_day(sm: Sessionmaker, project: str = PROJECT) -> None:
    """One newer active day of the project, so that the older day is outside a window of 1 day."""
    await turn(sm, sessionId="s-newer", project=project, ts=NEWER)


async def park(sm: Sessionmaker, session_id: str = ERASED, **fields: Any) -> int:
    """A job that waits behind a closed switch, as the worker leaves it."""
    values: dict[str, Any] = {
        "userId": USER,
        "sessionId": session_id,
        "status": "pending",
        "lastDeferReason": "gate_off",
        "deferrals": 3,
        "nextAttemptAt": "2999-01-01T00:00:00.000Z",
        "createdAt": OLD,
        "updatedAt": OLD,
    }
    async with sm() as session, session.begin():
        job = ConsolidationJob(**(values | fields))
        session.add(job)
        await session.flush()
        return job.id


async def set_job(sm: Sessionmaker, **values: Any) -> None:
    async with sm() as session, session.begin():
        await session.execute(update(ConsolidationJob).values(**values))


async def kept(sm: Sessionmaker, ids: list[int]) -> list[int]:
    async with sm() as session:
        statement = select(SessionMemory.id).where(SessionMemory.id.in_(ids))
        return sorted(await session.scalars(statement))


async def archived(sm: Sessionmaker) -> list[int]:
    async with sm() as session:
        return sorted(await session.scalars(select(SessionMemoryArchive.memoryId)))


async def sweep(sm: Sessionmaker) -> int:
    return await enrichment.run_memory_sweep(sm)
