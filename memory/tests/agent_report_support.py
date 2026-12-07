"""Shared fixtures and seed helpers for the agent-report selector tests.

``selector_db`` is a REAL file-backed SQLite database (both journal modes, separate
connections per session) holding the session tables and the fence tables.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa

from memtrunk_memory.shared.models import (
    DigestSpendDaily,
    MemoryAttemptFence,
    MemoryBase,
    MemoryCaptureTurn,
    SessionMemory,
)
from tests.attempt_fence_support import START_MS, USER, FenceDb, iso_from_ms
from tests.capture_support import capture_turn

PROJECT = "/w/acme"
CONSOLIDATED = "2026-02-01T00:00:00.000Z"
LONG_REPORT = "R" * 400


class SelectorDb(FenceDb):
    async def create_schema(self) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(sa.text(f"PRAGMA journal_mode={self.journal_mode}"))
            await connection.run_sync(
                lambda sync: MemoryBase.metadata.create_all(
                    sync,
                    tables=[
                        MemoryCaptureTurn.__table__,
                        SessionMemory.__table__,
                        MemoryAttemptFence.__table__,
                        DigestSpendDaily.__table__,
                    ],
                )
            )

    async def seed(self, **turn) -> int | None:
        return await add_turn(self, **turn)

    async def pending_ids(self) -> set[int]:
        async with self.sm() as session:
            return set(
                (
                    await session.scalars(
                        sa.select(SessionMemory.id).where(SessionMemory.agentReportAt.is_(None))
                    )
                ).all()
            )

    async def stamps(self) -> dict[int, str | None]:
        async with self.sm() as session:
            rows = await session.execute(sa.select(SessionMemory.id, SessionMemory.agentReportAt))
            return {row_id: stamp for row_id, stamp in rows.all()}


@pytest.fixture(params=["DELETE", "WAL"])
async def selector_db(tmp_path, request):
    db = SelectorDb(tmp_path / "selector.db", request.param)
    await db.open()
    await db.create_schema()
    try:
        yield db
    finally:
        await db.engine.dispose()


def ts_before_now(seconds: float) -> str:
    """An ISO ts *seconds* before the FakeClock's start time (the 'now' every test runs at)."""
    return iso_from_ms(START_MS - int(seconds * 1000))


async def add_turn(
    db: FenceDb,
    *,
    ts: str,
    session: str = "s1",
    agent: str | None = "A",
    user: str = USER,
    project: str | None = PROJECT,
    role: str = "assistant",
    content: str = "work",
    tool_uses: str | None = None,
    correlation_id: str | None = None,
    consolidated_at: str | None = CONSOLIDATED,
    session_kind: str | None = "subagent",
    tier: str = "working",
    agent_report_at: str | None = None,
    enriched: bool = True,
) -> int | None:
    """One captured turn: a session_content row and (when *enriched*) its linked memory row."""
    async with db.sm() as session_, session_.begin():
        captured = capture_turn(
            userId=user,
            sessionId=session,
            agentId=agent,
            project=project,
            ts=ts,
            role=role,
            content=content,
            toolUses=tool_uses,
            correlationId=correlation_id,
        )
        session_.add(captured)
        await session_.flush()
        if not enriched:
            return None
        memory = SessionMemory(
            sessionContentId=captured.id,
            userId=user,
            sessionId=session,
            project=project,
            ts=ts,
            role=role,
            content=content,
            enrichedAt=ts,
            tier=tier,
            consolidatedAt=consolidated_at,
            agentReportAt=agent_report_at,
            sessionKind=session_kind,
        )
        session_.add(memory)
        await session_.flush()
        return memory.id


async def add_turns_bulk(
    db: FenceDb, count: int, *, session: str, agent: str, start_ms: int
) -> list[int]:
    """*count* consolidated subagent turns, one second apart starting at *start_ms*."""
    async with db.sm() as session_, session_.begin():
        contents = [
            capture_turn(
                userId=USER,
                sessionId=session,
                agentId=agent,
                project=PROJECT,
                ts=iso_from_ms(start_ms + index * 1000),
                role="assistant",
                content=f"turn {index}",
            )
            for index in range(count)
        ]
        session_.add_all(contents)
        await session_.flush()
        memories = [
            SessionMemory(
                sessionContentId=captured.id,
                userId=USER,
                sessionId=session,
                project=PROJECT,
                ts=captured.ts,
                role="assistant",
                content=captured.content,
                enrichedAt=captured.ts,
                tier="working",
                consolidatedAt=CONSOLIDATED,
                sessionKind="subagent",
            )
            for captured in contents
        ]
        session_.add_all(memories)
        await session_.flush()
        return [memory.id for memory in memories]
