"""Shared fixtures for the attempt-fence tests: a REAL file-backed SQLite database reopened
on demand (separate connections, both journal modes) and a controllable clock."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from memtrunk_memory.shared.models import DigestSpendDaily, MemoryAttemptFence, MemoryBase
from memtrunk_memory.repositories import attempt_fence
from memtrunk_memory.shared.platform import clock as platform_clock

USER = "user-1"
FAMILY = "agent-report"
START_MS = int(datetime(2026, 3, 1, 10, 0, 0, tzinfo=UTC).timestamp() * 1000)
DAY = "2026-03-01"
CAP = 10.0
SHARE = 50.0


class FenceDb:
    """A file database whose engine can be disposed and reopened, like a process restart."""

    def __init__(self, path: Path, journal_mode: str) -> None:
        self.path = path
        self.journal_mode = journal_mode
        self.engine = None
        self.sm: async_sessionmaker[AsyncSession] = None  # type: ignore[assignment]

    async def open(self) -> None:
        self.engine = create_async_engine(
            f"sqlite+aiosqlite:///{self.path}", connect_args={"timeout": 60}
        )
        self.sm = async_sessionmaker(self.engine, expire_on_commit=False)

    async def create_schema(self) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(sa.text(f"PRAGMA journal_mode={self.journal_mode}"))
            await connection.run_sync(
                lambda sync: MemoryBase.metadata.create_all(
                    sync, tables=[MemoryAttemptFence.__table__, DigestSpendDaily.__table__]
                )
            )

    async def restart(self) -> None:
        await self.engine.dispose()
        await self.open()

    async def fence(
        self, subject: str, family: str = FAMILY, user_id: str = USER
    ) -> MemoryAttemptFence | None:
        async with self.sm() as session:
            return await attempt_fence.get(
                session, user_id=user_id, family=family, subject_key=subject
            )

    async def bucket(self, bucket_day: str) -> float | None:
        async with self.sm() as session:
            return await session.scalar(
                sa.select(DigestSpendDaily.costUsd).where(
                    DigestSpendDaily.userId == USER, DigestSpendDaily.bucketDay == bucket_day
                )
            )

    async def count(self, model: type) -> int:
        async with self.sm() as session:
            return await session.scalar(sa.select(sa.func.count()).select_from(model)) or 0


def iso_from_ms(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms % 1000:03d}Z"


class FakeClock:
    def __init__(self, ms: int = START_MS) -> None:
        self.ms = ms

    def now_iso(self) -> str:
        return iso_from_ms(self.ms)

    def iso_after_seconds(self, seconds: float) -> str:
        return iso_from_ms(self.ms + int(seconds * 1000))

    def advance(self, seconds: float) -> None:
        self.ms += int(seconds * 1000)


@pytest.fixture(params=["DELETE", "WAL"])
async def fence_db(tmp_path, request):
    db = FenceDb(tmp_path / "fence.db", request.param)
    await db.open()
    await db.create_schema()
    try:
        yield db
    finally:
        await db.engine.dispose()


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(platform_clock, "now_iso", fake.now_iso)
    monkeypatch.setattr(platform_clock, "iso_after_seconds", fake.iso_after_seconds)
    return fake


def claim_kwargs(subject: str, **overrides):
    return {
        "user_id": USER,
        "family": FAMILY,
        "subject_key": subject,
        "max_attempts": 3,
        "reservation_usd": 0.25,
        "daily_cap_usd": CAP,
        "family_share_pct": SHARE,
        "lease_s": 210.0,
    } | overrides
