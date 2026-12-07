"""Memory's event outbox: alerts memory records, and the gateway reads and acks.

``emit_memory_event`` is best-effort and never raises into the worker or request that called it
(task cancellation excepted), so a broken outbox can cost an alert but never a digest or a
recall. It skips an event whose ``dedupeKey`` is already waiting unacked, and prunes on every
emit, so the table stays bounded however long nothing drains it. Delivery is at-least-once: the
reader acks only ids it already delivered, and a redelivered event is the consumer's to collapse.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

from sqlalchemy import CursorResult, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import MemoryEvent
from ..shared.platform.clock import iso_after_seconds, now_iso
from ..shared.platform.logs import logger

RETENTION_DAYS: Final = 7
MAX_ROWS: Final = 10_000

EventAudience = Literal["admins", "user"]


@dataclass(frozen=True, slots=True)
class MemoryEventRecord:
    id: int
    kind: str
    severity: str
    audience: EventAudience
    subject_user_id: str | None
    title: str
    message: str
    link: str | None
    metadata: dict[str, Any]
    dedupe_key: str


async def _prune(session: AsyncSession) -> None:
    cutoff = iso_after_seconds(-RETENTION_DAYS * 86400)
    await session.execute(delete(MemoryEvent).where(MemoryEvent.createdAt < cutoff))
    oldest_dropped_id = await session.scalar(
        select(MemoryEvent.id).order_by(MemoryEvent.id.desc()).offset(MAX_ROWS).limit(1)
    )
    if oldest_dropped_id is not None:
        await session.execute(delete(MemoryEvent).where(MemoryEvent.id <= oldest_dropped_id))


async def emit_memory_event(
    sm: async_sessionmaker[AsyncSession],
    *,
    kind: str,
    severity: str,
    audience: EventAudience,
    title: str,
    message: str,
    dedupe_key: str,
    subject_user_id: str | None = None,
    link: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Record one event unless an unacked one with the same *dedupe_key* is already waiting.

    Returns True when the event is recorded or already waiting, and False when the write failed.
    """
    try:
        async with sm() as session, session.begin():
            waiting = select(MemoryEvent.id).where(
                MemoryEvent.dedupeKey == dedupe_key, MemoryEvent.ackedAt.is_(None)
            )
            if await session.scalar(waiting.limit(1)) is not None:
                return True
            session.add(
                MemoryEvent(
                    createdAt=now_iso(),
                    kind=kind,
                    severity=severity,
                    audience=audience,
                    subjectUserId=subject_user_id,
                    dedupeKey=dedupe_key,
                    title=title,
                    message=message,
                    link=link,
                    metadataJson=metadata or {},
                )
            )
            await session.flush()
            await _prune(session)
    except Exception as exc:  # noqa: BLE001 — best-effort: an alert must never break its caller
        logger.warn(f"memory event emit failed for {kind}: {type(exc).__name__}")
        return False
    return True


async def list_unacked(sm: async_sessionmaker[AsyncSession], limit: int) -> list[MemoryEventRecord]:
    """The oldest *limit* unacked events, in emit order."""
    async with sm() as session:
        rows = await session.scalars(
            select(MemoryEvent)
            .where(MemoryEvent.ackedAt.is_(None))
            .order_by(MemoryEvent.id)
            .limit(limit)
        )
        return [
            MemoryEventRecord(
                id=row.id,
                kind=row.kind,
                severity=row.severity,
                audience=cast(EventAudience, row.audience),
                subject_user_id=row.subjectUserId,
                title=row.title,
                message=row.message,
                link=row.link,
                metadata=dict(row.metadataJson),
                dedupe_key=row.dedupeKey,
            )
            for row in rows
        ]


async def ack(sm: async_sessionmaker[AsyncSession], ids: Sequence[int]) -> int:
    """Mark the given events delivered; return how many were newly acked."""
    if not ids:
        return 0
    async with sm() as session, session.begin():
        result = await session.execute(
            update(MemoryEvent)
            .where(MemoryEvent.id.in_(ids), MemoryEvent.ackedAt.is_(None))
            .values(ackedAt=now_iso())
        )
        return cast(CursorResult[Any], result).rowcount or 0


__all__ = [
    "MAX_ROWS",
    "RETENTION_DAYS",
    "EventAudience",
    "MemoryEventRecord",
    "ack",
    "emit_memory_event",
    "list_unacked",
]
