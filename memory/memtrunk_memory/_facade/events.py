"""The alert outbox: the gateway reads memory's unacked events, delivers them, then acks them."""

from __future__ import annotations

from collections.abc import Sequence

from ..shared.platform.engine import get_memory_sessionmaker
from ..repositories import events
from ..repositories.events import MemoryEventRecord


async def list_unacked_memory_events(limit: int) -> list[MemoryEventRecord]:
    """The oldest *limit* events nobody has acked yet, in emit order.

    Delivery is at-least-once: ack only what was handed over, and expect an event again when the
    ack never landed.
    """
    return await events.list_unacked(get_memory_sessionmaker(), limit)


async def ack_memory_events(ids: Sequence[int]) -> int:
    """Mark the events delivered; return how many were newly acked. Idempotent."""
    return await events.ack(get_memory_sessionmaker(), ids)


__all__: list[str] = [
    "MemoryEventRecord",
    "ack_memory_events",
    "list_unacked_memory_events",
]
