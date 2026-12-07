"""Gateway-owned policy memory reads but never decides: the pushed row and its in-process cache.

The gateway is the only writer: ``upsert_gateway_policy`` replaces the one ``memory_gateway_policy``
row on the caller's session, then ``refresh_gateway_policy`` re-reads the committed row into this
process's cache and tells the other workers to do the same. Everything else in memory/ reads the
warm cache (``current_policy``, no I/O) from a tick or a request.

The defaults are closed: a cold cache, a missing row and an unreadable table all read as capture
off and catalog prices only, so a gateway that never pushed can only narrow what memory does.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field

from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from .platform.invalidation import publish_invalidation, register_handler
from .platform.engine import get_memory_sessionmaker
from .models import MemoryGatewayPolicy
from .platform.clock import now_iso
from .platform.logs import logger

INVALIDATION_DOMAIN = "memory_gateway_policy"
_ROW_ID = 1

PriceOverrides = Mapping[str, Mapping[str, Mapping[str, float]]]


@dataclass(frozen=True, slots=True)
class GatewayPolicy:
    sessionCaptureEnabled: bool = False
    priceOverrides: PriceOverrides = field(default_factory=dict)


_CLOSED = GatewayPolicy()
_cache: GatewayPolicy | None = None
_reload_lock = asyncio.Lock()


def current_policy() -> GatewayPolicy:
    """The warm policy, or the closed default while nothing was ever loaded. No I/O."""
    return _cache or _CLOSED


async def read_gateway_policy(session: AsyncSession) -> GatewayPolicy:
    """The stored policy on *session*, or the closed default when no row was ever pushed."""
    row = await session.get(MemoryGatewayPolicy, _ROW_ID, populate_existing=True)
    if row is None:
        return _CLOSED
    return GatewayPolicy(bool(row.sessionCaptureEnabled), row.priceOverrides)


async def upsert_gateway_policy(session: AsyncSession, policy: GatewayPolicy) -> None:
    """Replace the stored policy; the caller owns the transaction and refreshes after commit."""
    values = {
        "sessionCaptureEnabled": policy.sessionCaptureEnabled,
        "priceOverrides": {
            provider: {model: dict(rates) for model, rates in models.items()}
            for provider, models in policy.priceOverrides.items()
        },
        "syncedAt": now_iso(),
    }
    insert = sqlite_insert if session.get_bind().dialect.name == "sqlite" else postgresql_insert
    await session.execute(
        insert(MemoryGatewayPolicy)
        .values(id=_ROW_ID, **values)
        .on_conflict_do_update(index_elements=[MemoryGatewayPolicy.id], set_=values)
    )


async def ensure_loaded() -> None:
    """Register the cross-worker re-warm and load the cache once. Idempotent."""
    register_handler(INVALIDATION_DOMAIN, reload)
    if _cache is None:
        await reload()


async def reload() -> None:
    """Re-read the stored policy into the cache; an unreadable table keeps the previous value."""
    global _cache
    async with _reload_lock:
        try:
            async with get_memory_sessionmaker()() as session:
                _cache = await read_gateway_policy(session)
        except Exception as exc:  # noqa: BLE001 — a settings outage must not break boot or a tick
            logger.warn(f"memory gateway policy load failed, keeping the previous value: {exc}")


async def refresh_gateway_policy() -> None:
    """Adopt the committed row here and have every other worker do the same."""
    register_handler(INVALIDATION_DOMAIN, reload)
    await reload()
    await publish_invalidation(INVALIDATION_DOMAIN)


def reset_for_testing() -> None:
    global _cache, _reload_lock
    _cache = None
    _reload_lock = asyncio.Lock()
