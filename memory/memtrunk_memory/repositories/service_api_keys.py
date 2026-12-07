"""Persistence for ``memory_service_api_key``: the hashed keys of the service's own callers.

Never holds, returns or logs a raw key: the caller hashes it first, and a row read back carries
only the prefix that lets a human recognise it. Every function opens its own transaction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from sqlalchemy import CursorResult, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.models import MemoryServiceApiKey


@dataclass(frozen=True, slots=True)
class ServiceApiKeyRecord:
    id: int
    name: str
    key_prefix: str
    user_id: str
    scopes: tuple[str, ...]
    created_at: str
    revoked_at: str | None
    last_used_at: str | None


def _record(row: MemoryServiceApiKey) -> ServiceApiKeyRecord:
    return ServiceApiKeyRecord(
        row.id,
        row.name,
        row.keyPrefix,
        row.userId,
        tuple(row.scopes),
        row.createdAt,
        row.revokedAt,
        row.lastUsedAt,
    )


async def insert(
    sm: async_sessionmaker[AsyncSession],
    *,
    name: str,
    key_prefix: str,
    key_hash: str,
    user_id: str,
    scopes: Sequence[str],
    created_at: str,
) -> ServiceApiKeyRecord:
    async with sm() as session, session.begin():
        row = MemoryServiceApiKey(
            name=name,
            keyPrefix=key_prefix,
            keyHash=key_hash,
            userId=user_id,
            scopes=list(scopes),
            createdAt=created_at,
        )
        session.add(row)
        await session.flush()
        return _record(row)


async def list_all(sm: async_sessionmaker[AsyncSession]) -> list[ServiceApiKeyRecord]:
    async with sm() as session:
        rows = await session.scalars(select(MemoryServiceApiKey).order_by(MemoryServiceApiKey.id))
        return [_record(row) for row in rows]


async def revoke(sm: async_sessionmaker[AsyncSession], key_id: int, *, revoked_at: str) -> bool:
    """Stop *key_id* working. False when it does not exist or was already revoked."""
    async with sm() as session, session.begin():
        result = cast(
            CursorResult[tuple[()]],
            await session.execute(
                update(MemoryServiceApiKey)
                .where(MemoryServiceApiKey.id == key_id, MemoryServiceApiKey.revokedAt.is_(None))
                .values(revokedAt=revoked_at)
            ),
        )
        return result.rowcount > 0


async def find_active_by_hash(
    sm: async_sessionmaker[AsyncSession], key_hash: str
) -> ServiceApiKeyRecord | None:
    async with sm() as session:
        row = await session.scalar(
            select(MemoryServiceApiKey).where(
                MemoryServiceApiKey.keyHash == key_hash, MemoryServiceApiKey.revokedAt.is_(None)
            )
        )
        return None if row is None else _record(row)


async def touch(
    sm: async_sessionmaker[AsyncSession], key_id: int, *, now: str, stale_before: str
) -> None:
    """Stamp ``lastUsedAt`` unless it is already newer than *stale_before*, so a busy key costs
    one write a minute rather than one per request."""
    async with sm() as session, session.begin():
        await session.execute(
            update(MemoryServiceApiKey)
            .where(
                MemoryServiceApiKey.id == key_id,
                (MemoryServiceApiKey.lastUsedAt.is_(None))
                | (MemoryServiceApiKey.lastUsedAt < stale_before),
            )
            .values(lastUsedAt=now)
        )
