"""Repository for MemorySetting (the memory knob key-value store)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from .models import MemorySetting


async def get_all(session: AsyncSession) -> dict[str, Any]:
    """Return every MemorySetting row as a plain key to value dict."""
    return {row.key: row.value for row in (await session.scalars(select(MemorySetting))).all()}


async def get_many(session: AsyncSession, keys: tuple[str, ...]) -> dict[str, Any]:
    """Return the stored value of each present key in *keys*."""
    rows = await session.scalars(select(MemorySetting).where(MemorySetting.key.in_(keys)))
    return {row.key: row.value for row in rows}


async def upsert_key(session: AsyncSession, key: str, value: Any) -> None:
    """Atomically insert or replace one key; the caller owns the transaction."""
    insert = sqlite_insert if session.get_bind().dialect.name == "sqlite" else postgresql_insert
    statement = insert(MemorySetting).values(key=key, value=value)
    await session.execute(
        statement.on_conflict_do_update(index_elements=[MemorySetting.key], set_={"value": value})
    )


async def upsert_all(session: AsyncSession, data: dict[str, Any]) -> None:
    """Upsert only keys in *data*; sorted keys give overlapping patches one lock order."""
    for key in sorted(data):
        await upsert_key(session, key, data[key])
