"""Rows and reads of the PostgreSQL tests of the memory graph. Each test uses fresh owner ids."""

from __future__ import annotations

import uuid
from typing import Any, Final

import pytest
from sqlalchemy import select

from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.shared.models import MemoryEntity, MemoryEntityMention, MemoryRelation
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings
from tests.test_entity_orphan_cleanup import _PROJECT, _entity, _memory, _mention, _relation, _store

TS: Final = "2026-01-01T00:00:00.000Z"


def new_user() -> str:
    return f"test-graph-{uuid.uuid4().hex}"


@pytest.fixture
def short_timeout(monkeypatch, pg_sessionmaker) -> None:
    """A default statement timeout of one second, so that a lock wait can pass it soon."""
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "1000")
    get_memory_settings.cache_clear()


async def graph_state(user: str) -> tuple[dict[str, int], set[int], list[list[int]]]:
    """The entities with their counts, the mentioned memory ids and the relation sources."""
    async with get_memory_sessionmaker()() as session:
        entities = await session.scalars(select(MemoryEntity).where(MemoryEntity.userId == user))
        mentions = await session.scalars(
            select(MemoryEntityMention.memoryId).where(MemoryEntityMention.userId == user)
        )
        relations = await session.scalars(
            select(MemoryRelation).where(MemoryRelation.userId == user).order_by(MemoryRelation.id)
        )
        return (
            {row.normalizedName: row.mentionCount for row in entities},
            set(mentions),
            [row.sourceMemoryIds for row in relations],
        )


async def seed(user: str, **change: Any) -> tuple[int, int, int]:
    """One memory of *user* with the entity "one", which it mentions. Return (memory, one, two)."""
    (memory,) = await _store(_memory(userId=user, **change))
    one, two = await _store(_entity("one", user_id=user), _entity("two", user_id=user))
    await _store(_mention(one, memory, user_id=user), _relation(one, two, memory, user_id=user))
    return memory, one, two


async def delete_project(user: str) -> int:
    async with get_memory_sessionmaker()() as session, session.begin():
        return await repo.delete_by_project(session, user_id=user, project=_PROJECT)
