"""Recall-query store: insert, scoped deletes and the bounded expiry; the event write's id."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from memtrunk_memory.repositories import injection_event
from memtrunk_memory.repositories import memory_injection_query as store
from memtrunk_memory.shared.models import MemoryInjectionEvent, MemoryInjectionQuery as Row
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

REC = {
    "text": "scrubbed query",
    "chars": 14,
    "rawChars": 20,
    "capChars": 100,
    "truncated": False,
    "sha256": "0" * 64,
    "version": 1,
    "path": "eager",
    "questionType": None,
    "multiHop": False,
    "timeWindow": True,
}


async def write_event(session, **overrides) -> int:
    values = {
        "ts": "2026-10-15T10:00:00.000Z",
        "correlation_id": "c1",
        "user_id": "u1",
        "session_id": "s1",
        "agent_id": None,
        "parent_agent_id": None,
        "project": "/p",
        "outcome": "injected",
        "top_relevance": None,
        "row_count": 0,
        "injected_chars": 0,
        "candidate_ids": [],
        "candidate_scores": [],
        "candidate_dense_scores": [],
        "rendered_ids": [],
        "pool_ids": [],
        "config_fingerprint": None,
    } | overrides
    return await injection_event.record(session, **values)


async def test_the_event_write_returns_the_id_the_row_was_stored_under(db_engine):
    async with get_memory_sessionmaker()() as session:
        first = await write_event(session)
        second = await write_event(session)
        await session.commit()
        stored = list(await session.scalars(select(MemoryInjectionEvent.id).order_by("id")))
    assert isinstance(first, int) and first != second
    assert stored == [first, second]


async def test_the_event_id_is_usable_before_the_commit_for_a_sibling_row(db_engine):
    async with get_memory_sessionmaker()() as session:
        event_id = await write_event(session)
        await store.record(
            session,
            event_id=event_id,
            user_id="u1",
            session_id="s1",
            project="/p",
            correlation_id="c1",
            rec=REC,
        )
        await session.commit()
        row = (await session.scalars(select(Row))).one()
    assert (row.eventId, row.userId, row.sessionId, row.project, row.correlationId) == (
        event_id,
        "u1",
        "s1",
        "/p",
        "c1",
    )
    assert (row.text, row.chars, row.rawChars, row.capChars, row.timeWindow) == (
        "scrubbed query",
        14,
        20,
        100,
        True,
    )
    assert row.createdAt


async def test_a_rolled_back_transaction_leaves_neither_the_event_nor_the_query(db_engine):
    async with get_memory_sessionmaker()() as session:
        event_id = await write_event(session)
        await store.record(
            session,
            event_id=event_id,
            user_id="u1",
            session_id=None,
            project=None,
            correlation_id=None,
            rec=REC,
        )
        await session.rollback()
        assert await session.scalar(select(func.count()).select_from(Row)) == 0
        assert await session.scalar(select(func.count()).select_from(MemoryInjectionEvent)) == 0


async def seed(session, *created: str) -> None:
    for stamp in created:
        await store.record(
            session,
            event_id=1,
            user_id="u1",
            session_id=None,
            project=None,
            correlation_id=None,
            rec=REC,
        )
    rows = list(await session.scalars(select(Row).order_by(Row.id)))
    for row, stamp in zip(rows, created, strict=True):
        row.createdAt = stamp
    await session.commit()


async def test_expiry_is_bounded_and_oldest_first(db_engine):
    async with get_memory_sessionmaker()() as session:
        await seed(
            session,
            "2026-01-01T00:00:00.000Z",
            "2026-01-02T00:00:00.000Z",
            "2026-03-01T00:00:00.000Z",
        )
        assert (
            await store.delete_older_than(session, before_iso="2026-02-01T00:00:00.000Z", limit=1)
            == 1
        )
        assert list(await session.scalars(select(Row.id).order_by(Row.id))) == [2, 3]
        assert (
            await store.delete_older_than(session, before_iso="2026-02-01T00:00:00.000Z", limit=5)
            == 1
        )
        assert list(await session.scalars(select(Row.id))) == [3]


async def test_expiry_rejects_a_non_positive_limit(db_engine):
    async with get_memory_sessionmaker()() as session:
        with pytest.raises(ValueError, match="at least 1"):
            await store.delete_older_than(session, before_iso="2026-02-01T00:00:00.000Z", limit=0)


async def test_every_delete_is_owner_scoped(db_engine):
    async with get_memory_sessionmaker()() as session:
        for user in ("u1", "u2"):
            await store.record(
                session,
                event_id=1,
                user_id=user,
                session_id="s1",
                project="/p",
                correlation_id=None,
                rec=REC,
            )
        await session.commit()
        events = select(MemoryInjectionEvent.id).where(MemoryInjectionEvent.userId == "u1")
        assert await store.delete_by_project(session, user_id="u3", project="/p") == 0
        assert (
            await store.delete_for_sessions(
                session, user_id="u3", project="/p", session_ids=["s1"], event_ids=events
            )
            == 0
        )
        assert await store.delete_for_user(session, user_id="u3") == 0
        assert await session.scalar(select(func.count()).select_from(Row)) == 2
        assert await store.delete_for_user(session, user_id="u1") == 1
        assert list(await session.scalars(select(Row.userId))) == ["u2"]
