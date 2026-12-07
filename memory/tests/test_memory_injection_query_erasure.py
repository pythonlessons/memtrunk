"""Every erasure path reaches the recall-query store, and none reaches another user's rows.

Each test deletes through the real entry point (admin operation, purge, sweeper, mirror removal) and
asserts both halves: the owner's rows in scope are gone, and every neighbour that differs in
exactly one dimension (other user, other project, other session) survives.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from memtrunk_memory import service_workers
from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.repositories import injection_event, principals, purge
from memtrunk_memory.repositories import memory_injection_query as store
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import (
    MemoryInjectionEvent,
    MemoryInjectionQuery as Row,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

TS = "2026-10-15T10:00:00.000Z"
SENTINEL = "sentinel-secret-text"


def actor(user_id: str = "a") -> MemoryActor:
    return MemoryActor(
        user_id=user_id,
        role="member",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


def days_ago(days: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def query(*, owner="a", project="/p", sid="s", event_id=1, created=TS) -> Row:
    return Row(
        eventId=event_id,
        userId=owner,
        sessionId=sid,
        project=project,
        createdAt=created,
        text="scrubbed query",
        chars=14,
        rawChars=14,
        capChars=100,
        truncated=False,
        sha256="0" * 64,
        version=1,
        path="eager",
        multiHop=False,
        timeWindow=False,
    )


async def seed(*rows) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()


async def seed_matrix() -> None:
    """Ids 1-7: the owner's target, then one neighbour per dimension that must survive."""
    await seed(
        query(),
        query(sid="keep"),
        query(project="/other"),
        query(project=None),
        query(owner="b"),
        query(owner="b", project=None),
        query(project=None, sid="other-null"),
    )


async def surviving() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(Row.id)))


async def test_project_delete_erases_the_owners_queries_of_that_project_only(db_engine):
    await seed_matrix()
    result = await memory_admin_call("projects.delete", actor(), body={"project": "/p"})
    assert result.body["deletedRecallQueries"] == 2
    assert await surviving() == {3, 4, 5, 6, 7}


async def test_null_project_delete_erases_the_owners_null_bucket_queries_only(db_engine):
    await seed_matrix()
    result = await memory_admin_call("projects.delete", actor(), body={"project": "(none)"})
    assert result.body["deletedRecallQueries"] == 2
    assert await surviving() == {1, 2, 3, 5, 6}


async def test_project_delete_for_another_user_never_reaches_these_rows(db_engine):
    await seed_matrix()
    await memory_admin_call("projects.delete", actor("c"), body={"project": "/p"})
    await memory_admin_call("projects.delete", actor("c"), body={"project": "(none)"})
    assert await surviving() == set(range(1, 8))


async def seed_session(*events: MemoryInjectionEvent) -> None:
    await seed(
        SessionMemory(
            userId="a", project="/p", sessionId="s", ts=TS, role="user", content="m", enrichedAt=TS
        ),
        *events,
    )


def event(id: int, *, owner="a", project="/p", sid="s") -> MemoryInjectionEvent:
    return MemoryInjectionEvent(
        id=id, userId=owner, project=project, sessionId=sid, ts=TS, outcome="injected"
    )


async def test_session_removal_erases_the_queries_of_the_sessions_in_that_project(db_engine):
    await seed_matrix()
    await seed_session()
    result = await memory_admin_call(
        "sessions.erase", actor(), body={"project": "/p", "sessionIds": ["s"]}
    )
    assert result.body["deleted"]["memory_injection_query"] == 1
    assert await surviving() == {2, 3, 4, 5, 6, 7}


async def test_session_removal_erases_a_query_by_its_event_even_when_its_keys_differ(db_engine):
    await seed(query(project="/wrong", sid="elsewhere", event_id=1), query(owner="b", event_id=1))
    await seed_session(event(1))
    await memory_admin_call("sessions.erase", actor(), body={"project": "/p", "sessionIds": ["s"]})
    assert await surviving() == {2}


async def test_session_removal_erases_a_query_whose_event_is_gone(db_engine):
    await seed(query(event_id=999))
    await seed_session()
    await memory_admin_call("sessions.erase", actor(), body={"project": "/p", "sessionIds": ["s"]})
    assert await surviving() == set()


async def test_null_project_session_removal_erases_only_the_null_bucket(db_engine):
    await seed_matrix()
    result = await memory_admin_call(
        "sessions.erase", actor(), body={"project": "(none)", "sessionIds": ["s"]}
    )
    assert result.body["deleted"]["memory_injection_query"] == 1
    assert await surviving() == {1, 2, 3, 5, 6, 7}


async def test_session_removal_reports_zero_for_a_repeat(db_engine):
    await seed_matrix()
    await seed_session()
    body = {"project": "/p", "sessionIds": ["s"]}
    await memory_admin_call("sessions.erase", actor(), body=body)
    again = await memory_admin_call("sessions.erase", actor(), body=body)
    assert again.body["deleted"]["memory_injection_query"] == 0


async def test_user_purge_erases_every_query_of_that_user_and_no_other(db_engine):
    await seed_matrix()
    report = await purge.purge_user(get_memory_sessionmaker(), "a")
    assert report.failed_table is None
    assert report.deleted["memory_injection_query"] == 5
    assert report.remaining is not None and report.remaining["memory_injection_query"] == 0
    assert await surviving() == {5, 6}


async def test_user_purge_dry_run_counts_the_queries_without_deleting(db_engine):
    await seed_matrix()
    report = await purge.purge_user(get_memory_sessionmaker(), "a", dry_run=True)
    assert report.deleted["memory_injection_query"] == 5
    assert await surviving() == set(range(1, 8))


async def test_removing_a_principal_erases_that_users_queries_and_no_other(db_engine):
    await seed_matrix()
    async with get_memory_sessionmaker()() as session:
        await principals.delete_principal(session, "a")
        await session.commit()
    assert await surviving() == {5, 6}


async def test_pruning_orphans_erases_the_queries_of_users_the_gateway_no_longer_has(db_engine):
    await seed_matrix()
    async with get_memory_sessionmaker()() as session:
        assert await principals.prune_orphans(session, user_ids=["b"], org_ids=[]) == 0
        await session.commit()
    assert await surviving() == {5, 6}


async def test_pruning_orphans_keeps_the_queries_of_live_users(db_engine):
    await seed_matrix()
    async with get_memory_sessionmaker()() as session:
        await principals.prune_orphans(session, user_ids=["a", "b"], org_ids=[])
        await session.commit()
    assert await surviving() == set(range(1, 8))


@pytest.fixture
def log(monkeypatch):
    lines = SimpleNamespace(warn=[], info=[], debug=[])
    monkeypatch.setattr(
        service_workers,
        "logger",
        SimpleNamespace(
            warn=lines.warn.append,
            info=lines.info.append,
            debug=lines.debug.append,
            error=lines.warn.append,
        ),
    )
    return lines


@pytest.fixture
def warm_knobs(monkeypatch):
    async def set_knobs(**values) -> None:
        monkeypatch.setattr(knob_store, "_cache", values)
        monkeypatch.setattr(knob_store, "_normalized_cache", None)

    return set_knobs


@pytest.fixture(autouse=True)
def small_batches(monkeypatch):
    monkeypatch.setattr(service_workers, "_SWEEP_BATCH", 2)


async def test_the_sweep_expires_queries_older_than_the_shorter_of_the_two_windows(
    db_engine, warm_knobs
):
    await warm_knobs(memoryInjectionEventRetentionDays=30, memoryCaptureRetentionDays=10)
    await seed(query(created=days_ago(11)), query(created=days_ago(40)), query(created=days_ago(9)))
    await service_workers._prune_recall_queries()
    assert await surviving() == {3}


async def test_the_event_window_binds_when_it_is_the_shorter_one(db_engine, warm_knobs):
    await warm_knobs(memoryInjectionEventRetentionDays=5, memoryCaptureRetentionDays=60)
    await seed(query(created=days_ago(6)), query(created=days_ago(4)))
    await service_workers._prune_recall_queries()
    assert await surviving() == {2}


async def test_the_sweep_drains_in_bounded_batches(db_engine, warm_knobs):
    await warm_knobs(memoryInjectionEventRetentionDays=1, memoryCaptureRetentionDays=1)
    await seed(*(query(created=days_ago(3)) for _ in range(7)))
    await service_workers._prune_recall_queries()
    assert await surviving() == set()


@pytest.mark.parametrize(
    "knobs",
    [
        {"memoryInjectionEventRetentionDays": 0, "memoryCaptureRetentionDays": 30},
        {"memoryInjectionEventRetentionDays": 30, "memoryCaptureRetentionDays": "soon"},
        {"memoryInjectionEventRetentionDays": True, "memoryCaptureRetentionDays": 30},
    ],
    ids=["zero", "not-an-int", "bool"],
)
async def test_an_unusable_window_skips_the_prune_instead_of_widening_or_wiping(
    db_engine, warm_knobs, knobs
):
    await warm_knobs(**knobs)
    await seed(query(created=days_ago(100)), query())
    await service_workers._prune_recall_queries()
    assert await surviving() == {1, 2}


async def test_a_cold_knob_cache_skips_the_prune(db_engine):
    assert not knob_store.knobs_loaded()
    await seed(query(created=days_ago(100)))
    await service_workers._prune_recall_queries()
    assert await surviving() == {1}


async def test_the_full_sweep_prunes_queries_once_the_knobs_are_loaded(db_engine, monkeypatch):
    async def load() -> None:
        monkeypatch.setattr(knob_store, "_cache", {"memoryCaptureRetentionDays": 10})

    monkeypatch.setattr(knob_store, "reload", load)
    await seed(query(created=days_ago(11)), query(created=days_ago(1)))
    await service_workers._sweep_injection_events()
    assert await surviving() == {2}


async def test_a_query_prune_fault_does_not_stop_the_event_prune_and_logs_the_type_only(
    db_engine, monkeypatch, log
):
    monkeypatch.setattr(knob_store, "reload", AsyncMock())
    monkeypatch.setattr(store, "delete_older_than", AsyncMock(side_effect=RuntimeError(SENTINEL)))
    monkeypatch.setattr(knob_store, "_cache", {})
    old_event = MemoryInjectionEvent(userId="a", ts=days_ago(90), outcome="injected")
    await seed(old_event)
    await service_workers._sweep_injection_events()
    async with get_memory_sessionmaker()() as session:
        assert list(await session.scalars(select(MemoryInjectionEvent.id))) == []
    (warning,) = log.warn
    assert "recall query prune failed RuntimeError" in warning and SENTINEL not in warning


async def test_an_event_prune_fault_does_not_skip_the_query_prune(db_engine, monkeypatch):
    monkeypatch.setattr(knob_store, "reload", AsyncMock())
    monkeypatch.setattr(knob_store, "_cache", {})
    monkeypatch.setattr(
        injection_event, "delete_old", AsyncMock(side_effect=RuntimeError("retention broke"))
    )
    await seed(query(created=days_ago(100)))
    with pytest.raises(RuntimeError, match="retention broke"):
        await service_workers._sweep_injection_events()
    assert await surviving() == set()
