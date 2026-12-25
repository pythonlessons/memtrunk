"""The retention batch archives the rows it deletes, in the same transaction, and only those rows."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select, update

from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import principals, session_memory
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    MemoryConcept,
    MemoryEntityMention,
    SessionMemory,
    SessionMemoryArchive,
    SessionMemoryChunk,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import PrincipalSnapshot
from memtrunk_memory.shared.zstd_codec import decompress_text
from tests.settings_support import enable_auth
from tests.test_memory_retention_batches import after_the_id_read


def _stamp(days_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _turn(content: str, *, days_ago: float = 10, user: str = "a", **extra: Any) -> SessionMemory:
    return SessionMemory(
        userId=user,
        project="/p",
        sessionId="s1",
        ts=_stamp(days_ago),
        content=content,
        enrichedAt=_stamp(days_ago),
        **({"tier": "working", "role": "user"} | extra),
    )


async def _seed(*rows: SessionMemory) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()
        return [row.id for row in rows]


async def _principal(user_id: str, *, opted_in: bool) -> None:
    snapshot = PrincipalSnapshot(
        userId=user_id,
        enabled=True,
        approvedAt=None,
        role="member",
        orgId=None,
        memoryEnabled=True,
        memorySelfEnabled=True,
        memoryAdminEnabled=False,
        sessionContentOptIn=opted_in,
        captureUnattributedEnabled=False,
        agentMemoryOptInAt=None,
        usefulnessJudgeOptInAt=None,
        usefulnessJudgeEnabledAt=None,
        usefulnessCrosscheckOptInAt=None,
        usefulnessJudgeEnabled=False,
    )
    async with get_memory_sessionmaker()() as session, session.begin():
        await principals.upsert_principal(session, snapshot)


async def _archive() -> list[SessionMemoryArchive]:
    async with get_memory_sessionmaker()() as session:
        return list(await session.scalars(select(SessionMemoryArchive).order_by("id")))


async def _live() -> set[str]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(SessionMemory.content)))


async def _delete_old(*, archive: bool, limit: int = 100) -> int:
    async with get_memory_sessionmaker()() as session:
        deleted = await session_memory.delete_old(
            session, _stamp(5), limit=limit, grace_cutoff_iso=_stamp(5), archive=archive
        )
        await session.commit()
        return deleted


@pytest.fixture(autouse=True)
def _no_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extensions, "_registered", [])


def _text(row: SessionMemoryArchive) -> str:
    assert row.contentZ is not None and row.codec is not None and row.rawBytes is not None
    return decompress_text(row.contentZ, row.codec, row.rawBytes)


async def test_an_archiving_batch_keeps_each_deleted_row_with_its_metadata(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    (old_id, _new_id) = await _seed(
        _turn(
            "old text",
            sessionContentId=41,
            importance=0.7,
            originClass="live",
            sessionKind="main",
            accessCount=3,
            lastAccessedAt=_stamp(9),
        ),
        _turn("new text", days_ago=0),
    )

    assert await _delete_old(archive=True) == 1

    (row,) = await _archive()
    assert await _live() == {"new text"}
    assert (row.memoryId, row.sessionContentId, row.userId, row.sessionId, row.project) == (
        old_id,
        41,
        "a",
        "s1",
        "/p",
    )
    assert (row.role, row.tier, row.importance, row.originClass, row.sessionKind) == (
        "user",
        "working",
        0.7,
        "live",
        "main",
    )
    assert (row.accessCount, row.codec) == (3, "zstd9v1")
    assert row.ts < _stamp(5) and row.archivedAt >= _stamp(0.01)
    assert _text(row) == "old text"
    assert row.rawBytes == len("old text".encode())


async def test_a_batch_without_the_archive_flag_writes_no_archive_row(db_engine) -> None:
    await _seed(_turn("old text"))

    assert await _delete_old(archive=False) == 1

    assert await _live() == set()
    assert await _archive() == []


async def test_the_archive_flag_is_required_on_the_inner_batch(db_engine) -> None:
    async with get_memory_sessionmaker()() as session:
        with pytest.raises(TypeError, match="archive"):
            await session_memory._delete_doomed_batch(  # type: ignore[call-arg]
                session, SessionMemory.id > 0, 1
            )


async def test_an_owner_without_consent_gets_ids_and_metadata_but_no_text(db_engine) -> None:
    await _principal("a", opted_in=True)
    await _principal("b", opted_in=False)
    await _seed(_turn("consented", user="a"), _turn("withheld secret", user="b"))

    assert await _delete_old(archive=True) == 2

    rows = {row.userId: row for row in await _archive()}
    assert _text(rows["a"]) == "consented"
    assert (rows["b"].contentZ, rows["b"].codec, rows["b"].rawBytes) == (None, None, None)
    assert (rows["b"].project, rows["b"].tier, rows["b"].role) == ("/p", "working", "user")
    stored = [row.contentZ for row in rows.values() if row.contentZ is not None]
    assert not any(b"withheld secret" in blob for blob in stored)


async def test_an_owner_with_no_mirror_row_keeps_text_only_on_an_instance_without_auth(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_auth(monkeypatch, False)
    await _seed(_turn("open instance"))
    assert await _delete_old(archive=True) == 1
    (row,) = await _archive()
    assert _text(row) == "open instance"


async def test_an_owner_with_no_mirror_row_gets_no_text_when_auth_is_on(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_auth(monkeypatch, True)
    await _seed(_turn("unmirrored"))
    assert await _delete_old(archive=True) == 1
    (row,) = await _archive()
    assert row.contentZ is None and row.userId == "a"


async def test_a_held_memory_is_neither_archived_nor_deleted(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    held_id, _doomed_id = await _seed(_turn("held"), _turn("doomed"))
    extension = MemoryExtension(retention_hold=lambda: SessionMemory.id == held_id)
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [extension])

    assert await _delete_old(archive=True) == 1

    assert await _live() == {"held"}
    assert [_text(row) for row in await _archive()] == ["doomed"]


async def test_a_memory_recalled_after_the_id_read_is_neither_archived_nor_deleted(
    db_engine,
) -> None:
    await _principal("a", opted_in=True)
    protected_id, doomed_id = await _seed(_turn("protected"), _turn("doomed"))
    async with get_memory_sessionmaker()() as session:

        async def recall() -> None:
            stmt = update(SessionMemory).where(SessionMemory.id == protected_id)
            await session.execute(stmt.values(lastAccessedAt=_stamp(0)))

        after_the_id_read(session, recall)
        deleted = await session_memory.delete_old(
            session, _stamp(5), limit=10, grace_cutoff_iso=_stamp(5), archive=True
        )
        await session.commit()

    assert deleted == 1
    assert await _live() == {"protected"}
    assert [row.memoryId for row in await _archive()] == [doomed_id]


async def test_the_archive_holds_exactly_the_deleted_rows_when_the_hold_changes_mid_batch(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    protected_id, doomed_id = await _seed(_turn("protected"), _turn("doomed"))
    extension = MemoryExtension(retention_hold=lambda: SessionMemory.consolidatedAt.is_not(None))
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [extension])
    async with get_memory_sessionmaker()() as session:

        async def hold() -> None:
            stmt = update(SessionMemory).where(SessionMemory.id == protected_id)
            await session.execute(stmt.values(consolidatedAt=_stamp(0)))

        after_the_id_read(session, hold)
        await session_memory.delete_old(session, _stamp(5), limit=10, archive=True)
        await session.commit()

    assert [row.memoryId for row in await _archive()] == [doomed_id]
    assert await _live() == {"protected"}


async def test_a_failing_archive_write_deletes_nothing(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    await _seed(*(_turn(f"old-{n}") for n in range(3)), _turn("new", days_ago=0))
    ids = [row.id for row in await _all_live()]
    async with get_memory_sessionmaker()() as session:
        for memory_id in ids:
            session.add(MemoryConcept(memoryId=memory_id, userId="a", concept="c"))
            session.add(SessionMemoryChunk(memoryId=memory_id, chunkIndex=0, text="t", userId="a"))
            session.add(MemoryEntityMention(entityId=memory_id, memoryId=memory_id, userId="a"))
        await session.commit()

    def explode(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("archive write failed")

    monkeypatch.setattr(session_memory, "_archive_row", explode)

    with pytest.raises(RuntimeError, match="archive write failed"):
        await _delete_old(archive=True)

    assert await _live() == {"old-0", "old-1", "old-2", "new"}
    assert await _archive() == []
    for model in (MemoryConcept, SessionMemoryChunk, MemoryEntityMention):
        async with get_memory_sessionmaker()() as session:
            assert await session.scalar(select(func.count()).select_from(model)) == 4


async def test_a_failing_archive_insert_after_a_chunk_leaves_no_partial_archive(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    await _seed(*(_turn(f"old-{n}") for n in range(5)))
    monkeypatch.setattr(session_memory, "_ARCHIVE_INSERT_CHUNK", 2)
    real = session_memory._archive_row
    calls = 0

    def fail_on_the_fourth(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError("late failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(session_memory, "_archive_row", fail_on_the_fourth)

    with pytest.raises(RuntimeError, match="late failure"):
        await _delete_old(archive=True)

    assert len(await _live()) == 5
    assert await _archive() == []


async def test_a_sweep_stops_with_the_error_and_commits_nothing_when_the_archive_fails(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    await _seed(_turn("old"))
    monkeypatch.setattr(session_memory, "_archive_row", lambda *a, **k: 1 / 0)

    async def batch(session: Any) -> int:
        return await session_memory.delete_old(
            session, _stamp(5), limit=10, grace_cutoff_iso=_stamp(5), archive=True
        )

    budget = enrichment._SweepBudget(5 * enrichment._SWEEP_BATCH, float("inf"))
    with pytest.raises(ZeroDivisionError):
        await enrichment._drain_batches(get_memory_sessionmaker(), budget, batch)

    assert await _live() == {"old"}
    assert await _archive() == []


async def test_a_batch_larger_than_one_insert_chunk_archives_every_row_once(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    monkeypatch.setattr(session_memory, "_ARCHIVE_INSERT_CHUNK", 3)
    await _seed(*(_turn(f"old-{n}") for n in range(8)), _turn("new", days_ago=0))

    assert await _delete_old(archive=True) == 8

    assert sorted(_text(row) for row in await _archive()) == sorted(f"old-{n}" for n in range(8))
    assert await _live() == {"new"}


async def test_the_limit_bounds_the_archive_as_it_bounds_the_delete(db_engine) -> None:
    await _principal("a", opted_in=True)
    await _seed(*(_turn(f"old-{n}") for n in range(5)))

    assert await _delete_old(archive=True, limit=2) == 2

    assert len(await _archive()) == 2 and len(await _live()) == 3


async def test_the_children_of_an_archived_memory_are_deleted(db_engine) -> None:
    await _principal("a", opted_in=True)
    (memory_id,) = await _seed(_turn("old"))
    async with get_memory_sessionmaker()() as session:
        session.add(MemoryConcept(memoryId=memory_id, userId="a", concept="c"))
        session.add(SessionMemoryChunk(memoryId=memory_id, chunkIndex=0, text="t", userId="a"))
        session.add(MemoryEntityMention(entityId=1, memoryId=memory_id, userId="a"))
        await session.commit()

    assert await _delete_old(archive=True) == 1

    for model in (MemoryConcept, SessionMemoryChunk, MemoryEntityMention):
        async with get_memory_sessionmaker()() as session:
            assert await session.scalar(select(func.count()).select_from(model)) == 0


async def test_a_reused_live_id_archives_beside_the_earlier_archive_row(db_engine) -> None:
    await _principal("a", opted_in=True)
    (first,) = await _seed(_turn("first"))
    assert await _delete_old(archive=True) == 1
    await _seed(_turn("second", id=first))

    assert await _delete_old(archive=True) == 1

    assert sorted(_text(row) for row in await _archive()) == ["first", "second"]


async def test_derived_rows_are_never_archived(db_engine) -> None:
    await _principal("a", opted_in=True)
    await _seed(_turn("digest", role="summary"), _turn("fact", tier="semantic"))

    assert await _delete_old(archive=True) == 0

    assert await _archive() == []


async def _all_live() -> list[SessionMemory]:
    async with get_memory_sessionmaker()() as session:
        return list(await session.scalars(select(SessionMemory).order_by(SessionMemory.id)))
