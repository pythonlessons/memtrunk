"""The doc-hash lookup reads only the requested paths, and the doc sync asks for the content paths."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import event, select
from sqlalchemy.dialects import postgresql

from memtrunk_memory.ingestion import doc_sync
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.repositories.session_memory import (
    delete_knowledge_path,
    get_knowledge_doc_hashes,
    insert_memories,
)
from memtrunk_memory.shared.capture import DocSyncRow
from memtrunk_memory.shared.models import MemoryEntityMention, SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker


def _row(*, user_id: str, project: str | None, tier: str, doc_path: str, doc_hash: str) -> dict:
    return {
        "userId": user_id,
        "project": project,
        "sessionId": f"doc:{doc_path}",
        "ts": "2026-01-01T00:00:00.000Z",
        "role": "doc",
        "content": f"[{doc_path}] body",
        "enrichedAt": "2026-01-01T00:00:00.000Z",
        "tier": tier,
        "docPath": doc_path,
        "docHash": doc_hash,
    }


async def _store(session, *rows: dict) -> None:
    await insert_memories(session, list(rows))
    await session.commit()


def _knowledge(user_id: str, project: str | None, path: str, doc_hash: str) -> dict:
    return _row(
        user_id=user_id, project=project, tier="knowledge", doc_path=path, doc_hash=doc_hash
    )


async def test_hash_map_returns_only_requested_paths_of_own_user_project_and_tier(db_session):
    await _store(
        db_session,
        _knowledge("u1", None, "in.md", "h-in"),
        _knowledge("u1", None, "outside.md", "h-out"),
        _knowledge("u1", "proj-x", "in.md", "h-x"),
        _knowledge("u2", None, "in.md", "h-u2"),
        _row(user_id="u1", project=None, tier="semantic", doc_path="in.md", doc_hash="h-sem"),
    )
    sm = get_memory_sessionmaker()
    hashes = await get_knowledge_doc_hashes(
        sm, user_id="u1", project=None, doc_paths=["in.md", "missing.md"]
    )
    assert hashes == {"in.md": "h-in"}
    hashes = await get_knowledge_doc_hashes(
        sm, user_id="u1", project="proj-x", doc_paths=["in.md", "outside.md"]
    )
    assert hashes == {"in.md": "h-x"}


async def test_hash_map_without_paths_returns_every_document_of_the_user_project(db_session):
    await _store(
        db_session,
        _knowledge("u1", None, "a.md", "h-a"),
        _knowledge("u1", None, "b.md", "h-b"),
        _knowledge("u1", "proj-x", "c.md", "h-c"),
        _knowledge("u2", None, "d.md", "h-d"),
        _row(user_id="u1", project=None, tier="semantic", doc_path="e.md", doc_hash="h-e"),
    )
    sm = get_memory_sessionmaker()
    assert await get_knowledge_doc_hashes(sm, user_id="u1", project=None) == {
        "a.md": "h-a",
        "b.md": "h-b",
    }
    assert await get_knowledge_doc_hashes(sm, user_id="u1", project="proj-x") == {"c.md": "h-c"}


async def test_hash_map_empty_paths_runs_no_query():
    def forbidden_sessionmaker():
        raise AssertionError("an empty path list must not open a session")

    hashes = await get_knowledge_doc_hashes(
        forbidden_sessionmaker, user_id="u1", project=None, doc_paths=[]
    )
    assert hashes == {}


def test_the_chunk_size_is_500():
    assert session_memory._DOC_PATH_CHUNK == 500


async def test_hash_map_binds_paths_in_chunks(db_session, monkeypatch):
    monkeypatch.setattr(session_memory, "_DOC_PATH_CHUNK", 2)
    paths = [f"doc-{n}.md" for n in range(5)]
    await _store(db_session, *(_knowledge("u1", None, path, f"h-{path}") for path in paths))
    statements: list[str] = []
    engine = get_memory_sessionmaker().kw["bind"].sync_engine

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        hashes = await get_knowledge_doc_hashes(
            get_memory_sessionmaker(), user_id="u1", project=None, doc_paths=[*paths, "absent.md"]
        )
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert hashes == {path: f"h-{path}" for path in paths}
    assert len(statements) == 3


async def test_deleting_a_knowledge_path_removes_the_entity_mentions_of_its_rows(db_session):
    await _store(
        db_session,
        _knowledge("u1", None, "gone.md", "h-1"),
        _knowledge("u1", None, "kept.md", "h-2"),
    )
    ids = dict((await db_session.execute(select(SessionMemory.docPath, SessionMemory.id))).all())
    db_session.add_all(
        [
            MemoryEntityMention(entityId=1, memoryId=ids["gone.md"], userId="u1"),
            MemoryEntityMention(entityId=1, memoryId=ids["kept.md"], userId="u1"),
        ]
    )
    await db_session.commit()
    deleted = await delete_knowledge_path(
        db_session, doc_path="gone.md", user_id="u1", project=None
    )
    await db_session.commit()
    assert deleted == 1
    assert set(await db_session.scalars(select(MemoryEntityMention.memoryId))) == {ids["kept.md"]}


@pytest.mark.parametrize("project", [None, "proj-x"])
async def test_doc_hash_and_delete_statements_avoid_is_not_distinct_from(project):
    executed: list[Any] = []

    class Result:
        rowcount = 0

        def all(self) -> list[Any]:
            return []

    class RecordingSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get_bind(self) -> Any:
            return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

        async def execute(self, stmt):
            executed.append(stmt)
            return Result()

        async def scalars(self, stmt):
            executed.append(stmt)
            return [1]

        async def scalar(self, stmt):
            executed.append(stmt)
            return None

    await get_knowledge_doc_hashes(
        RecordingSession, user_id="u1", project=project, doc_paths=["doc.md"]
    )
    await delete_knowledge_path(
        RecordingSession(), doc_path="doc.md", user_id="u1", project=project
    )
    # The hash read, the row delete, its three child deletes, the plan setting and the look for a
    # relation.
    assert len(executed) == 7
    expected = "project IS NULL" if project is None else "session_memory.project = "
    statements = [str(stmt.compile(dialect=postgresql.dialect())) for stmt in executed]
    for sql in statements:
        assert "IS NOT DISTINCT FROM" not in sql
        if "session_memory" in sql and "project" in sql:
            assert expected in sql
    # The read and the row delete are scoped to the project. The child deletes go by row id.
    assert [expected in sql for sql in statements] == [True, True] + [False] * 5


def _doc(path: str, *, project: str | None = "/w/proj", kind: str = "content") -> DocSyncRow:
    content = kind == "content"
    return DocSyncRow(
        user_id="u1",
        project=project,
        doc_path=path,
        kind=kind,
        content="# Title\nbody text" if content else None,
        doc_hash=f"hash-{path}" if content else None,
        source_session="s1",
        ts="2026-01-01T00:00:00.000Z",
    )


async def test_sync_looks_up_hashes_only_for_content_paths_of_each_scope(db_engine, monkeypatch):
    spy = AsyncMock(wraps=doc_sync.get_knowledge_doc_hashes)
    monkeypatch.setattr(doc_sync, "get_knowledge_doc_hashes", spy)
    result = await doc_sync.sync_doc_rows(
        [
            _doc("docs/a.md"),
            _doc("docs/b.md"),
            _doc("docs/gone.md", kind="invalidate"),
            _doc("docs/only-invalidate.md", project=None, kind="invalidate"),
        ]
    )
    assert result is not None
    assert (result.applied, result.unchanged, result.failed) == (4, 0, 0)
    looked_up = {
        (call.kwargs["project"], tuple(sorted(call.kwargs["doc_paths"])))
        for call in spy.await_args_list
    }
    assert looked_up == {("/w/proj", ("docs/a.md", "docs/b.md")), (None, ())}


async def test_sync_skips_a_document_whose_stored_hash_matches(db_engine):
    row = _doc("docs/a.md")
    first = await doc_sync.sync_doc_rows([row])
    second = await doc_sync.sync_doc_rows([row])
    assert first is not None and (first.applied, first.unchanged) == (1, 0)
    assert second is not None and (second.applied, second.unchanged) == (0, 1)
    async with get_memory_sessionmaker()() as session:
        assert set(await session.scalars(select(SessionMemory.docPath))) == {"docs/a.md"}


async def test_sync_deletes_a_document_on_invalidate(db_engine):
    await doc_sync.sync_doc_rows([_doc("docs/a.md"), _doc("docs/b.md")])
    result = await doc_sync.sync_doc_rows([_doc("docs/a.md", kind="invalidate")])
    assert result is not None and (result.applied, result.unchanged) == (1, 0)
    async with get_memory_sessionmaker()() as session:
        assert set(await session.scalars(select(SessionMemory.docPath))) == {"docs/b.md"}
