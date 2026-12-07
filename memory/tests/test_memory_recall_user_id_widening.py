"""Parity + capability tests for the user_id: str | list[str] widening (memory
project-sharing plumbing) across memory/repositories/session_memory.py's
ownership helpers and memory/retrieval/recall.py's recall().

Every existing (scalar) caller must see byte-identical behavior -- that is the
load-bearing acceptance criterion these parity tests prove, mirroring the
project= str | list[str] | None widening already covered in this
same file. The union (list) semantics are the capability that the project-sharing
pool in memory/injection/recall_injection.py uses.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import select, text

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.repositories.session_memory import (
    _ownership_clause,
    _ownership_clause_params,
    _ownership_orm,
    dense_search,
    fetch_memories,
    insert_memories,
    lexical_search,
)
from memtrunk_memory.clients.embedder_client import get_embedder, reset_models_for_testing
from memtrunk_memory.retrieval.recall import recall

# Dense search filters on whatever model stamped the row -- these tests
# insert + search under one arbitrary model literal (stamped == searched is all
# the SQLite dense path needs).
_MODEL = "fake"


@pytest.fixture(autouse=True)
def _isolate_memory_module_state(monkeypatch):
    """Force provider=fake for embedder/reranker (never touch real fastembed) and
    reset the lazy singletons before and after every test in this module --
    mirrors the same-named fixture in the other recall tests."""
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    yield
    reset_models_for_testing()
    reset_settings_caches()


def _mem_row(
    *,
    session_content_id: int,
    ts: str,
    user_id: str = "alice",
    content: str = "hello world",
    embedding: list[float] | None = None,
) -> dict[str, Any]:
    return {
        "sessionContentId": session_content_id,
        "userId": user_id,
        "sessionId": f"s{session_content_id}",
        "ts": ts,
        "role": "user",
        "content": content,
        "embedding": embedding,
        "importance": None,
        "concepts": None,
        "enrichedAt": "2026-08-06T00:00:00.000Z",
    }


# --- _ownership_clause / _ownership_clause_params (the raw-SQL builder pair) -----


def test_ownership_clause_scalar_renders_equality():
    assert _ownership_clause("alice") == '"userId" = :user_id'
    assert _ownership_clause_params("alice") == {"user_id": "alice"}


def test_ownership_clause_list_renders_in_list_with_indexed_placeholders():
    assert _ownership_clause(["alice", "bob"]) == '"userId" IN (:user_id_0, :user_id_1)'
    assert _ownership_clause_params(["alice", "bob"]) == {
        "user_id_0": "alice",
        "user_id_1": "bob",
    }


def test_ownership_clause_alias_prefixes_column_in_both_branches():
    assert _ownership_clause("alice", alias="sm.") == 'sm."userId" = :user_id'
    assert (
        _ownership_clause(["alice", "bob"], alias="sm.")
        == 'sm."userId" IN (:user_id_0, :user_id_1)'
    )


# --- empty-list ownership scope fails CLOSED, identically on both branches -------
#
# The bug this guards: _ownership_clause([]) used to render the syntactically
# invalid "userId" IN () while _ownership_orm([])'s SQLAlchemy in_([]) already
# degenerated safely to zero rows -- the same logical predicate behaving
# differently (crash vs. correctly-empty) on its two dialect branches. A later
# share-scope resolver that produces [] on a bug must degrade to "no rows",
# never a SQL error and never an accidental full-table match.


def test_ownership_clause_empty_list_renders_a_guaranteed_false_predicate():
    assert _ownership_clause([]) == "1 = 0"
    assert _ownership_clause_params([]) == {}


async def test_ownership_clause_empty_list_matches_zero_rows_against_a_real_table(db_session):
    """Executes the RENDERED predicate against a real, non-empty table -- proves it
    is valid SQL (no "IN ()" syntax error) and matches nothing, even though a
    row owned by someone else exists right there to (wrongly) match against."""
    await insert_memories(
        db_session,
        [_mem_row(session_content_id=1, ts="2026-08-06T00:00:00.000Z", user_id="alice")],
    )
    await db_session.commit()

    result = await db_session.execute(
        text(f"SELECT id FROM session_memory WHERE {_ownership_clause([])}")  # noqa: S608
    )

    assert result.all() == []


async def test_ownership_orm_empty_list_matches_zero_rows_against_a_real_table(db_session):
    """ORM twin of the test above -- SQLAlchemy's in_([]) degenerate-false behavior,
    proven against real data rather than assumed."""
    await insert_memories(
        db_session,
        [_mem_row(session_content_id=1, ts="2026-08-06T00:00:00.000Z", user_id="alice")],
    )
    await db_session.commit()

    rows = (await db_session.execute(select(SessionMemory.id).where(_ownership_orm([])))).all()

    assert rows == []


# --- parity: scalar str vs singleton list must be byte-identical -----------------


async def test_lexical_search_scalar_and_singleton_list_are_byte_identical(db_session):
    ids = await insert_memories(
        db_session,
        [
            _mem_row(
                session_content_id=1,
                ts="2026-08-06T00:00:00.000Z",
                content="the proxy talks to postgres for storage",
            ),
            _mem_row(
                session_content_id=2,
                ts="2026-08-06T00:00:01.000Z",
                user_id="bob",
                content="postgres also mentioned here for another user",
            ),
        ],
    )
    await db_session.commit()
    own_id, _foreign_id = ids

    scalar_result = await lexical_search(
        get_memory_sessionmaker(), user_id="alice", query="postgres storage"
    )
    list_result = await lexical_search(
        get_memory_sessionmaker(), user_id=["alice"], query="postgres storage"
    )

    assert scalar_result == list_result
    assert [mid for mid, _score in scalar_result] == [own_id]


async def test_dense_search_scalar_and_singleton_list_are_byte_identical(db_session):
    ids = await insert_memories(
        db_session,
        [
            _mem_row(session_content_id=1, ts="2026-08-06T00:00:00.000Z", embedding=[1.0, 0.0, 0.0]),
            _mem_row(
                session_content_id=2,
                ts="2026-08-06T00:00:01.000Z",
                user_id="bob",
                embedding=[1.0, 0.0, 0.0],
            ),
        ],
        current_model=_MODEL,
    )
    await db_session.commit()
    own_id, _foreign_id = ids

    scalar_result = await dense_search(
        get_memory_sessionmaker(),
        user_id="alice",
        query_vector=[1.0, 0.0, 0.0],
        embedding_model=_MODEL,
        limit=10,
    )
    list_result = await dense_search(
        get_memory_sessionmaker(),
        user_id=["alice"],
        query_vector=[1.0, 0.0, 0.0],
        embedding_model=_MODEL,
        limit=10,
    )

    assert scalar_result == list_result
    assert [mid for mid, _score in scalar_result] == [own_id]


async def test_fetch_memories_scalar_and_singleton_list_are_byte_identical(db_session):
    ids = await insert_memories(
        db_session,
        [
            _mem_row(session_content_id=1, ts="2026-08-06T00:00:00.000Z"),
            _mem_row(session_content_id=2, ts="2026-08-06T00:00:01.000Z", user_id="bob"),
        ],
    )
    await db_session.commit()
    own_id, _foreign_id = ids

    scalar_result = await fetch_memories(get_memory_sessionmaker(), memory_ids=ids, user_id="alice")
    list_result = await fetch_memories(get_memory_sessionmaker(), memory_ids=ids, user_id=["alice"])

    assert scalar_result == list_result
    assert list(scalar_result.keys()) == [own_id]


# --- new capability: a genuine multi-id list unions across owners ----------------


async def test_lexical_search_multi_id_list_matches_either_owner_excludes_third(db_session):
    ids = await insert_memories(
        db_session,
        [
            _mem_row(
                session_content_id=1,
                ts="2026-08-06T00:00:00.000Z",
                user_id="alice",
                content="postgres storage tunnel",
            ),
            _mem_row(
                session_content_id=2,
                ts="2026-08-06T00:00:01.000Z",
                user_id="bob",
                content="postgres storage tunnel",
            ),
            _mem_row(
                session_content_id=3,
                ts="2026-08-06T00:00:02.000Z",
                user_id="carol",
                content="postgres storage tunnel",
            ),
        ],
    )
    await db_session.commit()
    alice_id, bob_id, carol_id = ids

    results = await lexical_search(
        get_memory_sessionmaker(), user_id=["alice", "bob"], query="postgres storage"
    )
    result_ids = {mid for mid, _score in results}

    assert alice_id in result_ids
    assert bob_id in result_ids
    assert carol_id not in result_ids


async def test_dense_search_multi_id_list_matches_either_owner_excludes_third(db_session):
    ids = await insert_memories(
        db_session,
        [
            _mem_row(
                session_content_id=1,
                ts="2026-08-06T00:00:00.000Z",
                user_id="alice",
                embedding=[1.0, 0.0, 0.0],
            ),
            _mem_row(
                session_content_id=2,
                ts="2026-08-06T00:00:01.000Z",
                user_id="bob",
                embedding=[1.0, 0.0, 0.0],
            ),
            _mem_row(
                session_content_id=3,
                ts="2026-08-06T00:00:02.000Z",
                user_id="carol",
                embedding=[1.0, 0.0, 0.0],
            ),
        ],
        current_model=_MODEL,
    )
    await db_session.commit()
    alice_id, bob_id, carol_id = ids

    results = await dense_search(
        get_memory_sessionmaker(),
        user_id=["alice", "bob"],
        query_vector=[1.0, 0.0, 0.0],
        embedding_model=_MODEL,
        limit=10,
    )
    result_ids = {mid for mid, _score in results}

    assert alice_id in result_ids
    assert bob_id in result_ids
    assert carol_id not in result_ids


# --- recall() end-to-end: the widened signature actually pools through -----------


async def test_recall_accepts_user_id_list_and_pools_rows_from_every_scoped_owner(db_session):
    """memory project-sharing plumbing: recall()'s user_id= accepts a list
    and recalls rows from ANY id in it, while a user outside the list stays
    isolated -- the same shape as project='s own list widening,
    on the ownership axis instead of the project axis. The project-sharing pool is the
    real caller."""
    embedder = get_embedder()
    rows = []
    for i, owner in enumerate(("alice", "bob", "carol"), start=1):
        row = _mem_row(
            session_content_id=i,
            ts=f"2026-08-0{i}T00:00:00.000Z",
            user_id=owner,
            content="deploy tunnel",
        )
        row["embedding"] = embedder.embed_documents([row["content"]])[0]
        rows.append(row)
    assigned = await insert_memories(db_session, rows)
    await db_session.commit()

    pooled = await recall(get_memory_sessionmaker(), user_id=["alice", "bob"], query="deploy tunnel")
    ids = {r["id"] for r in pooled}

    assert assigned[0] in ids and assigned[1] in ids  # alice + bob pooled
    assert assigned[2] not in ids  # carol stays isolated out


async def test_recall_scalar_user_id_still_returns_only_that_owners_rows(db_session):
    """Regression guard alongside the pooled test above: an unchanged scalar
    caller must still see exactly its own rows, never a pooled result."""
    embedder = get_embedder()
    rows = []
    for i, owner in enumerate(("alice", "bob"), start=1):
        row = _mem_row(
            session_content_id=i,
            ts=f"2026-08-0{i}T00:00:00.000Z",
            user_id=owner,
            content="deploy tunnel",
        )
        row["embedding"] = embedder.embed_documents([row["content"]])[0]
        rows.append(row)
    assigned = await insert_memories(db_session, rows)
    await db_session.commit()

    own_only = await recall(get_memory_sessionmaker(), user_id="alice", query="deploy tunnel")
    ids = {r["id"] for r in own_only}

    assert assigned[0] in ids
    assert assigned[1] not in ids
