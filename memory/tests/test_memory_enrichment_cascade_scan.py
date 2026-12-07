"""The inject-cascade pair scan reads only what the selection can reach, and it fails closed.

The enrichment worker excludes the projects that the inject cascade resolves OFF. It finds them
by a scan of the unenriched backlog. The scan reads only the owners of an explicit OFF key and
only turns above the content floor. A scan that fails never drops the exclusions.
"""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import pytest
from sqlalchemy import event
from sqlalchemy.dialects import postgresql, sqlite

from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.repositories.session_memory import (
    _content_floor,
    get_unenriched_project_pairs,
)
from memtrunk_memory.shared.models import MemoryPrincipalProject
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.capture_support import insert_capture_turns

_FLOOR = 20


def _turn(user: str, project: str, content: str, *, n: int = 0) -> dict[str, Any]:
    return {
        "ts": f"2026-08-18T00:00:{n:02d}.000Z",
        "userId": user,
        "sessionId": "s1",
        "project": project,
        "role": "assistant",
        "content": content,
    }


async def _seed_turns(*rows: dict[str, Any]) -> None:
    async with get_memory_sessionmaker()() as session:
        await insert_capture_turns(session, list(rows))
        await session.commit()


async def _seed_off(user: str, project: str) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add(MemoryPrincipalProject(userId=user, project=project, injectDisabled=True))
        await session.commit()


@asynccontextmanager
async def _captured_sql(engine: Any) -> AsyncIterator[list[str]]:
    seen: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        seen.append(re.sub(r"\s+", " ", statement))

    event.listen(engine.sync_engine, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", record)


@pytest.fixture(autouse=True)
def _enrichment_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(enrichment, "effective_min_content_chars", lambda: _FLOOR)
    monkeypatch.setattr(enrichment, "_enrich_selection_stall_ticks", 0)
    monkeypatch.setattr(enrichment, "_enrich_selection_last_error", None)


@pytest.mark.parametrize(
    ("content", "kept"),
    [
        ("x" * 19, False),
        ("x" * 20, True),
        ("é" * 19, False),
        ("é" * 20, True),
        ("\U0001f600" * 19, False),
        ("\U0001f600" * 20, True),
        ("", False),
    ],
)
async def test_the_pair_scan_applies_the_content_floor_by_characters(
    db_engine, content: str, kept: bool
) -> None:
    await _seed_turns(_turn("u1", "/p", content))
    pairs = await get_unenriched_project_pairs(get_memory_sessionmaker(), min_content_chars=_FLOOR)
    assert pairs == ([("u1", "/p")] if kept else [])


async def test_a_floor_of_zero_keeps_every_turn_in_the_pair_scan(db_engine) -> None:
    await _seed_turns(_turn("u1", "/p", "hi"), _turn("u1", "/q", "a long enough turn, really"))
    pairs = await get_unenriched_project_pairs(get_memory_sessionmaker())
    assert sorted(pairs) == [("u1", "/p"), ("u1", "/q")]


async def test_the_pair_scan_reads_only_the_owners_it_is_given(db_engine) -> None:
    long = "a long enough turn, really"
    await _seed_turns(_turn("u1", "/p", long), _turn("u2", "/p", long), _turn("u3", "/q", long))
    sm = get_memory_sessionmaker()
    assert sorted(await get_unenriched_project_pairs(sm, user_ids={"u1", "u3"})) == [
        ("u1", "/p"),
        ("u3", "/q"),
    ]
    assert await get_unenriched_project_pairs(sm, user_ids={"u2"}) == [("u2", "/p")]


async def test_an_empty_owner_set_runs_no_query(db_engine) -> None:
    async with _captured_sql(db_engine) as statements:
        assert await get_unenriched_project_pairs(get_memory_sessionmaker(), user_ids=set()) == []
    assert statements == []


async def test_the_cascade_excludes_a_descendant_of_an_off_root_above_the_floor(db_engine) -> None:
    long = "a long enough turn, really"
    await _seed_off("u1", "/root")
    await _seed_turns(
        _turn("u1", "/root/sub", long),
        _turn("u1", "/root/short", "too short"),
        _turn("u1", "/other", long),
        _turn("u2", "/root/sub", long),
    )
    pairs = await enrichment._cascade_disabled_pairs(
        get_memory_sessionmaker(), min_content_chars=_FLOOR
    )
    assert pairs == {("u1", "/root/sub")}


async def test_the_cascade_scan_reads_only_the_owners_of_an_off_key(db_engine) -> None:
    long = "a long enough turn, really"
    await _seed_off("u1", "/root")
    await _seed_turns(_turn("u1", "/root/sub", long), _turn("u2", "/root/sub", long))
    async with _captured_sql(db_engine) as statements:
        await enrichment._cascade_disabled_pairs(get_memory_sessionmaker())
    scans = [sql for sql in statements if "FROM memory_capture_turn" in sql]
    assert len(scans) == 1
    assert 'memory_capture_turn."userId" IN (?)' in scans[0]


async def test_the_cascade_runs_no_backlog_scan_when_no_key_is_off(db_engine) -> None:
    await _seed_turns(_turn("u1", "/p", "a long enough turn, really"))
    async with get_memory_sessionmaker()() as session:
        session.add(MemoryPrincipalProject(userId="u1", project="/p", enabled=True))
        await session.commit()
    async with _captured_sql(db_engine) as statements:
        assert await enrichment._cascade_disabled_pairs(get_memory_sessionmaker()) == set()
    assert not [sql for sql in statements if "memory_capture_turn" in sql]


async def test_a_failed_scan_holds_enrichment_back_instead_of_dropping_the_exclusions(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed_off("u1", "/root")
    await _seed_turns(_turn("u1", "/root/sub", "a long enough turn, really"))

    async def boom(*args: Any, **kwargs: Any) -> list[tuple[str, str]]:
        raise RuntimeError("statement timeout")

    reads: list[str] = []

    async def spy(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        reads.append("read")
        return []

    monkeypatch.setattr(session_memory, "get_unenriched_project_pairs", boom)
    monkeypatch.setattr(session_memory, "get_unenriched", spy)
    monkeypatch.setattr(session_memory, "get_unenriched_for_sessions", spy)
    sm = get_memory_sessionmaker()
    with pytest.raises(RuntimeError):
        await enrichment._cascade_disabled_pairs(sm)
    assert await enrichment._select_batch_rows(sm, batch=10) is None
    assert reads == []
    assert enrichment._enrich_selection_stall_ticks == 1
    assert enrichment._enrich_selection_last_error == "RuntimeError"
    assert await enrichment.enrich_batch(sm) == 0


def test_the_content_floor_compiles_to_a_byte_length_test_on_each_dialect() -> None:
    floor = _content_floor(_FLOOR)
    pg = str(floor.compile(dialect=postgresql.dialect()))
    lite = str(floor.compile(dialect=sqlite.dialect()))
    assert "octet_length(memory_capture_turn.content) >=" in pg
    assert "ELSE length(memory_capture_turn.content) END" in pg
    assert "length(CAST(memory_capture_turn.content AS BLOB)) >=" in lite
    assert "octet_length" not in lite
