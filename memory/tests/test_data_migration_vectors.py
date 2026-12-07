"""The SQLite data copy checks vectors that are float32 BLOBs, JSON text, or one of each."""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy import create_engine

from memtrunk_memory.shared.data_migration import (
    MigrationMismatch,
    MigrationRefused,
    apply,
    canonical_vector,
    verify,
)
from memtrunk_memory.shared.models import MemoryBase
from memtrunk_memory.shared.platform.migrations import convert_sqlite_vectors
from memtrunk_memory.shared.vector_codec import pack_vector
from tests.settings_support import reset_settings_caches
from tests.vector_scan_support import MODEL, random_vector

_HEAD = "gateway-head"
_MEMORY = (
    "INSERT INTO session_memory (sessionContentId, userId, sessionId, ts, role, content, "
    "embedding, \"embeddingModel\", \"enrichedAt\") VALUES (?, 'alice', 's', "
    "'2026-08-06T00:00:00.000Z', 'user', 'c', ?, ?, '2026-08-06T00:00:00.000Z')"
)
_CHUNK = (
    'INSERT INTO session_memory_chunk ("memoryId", "chunkIndex", text, embedding, '
    "\"embeddingModel\", \"userId\") VALUES (?, ?, 't', ?, ?, 'alice')"
)


def _database(path: Path, *, version: str | None = None) -> str:
    engine = create_engine(f"sqlite:///{path}")
    MemoryBase.metadata.create_all(engine)
    engine.dispose()
    if version is not None:
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE alembic_version (version_num TEXT NOT NULL)")
            conn.execute("INSERT INTO alembic_version VALUES (?)", (version,))
    return f"sqlite+aiosqlite:///{path}"


@pytest.fixture
def source(tmp_path: Path) -> tuple[str, Path]:
    file = tmp_path / "source.db"
    return _database(file, version=_HEAD), file


@pytest.fixture
def target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path]:
    file = tmp_path / "target.db"
    url = _database(file)
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    return url, file


def _fill(file: Path, stored: list) -> None:
    with closing(sqlite3.connect(file)) as conn, conn:
        for i, value in enumerate(stored, 1):
            conn.execute(_MEMORY, (i, value, MODEL))
        conn.execute(_CHUNK, (1, 0, stored[0], MODEL))


def _vectors(count: int = 6) -> list[list[float]]:
    rng = random.Random(40)
    return [random_vector(rng, scale=rng.choice([0.5, 2.0, 30.0])) for _ in range(count)]


async def _copy(source_url: str, target_url: str) -> None:
    await apply(source_url, target_url, source_head=_HEAD, command_version="test")


async def test_blobs_on_both_sides_copy_and_verify(source, target):
    _fill(source[1], [pack_vector(v) for v in _vectors()])
    await _copy(source[0], target[0])
    assert (await verify(source[0], target[0], source_head=_HEAD))["session_memory"].count == 6


async def test_json_source_and_json_target_copy_and_verify(source, target):
    _fill(source[1], [json.dumps(v) for v in _vectors()])
    await _copy(source[0], target[0])
    await verify(source[0], target[0], source_head=_HEAD)


async def test_a_json_source_checks_against_a_target_that_db_upgrade_converted(source, target):
    _fill(source[1], [json.dumps(v) for v in _vectors()])
    await _copy(source[0], target[0])
    assert convert_sqlite_vectors() == {"session_memory": 6, "session_memory_chunk": 1}
    with closing(sqlite3.connect(target[1])) as conn:
        kinds = {r[0] for r in conn.execute("SELECT typeof(embedding) FROM session_memory")}
    assert kinds == {"blob"}
    await verify(source[0], target[0], source_head=_HEAD)


async def test_a_json_source_checks_against_a_blob_target_that_the_type_wrote(source, target):
    vectors = _vectors()
    _fill(source[1], [json.dumps(v) for v in vectors])
    _fill(target[1], [pack_vector(v) for v in vectors])
    await verify(source[0], target[0], source_head=_HEAD)


async def test_a_vector_that_differs_is_a_mismatch_in_every_format_pair(source, target):
    vectors = _vectors()
    other = [v[:] for v in vectors]
    other[2][5] += 0.5
    for source_form, target_form in (
        (pack_vector, pack_vector),
        (json.dumps, pack_vector),
        (json.dumps, json.dumps),
        (pack_vector, json.dumps),
    ):
        _wipe(source[1], target[1])
        _fill(source[1], [source_form(v) for v in vectors])
        _fill(target[1], [target_form(v) for v in other])
        with pytest.raises(MigrationMismatch, match="session_memory: source 6 rows"):
            await verify(source[0], target[0], source_head=_HEAD)


def _wipe(*files: Path) -> None:
    for file in files:
        with closing(sqlite3.connect(file)) as conn, conn:
            conn.execute("DELETE FROM session_memory")
            conn.execute("DELETE FROM session_memory_chunk")


@pytest.mark.parametrize(
    "stored",
    [
        "not json",
        '[1, 2, "x"]',
        "[true, false]",
        '{"a": 1}',
        b"\x00\x01\x02",
        7,
        "[1" + "0" * 400 + "]",
        "[" * 200_000,
    ],
    ids=[
        "text",
        "strings",
        "booleans",
        "object",
        "short-blob",
        "integer",
        "huge-integer",
        "deep-nesting",
    ],
)
async def test_a_value_that_is_no_vector_is_an_error_naming_the_row(source, target, stored):
    _fill(source[1], [pack_vector(v) for v in _vectors(2)])
    _fill(target[1], [pack_vector(v) for v in _vectors(2)])
    with closing(sqlite3.connect(source[1])) as conn, conn:
        conn.execute("UPDATE session_memory SET embedding = ? WHERE id = 2", (stored,))
    with pytest.raises(MigrationRefused, match=r"session_memory embedding cannot be checked.*id=2"):
        await verify(source[0], target[0], source_head=_HEAD)


async def test_the_same_undecodable_value_on_both_sides_is_still_an_error(source, target):
    for file in (source[1], target[1]):
        _fill(file, [pack_vector(v) for v in _vectors(2)])
        with closing(sqlite3.connect(file)) as conn, conn:
            conn.execute("UPDATE session_memory SET embedding = 'broken' WHERE id = 1")
    with pytest.raises(MigrationRefused, match="cannot be checked"):
        await verify(source[0], target[0], source_head=_HEAD)


def test_the_canonical_form_is_one_value_for_json_and_for_the_blob_that_the_type_writes():
    vector = _vectors(1)[0]
    assert canonical_vector(json.dumps(vector)) == canonical_vector(pack_vector(vector))
    assert canonical_vector(json.dumps(vector)) != canonical_vector(json.dumps([*vector[:-1], 9.0]))
    assert canonical_vector(None) is None
