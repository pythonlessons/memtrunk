"""SQLite stores a vector as a float32 BLOB of unit length and reads both that and old JSON text."""

from __future__ import annotations

import json
import logging
import math
import random
import sqlite3
from array import array
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select, text

from memtrunk_memory.repositories.session_memory import (
    dense_search,
    fetch_embeddings_by_ids,
    insert_memories,
    replace_chunks,
)
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform import vector_type
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.vector_codec import (
    float32_view,
    pack_vector,
    unit_vector,
    unpack_vector,
)

_MODEL = "fake"
_DIM = 16


def _random_vector(rng: random.Random, dim: int = _DIM) -> list[float]:
    return [rng.uniform(-1.0, 1.0) for _ in range(dim)]


def _cosine(a: list[float], b: list[float]) -> float:
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norms if norms else 0.0


def _row(index: int, embedding: list[float] | None, *, user_id: str = "alice") -> dict[str, Any]:
    return {
        "sessionContentId": index,
        "userId": user_id,
        "sessionId": f"s{index}",
        "ts": "2026-08-06T00:00:00.000Z",
        "role": "user",
        "content": f"memory {index}",
        "embedding": embedding,
        "importance": None,
        "concepts": None,
        "enrichedAt": "2026-08-06T00:00:00.000Z",
    }


async def _typeof(session, table: str) -> list[tuple[int, str, int | None]]:
    rows = await session.execute(
        text(f"SELECT id, typeof(embedding), length(embedding) FROM {table} ORDER BY id")
    )
    return [tuple(row) for row in rows]


def test_a_packed_vector_has_unit_length_and_four_bytes_per_value():
    blob = pack_vector([3.0, 4.0, 0.0])
    assert len(blob) == 12
    assert list(float32_view(blob)) == pytest.approx([0.6, 0.8, 0.0], abs=1e-7)


def test_a_zero_vector_stays_zero_instead_of_turning_into_nan():
    assert unit_vector([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
    assert unpack_vector(pack_vector([0.0, 0.0])) == [0.0, 0.0]


def test_a_non_finite_vector_is_stored_as_given():
    assert unit_vector([math.inf, 1.0]) == [math.inf, 1.0]
    assert math.isnan(unit_vector([math.nan, 1.0])[0])


def test_a_vector_of_any_length_keeps_its_cosine_after_packing():
    rng = random.Random(7)
    a, b = _random_vector(rng, 384), [10.0 * x for x in _random_vector(rng, 384)]
    assert _cosine(unpack_vector(pack_vector(a)), unpack_vector(pack_vector(b))) == pytest.approx(
        _cosine(a, b), abs=1e-6
    )


def test_unpack_reads_old_json_text_unchanged_and_new_bytes():
    assert unpack_vector(json.dumps([0.25, -2.0, 3.0])) == [0.25, -2.0, 3.0]
    assert unpack_vector(memoryview(pack_vector([2.0, 0.0]))) == [1.0, 0.0]


def test_unpack_reads_the_little_endian_float32_layout():
    assert unpack_vector(array("f", [0.5, -0.25]).tobytes()) == [0.5, -0.25]


async def test_a_new_memory_stores_a_float32_blob(db_session):
    vector = _random_vector(random.Random(1))
    await insert_memories(db_session, [_row(1, vector), _row(2, None)], current_model=_MODEL)
    await db_session.commit()
    assert await _typeof(db_session, "session_memory") == [
        (1, "blob", 4 * _DIM),
        (2, "null", None),
    ]


async def test_a_new_chunk_stores_a_float32_blob(db_session):
    (memory_id,) = await insert_memories(db_session, [_row(1, None)])
    await replace_chunks(
        db_session,
        memory_id=memory_id,
        chunks=[(0, "first", _random_vector(random.Random(2))), (1, "second", [1.0] * _DIM)],
        embedding_model=_MODEL,
        user_id="alice",
        project=None,
    )
    await db_session.commit()
    assert [row[1:] for row in await _typeof(db_session, "session_memory_chunk")] == [
        ("blob", 4 * _DIM),
        ("blob", 4 * _DIM),
    ]


async def test_the_stored_blob_is_the_vector_at_unit_length(db_session):
    vector = [3.0, 4.0] + [0.0] * (_DIM - 2)
    (memory_id,) = await insert_memories(db_session, [_row(1, vector)], current_model=_MODEL)
    await db_session.commit()
    raw = (await db_session.execute(text("SELECT embedding FROM session_memory"))).scalar_one()
    assert list(float32_view(raw))[:3] == pytest.approx([0.6, 0.8, 0.0], abs=1e-7)
    stored = await fetch_embeddings_by_ids(
        get_memory_sessionmaker(), user_id="alice", ids=[memory_id], model=_MODEL
    )
    assert stored[memory_id][:2] == pytest.approx([0.6, 0.8], abs=1e-7)


async def test_a_json_text_row_and_a_blob_row_read_back_alike(db_session):
    vector = _random_vector(random.Random(3))
    first, second = await insert_memories(
        db_session, [_row(1, None), _row(2, vector)], current_model=_MODEL
    )
    await db_session.execute(
        text('UPDATE session_memory SET embedding = :json, "embeddingModel" = :m WHERE id = :id'),
        {"json": json.dumps(unit_vector(vector)), "m": _MODEL, "id": first},
    )
    await db_session.commit()
    assert [row[1] for row in await _typeof(db_session, "session_memory")] == ["text", "blob"]
    stored = await fetch_embeddings_by_ids(
        get_memory_sessionmaker(), user_id="alice", ids=[first, second], model=_MODEL
    )
    assert stored[first] == pytest.approx(stored[second], abs=1e-6)


async def test_a_table_of_mixed_formats_ranks_like_a_table_of_blobs(db_engine):
    rng = random.Random(4)
    vectors = [_random_vector(rng) for _ in range(40)]
    query = _random_vector(rng)
    sm = get_memory_sessionmaker()
    async with sm() as session:
        ids = await insert_memories(
            session, [_row(i, v) for i, v in enumerate(vectors, 1)], current_model=_MODEL
        )
        await session.commit()
    before = await dense_search(sm, user_id="alice", query_vector=query, embedding_model=_MODEL)
    async with sm() as session:
        for memory_id, vector in list(zip(ids, vectors, strict=True))[::2]:
            await session.execute(
                text("UPDATE session_memory SET embedding = :json WHERE id = :id"),
                {"json": json.dumps(vector), "id": memory_id},
            )
        await session.commit()
        kinds = {row[1] for row in await _typeof(session, "session_memory")}
    after = await dense_search(sm, user_id="alice", query_vector=query, embedding_model=_MODEL)
    assert kinds == {"text", "blob"}
    assert [i for i, _ in after] == [i for i, _ in before]
    assert [s for _, s in after] == pytest.approx([s for _, s in before], abs=1e-6)


def test_the_file_keeps_a_blob_in_a_text_affinity_column(tmp_path: Path):
    with closing(sqlite3.connect(tmp_path / "t.db")) as db:
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, embedding TEXT)")
        db.execute("INSERT INTO t(embedding) VALUES (?)", (pack_vector([1.0, 2.0]),))
        db.execute("INSERT INTO t(embedding) VALUES (?)", ("[1.0, 2.0]",))
        assert [r[0] for r in db.execute("SELECT typeof(embedding) FROM t ORDER BY id")] == [
            "blob",
            "text",
        ]


@pytest.mark.parametrize(
    "damaged",
    [
        b"\x00" * (4 * _DIM + 1),
        b"\x00" * (4 * _DIM + 3),
        b"\x01\x02\x03",
        "not json",
        "5",
        "[" * 200_000,
    ],
    ids=["one-byte-over", "three-bytes-over", "three-bytes", "text", "json-number", "deep-nesting"],
)
async def test_a_damaged_value_reads_as_null_and_warns_once(db_session, damaged, caplog):
    ids = await insert_memories(
        db_session,
        [_row(i, _random_vector(random.Random(i))) for i in range(1, 4)],
        current_model=_MODEL,
    )
    await db_session.commit()
    for memory_id in ids[:2]:
        await db_session.execute(
            text("UPDATE session_memory SET embedding = :v WHERE id = :id"),
            {"v": damaged, "id": memory_id},
        )
    await db_session.commit()
    vector_type._warn_unreadable.cache_clear()
    with caplog.at_level(logging.WARNING, logger="memtrunk_memory"):
        async with get_memory_sessionmaker()() as session:
            loaded = (await session.scalars(select(SessionMemory).order_by(SessionMemory.id))).all()
        by_id = await fetch_embeddings_by_ids(
            get_memory_sessionmaker(), user_id="alice", ids=ids, model=_MODEL
        )
    assert [row.embedding is None for row in loaded] == [True, True, False]
    assert ids[0] not in by_id and ids[1] not in by_id and by_id[ids[2]] is not None
    warnings = [r for r in caplog.records if "cannot be decoded" in r.getMessage()]
    assert len(warnings) == 1
