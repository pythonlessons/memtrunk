"""The SQLite dense leg scores stored vectors in batches, off the event loop, with exact results."""

from __future__ import annotations

import asyncio
import builtins
import dataclasses
import itertools
import json
import logging
import math
import random
import sqlite3
import struct
import sys
import threading
from collections.abc import Sequence
from contextlib import closing
from typing import Any

import pytest
from sqlalchemy import text

from memtrunk_memory.repositories.session_memory import (
    dense_search,
    dense_search_chunks,
    nearest_semantic_facts,
    replace_chunks,
    top_known_facts,
)
from memtrunk_memory.shared import vector_scan
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.vector_codec import pack_vector
from tests.vector_scan_support import (
    DIM,
    MODEL,
    as_json_text,
    assert_same_ranking,
    random_vector,
    reference_cosine,
    reference_ranking,
    store,
)


@pytest.fixture(params=["stdlib", "numpy"])
def scorer(request, monkeypatch) -> vector_scan.Scorer:
    """Each test runs once per scorer, with a batch of 7 rows so a scan merges many batches."""
    if request.param == "numpy":
        pytest.importorskip("numpy")
        chosen = vector_scan._numpy_scorer()
        assert chosen is not None
    else:
        chosen = vector_scan.STDLIB_SCORER
    chosen = dataclasses.replace(chosen, batch_size=7)
    monkeypatch.setattr(vector_scan, "_scorer", chosen)
    return chosen


async def _dense(query: list[float], limit: int = 10, **filters: Any) -> list[tuple[int, float]]:
    return await dense_search(
        get_memory_sessionmaker(),
        user_id=filters.pop("user_id", "alice"),
        query_vector=query,
        embedding_model=MODEL,
        limit=limit,
        **filters,
    )


def _ids(hits: Sequence[tuple[Any, ...]]) -> set[int]:
    return {hit[0] for hit in hits}


async def test_the_ranking_equals_the_old_cosine_ranking_on_random_vectors(db_session, scorer):
    rng = random.Random(11)
    vectors = [random_vector(rng, scale=rng.choice([1e-3, 1.0, 1e3])) for _ in range(120)]
    ids = await store(db_session, vectors)
    query = random_vector(rng, scale=5.0)
    by_id = dict(zip(ids, vectors, strict=True))
    for limit in (1, 10, 50, 500):
        found = await _dense(query, limit)
        assert_same_ranking(found, reference_ranking(query, by_id, limit), limit)


async def test_the_ranking_survives_ties_zero_vectors_and_other_widths(db_session, scorer):
    rng = random.Random(12)
    twin = random_vector(rng)
    vectors = [
        *[random_vector(rng) for _ in range(20)],
        twin,
        twin,
        [2.5 * x for x in twin],
        [0.0] * DIM,
        [0.0] * DIM,
        [-x for x in twin],
        random_vector(rng, dim=DIM // 3),
        random_vector(rng, dim=DIM + 5),
    ]
    ids = await store(db_session, [*vectors, None])
    by_id = dict(zip(ids, vectors, strict=False))
    skipped = {ids[-1], ids[-2], ids[-3]}
    for query in (twin, [3.0 * x for x in twin], random_vector(rng), [0.0] * DIM):
        found = await _dense(query, 8)
        assert_same_ranking(found, reference_ranking(query, by_id, 8), 8)
        assert not skipped & _ids(found)


async def test_a_vector_of_another_width_is_skipped_not_scored(db_session, scorer):
    ids = await store(db_session, [[1.0] * (DIM // 2), [1.0] * DIM])
    assert _ids(await _dense([1.0] * DIM)) == {ids[1]}


async def test_old_json_rows_of_any_length_rank_like_the_cosine(db_session, scorer):
    rng = random.Random(13)
    vectors = [random_vector(rng, scale=rng.choice([0.01, 1.0, 100.0])) for _ in range(40)]
    ids = await store(db_session, vectors)
    await as_json_text(db_session, ids[::2], vectors[::2])
    kinds = (await db_session.execute(text("SELECT typeof(embedding) FROM session_memory"))).all()
    assert {kind for (kind,) in kinds} == {"text", "blob"}
    query = random_vector(rng)
    expected = reference_ranking(query, dict(zip(ids, vectors, strict=True)), 15)
    assert_same_ranking(await _dense(query, 15), expected, 15)


async def test_a_table_of_mixed_formats_ranks_like_a_table_of_blobs(db_session, scorer):
    rng = random.Random(14)
    vectors = [random_vector(rng) for _ in range(40)]
    ids = await store(db_session, vectors)
    query = random_vector(rng)
    blobs_only = await _dense(query, 15)
    await as_json_text(db_session, ids[1::2], vectors[1::2])
    assert [i for i, _ in await _dense(query, 15)] == [i for i, _ in blobs_only]


async def test_every_sql_filter_still_applies(db_session, scorer):
    query = random_vector(random.Random(15))
    near = [x + 0.001 for x in query]
    old = "2020-01-01T00:00:00.000Z"
    specs = {
        "base": {},
        "other_user": {"userId": "bob"},
        "episodic": {"tier": "episodic"},
        "assistant": {"role": "assistant"},
        "other_project": {"project": "other"},
        "no_project": {"project": None},
        "other_model": {"embeddingModel": "another-model"},
        "old_digested": {"tier": "episodic", "ts": old},
        "old_subagent": {"sessionKind": "subagent", "ts": old},
    }
    ids = {}
    for position, (name, overrides) in enumerate(specs.items(), 1):
        (ids[name],) = await store(
            db_session, [near], start=position, **{"project": "mine", **overrides}
        )

    def of(*names: str) -> set[int]:
        return {ids[name] for name in names}

    everyone = of("base", "episodic", "assistant", "other_project", "no_project")
    everyone |= of("old_digested", "old_subagent")
    assert _ids(await _dense(query, 50)) == everyone
    assert _ids(await _dense(query, 50, user_id="bob")) == of("other_user")
    assert _ids(await _dense(query, 50, user_id=["alice", "bob"])) == everyone | of("other_user")
    assert _ids(await _dense(query, 50, user_id=[])) == set()
    assert _ids(await _dense(query, 50, tiers=["episodic"])) == of("episodic", "old_digested")
    assert _ids(await _dense(query, 50, roles=["assistant"])) == of("assistant")
    assert _ids(await _dense(query, 50, project="other")) == of("other_project")
    assert _ids(await _dense(query, 50, project=[])) == of("no_project")
    assert _ids(await _dense(query, 50, project="mine")) == everyone - of(
        "other_project", "no_project"
    )
    cutoff = "2021-01-01T00:00:00.000Z"
    subagent = await _dense(query, 50, subagent_working_before=cutoff)
    assert _ids(subagent) == everyone - of("old_subagent")
    digested = await _dense(query, 50, digested_raw_before=cutoff)
    assert _ids(digested) == everyone - of("old_digested")


async def test_the_limit_caps_the_hits(db_session, scorer):
    ids = await store(db_session, [[1.0] * DIM] * 30)
    assert len(await _dense([1.0] * DIM, 3)) == 3
    assert await _dense([1.0] * DIM, 0) == []
    assert _ids(await _dense([1.0] * DIM, 100)) == set(ids)


async def _chunked_corpus(db_session, rng: random.Random):
    """Memories over the chunk size: each holds three chunks, one of them the best match."""
    query = random_vector(rng)
    parents = await store(db_session, [None] * 12, project="mine")
    chunks: dict[int, list[tuple[int, str, list[float]]]] = {}
    for memory_id in parents:
        chunks[memory_id] = [
            (i, f"chunk {memory_id}.{i}", random_vector(rng, scale=rng.choice([0.1, 1.0, 10.0])))
            for i in range(3)
        ]
        await replace_chunks(
            db_session,
            memory_id=memory_id,
            chunks=chunks[memory_id],
            embedding_model=MODEL,
            user_id="alice",
            project="mine",
        )
    await db_session.commit()
    return query, chunks


async def test_the_chunk_leg_ranks_each_memory_by_its_best_chunk(db_session, scorer):
    rng = random.Random(16)
    query, chunks = await _chunked_corpus(db_session, rng)
    expected = sorted(
        (
            max(
                ((reference_cosine(query, v), text_) for _, text_, v in parts),
                key=lambda pair: pair[0],
            )
            + (memory_id,)
            for memory_id, parts in chunks.items()
        ),
        reverse=True,
    )
    for limit in (1, 5, 50):
        found = await dense_search_chunks(
            get_memory_sessionmaker(),
            user_id="alice",
            query_vector=query,
            embedding_model=MODEL,
            limit=limit,
        )
        assert [(memory_id, text_) for memory_id, _, text_ in found] == [
            (memory_id, text_) for _, text_, memory_id in expected[:limit]
        ]
        for (_, got, _), (want, _, _) in zip(found, expected, strict=False):
            assert got == pytest.approx(want, abs=1e-5)


async def test_a_memory_with_more_chunks_than_the_limit_still_fills_the_limit(db_session, scorer):
    rng = random.Random(17)
    query = random_vector(rng)
    first, second, third = await store(db_session, [None, None, None], project="mine")
    far = [x + 0.3 for x in query]
    for memory_id, vector, count in ((first, query, 25), (second, far, 2), (third, far, 2)):
        await replace_chunks(
            db_session,
            memory_id=memory_id,
            chunks=[(i, f"{memory_id}.{i}", vector) for i in range(count)],
            embedding_model=MODEL,
            user_id="alice",
            project="mine",
        )
    await db_session.commit()
    found = await dense_search_chunks(
        get_memory_sessionmaker(),
        user_id="alice",
        query_vector=query,
        embedding_model=MODEL,
        limit=3,
    )
    assert _ids(found) == {first, second, third}


async def test_the_chunk_leg_keeps_its_user_model_and_project_filters(db_session, scorer):
    query = random_vector(random.Random(18))
    mine, theirs, other_project = await store(db_session, [None] * 3, project="mine")
    for memory_id, user_id, project, model in (
        (mine, "alice", "mine", MODEL),
        (theirs, "bob", "mine", MODEL),
        (other_project, "alice", "other", MODEL),
        (max(mine, theirs, other_project) + 100, "alice", "mine", "another-model"),
    ):
        await replace_chunks(
            db_session,
            memory_id=memory_id,
            chunks=[(0, "text", query)],
            embedding_model=model,
            user_id=user_id,
            project=project,
        )
    await db_session.commit()

    async def chunks(**filters: Any) -> set[int]:
        found = await dense_search_chunks(
            get_memory_sessionmaker(),
            user_id=filters.pop("user_id", "alice"),
            query_vector=query,
            embedding_model=MODEL,
            **filters,
        )
        return _ids(found)

    assert await chunks() == {mine, other_project}
    assert await chunks(user_id="bob") == {theirs}
    assert await chunks(project="mine") == {mine}
    assert await chunks(project="other") == {other_project}


async def test_the_semantic_fact_lookups_rank_like_the_cosine(db_session, scorer):
    rng = random.Random(19)
    vectors = [random_vector(rng) for _ in range(30)]
    ids = []
    for position, vector in enumerate(vectors):
        overrides = {"tier": "semantic" if position % 3 else "procedural"}
        overrides["isLatest"] = position % 5 != 0
        overrides["sessionId"] = "s-ranked"
        (memory_id,) = await store(db_session, [vector], start=position + 1, **overrides)
        ids.append(memory_id)
    latest = {i: v for i, v, p in zip(ids, vectors, range(30), strict=True) if p % 5 != 0}
    query = random_vector(rng)
    expected = reference_ranking(query, latest, 100)
    sm = get_memory_sessionmaker()

    found = await nearest_semantic_facts(
        sm, user_id="alice", query_vector=query, embedding_model=MODEL, limit=6
    )
    assert_same_ranking([(f["id"], f["similarity"]) for f in found], expected[:6], 6)
    assert {"content", "tier", "knowledgeType", "confidence", "ts", "project"} <= found[0].keys()

    floor = (expected[3][1] + expected[4][1]) / 2
    floored = await nearest_semantic_facts(
        sm,
        user_id="alice",
        query_vector=query,
        embedding_model=MODEL,
        limit=50,
        min_similarity=floor,
    )
    assert [f["id"] for f in floored] == [i for i, _ in expected[:4]]

    known = await top_known_facts(
        sm,
        user_id="alice",
        session_id="s-ranked",
        project=None,
        query_vector=query,
        embedding_model=MODEL,
        limit=5,
    )
    assert [k["id"] for k in known] == [i for i, _ in expected[:5]]
    by_content = {f"memory {n}": i for n, i in enumerate(ids, 1)}
    assert [by_content[k["content"]] for k in known] == [k["id"] for k in known]
    assert (
        await nearest_semantic_facts(
            sm, user_id="alice", query_vector=query, embedding_model=MODEL, min_similarity=2.0
        )
        == []
    )


class _FakeRows:
    """A cursor of *total* rows that records how it was read."""

    def __init__(self, total: int, vector: bytes) -> None:
        self.next_key, self.total, self.vector = 1, total, vector
        self.sizes: list[int] = []
        self.handed_out = 0
        self.closed = False

    async def fetchmany(self, size: int, /) -> list[tuple[int, bytes, str]]:
        self.sizes.append(size)
        count = min(size, self.total - self.handed_out)
        rows = [(self.next_key + i, self.vector, f"t{i}") for i in range(count)]
        self.next_key += count
        self.handed_out += count
        return rows

    async def close(self) -> None:
        self.closed = True


async def test_the_scan_reads_the_cursor_in_batches_and_never_holds_more_than_one():
    rows = _FakeRows(23, pack_vector([1.0, 0.0]))
    in_flight: list[int] = []
    scored = 0

    def score(query: Sequence[float], stored: Sequence[Any]) -> list[float]:
        nonlocal scored
        in_flight.append(rows.handed_out - scored)
        scored += len(stored)
        return [1.0] * len(stored)

    spy = vector_scan.Scorer("spy", 5, score)
    hits = await vector_scan.scan_top_k(rows, [1.0, 0.0], 3, scorer=spy)
    assert rows.sizes == [5, 5, 5, 5, 5, 5]
    assert in_flight == [5, 5, 5, 5, 3]
    assert rows.closed
    assert [hit[0] for hit in hits] == [1, 2, 3]
    assert [hit[2] for hit in hits] == [("t0",), ("t1",), ("t2",)]


async def test_a_failing_scorer_still_closes_the_cursor():
    rows = _FakeRows(10, pack_vector([1.0]))

    def broken(query: Sequence[float], stored: Sequence[Any]) -> list[float]:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await vector_scan.scan_top_k(rows, [1.0], 3, scorer=vector_scan.Scorer("x", 4, broken))
    assert rows.closed


def test_each_scorer_has_a_bounded_batch_size():
    assert vector_scan.STDLIB_SCORER.batch_size == 5_000
    pytest.importorskip("numpy")
    numpy_scorer = vector_scan._numpy_scorer()
    assert numpy_scorer is not None and numpy_scorer.batch_size == 20_000


async def test_scoring_runs_on_a_worker_thread_not_on_the_event_loop():
    seen: list[int] = []

    def score(query: Sequence[float], stored: Sequence[Any]) -> list[float]:
        seen.append(threading.get_ident())
        return [0.0] * len(stored)

    await vector_scan.scan_top_k(
        _FakeRows(10, pack_vector([1.0])), [1.0], 3, scorer=vector_scan.Scorer("s", 4, score)
    )
    assert seen and threading.get_ident() not in seen


_BIG_TABLE_ROWS = 20_000
SCORER_SAFETY_SEC = 20.0


async def _fill_big_table(session, rng: random.Random, *, dim: int = 384) -> list[float]:
    pool = [pack_vector(random_vector(rng, dim)) for _ in range(200)]
    await session.execute(
        text(
            "INSERT INTO session_memory (sessionContentId, userId, sessionId, ts, role, content, "
            "embedding, \"embeddingModel\", \"enrichedAt\") VALUES (:i, 'alice', 's', "
            "'2026-08-06T00:00:00.000Z', 'user', 'c', :blob, :model, '2026-08-06T00:00:00.000Z')"
        ),
        [
            {"i": i, "blob": blob, "model": MODEL}
            for i, blob in zip(range(_BIG_TABLE_ROWS), itertools.cycle(pool))
        ],
    )
    await session.commit()
    return random_vector(rng, dim)


async def test_scoring_a_recall_on_twenty_thousand_rows_does_not_block_the_event_loop(
    db_engine_concurrent, monkeypatch
):
    """The event loop must run a ticker while the scan scores 20,000 rows.

    No wall-clock bound decides the result. The scorer waits on a threading event that only the
    ticker can set, after it ticked while the scorer runs. If the scorer ran on the loop thread,
    the ticker could not run and the wait would end at the safety limit with the event unset. A
    slow host delays the ticker and does not fail the test. The fetch of the 20,000 rows runs on
    the loop thread and is not part of the claim, so the ticker counts only ticks after the
    scorer started.
    """
    needed_ticks = 10
    scoring = threading.Event()
    ticked = threading.Event()
    outcome: list[bool] = []

    def gated_score(query: Sequence[float], stored: Sequence[Any]) -> list[float]:
        scoring.set()
        outcome.append(ticked.wait(SCORER_SAFETY_SEC))
        return vector_scan.STDLIB_SCORER.score(query, stored)

    monkeypatch.setattr(
        vector_scan, "_scorer", vector_scan.Scorer("gated", _BIG_TABLE_ROWS, gated_score)
    )
    async with get_memory_sessionmaker()() as session:
        query = await _fill_big_table(session, random.Random(20))

    async def ticker() -> None:
        ticks = 0
        while not ticked.is_set():
            await asyncio.sleep(0.001)
            if scoring.is_set():
                ticks += 1
                if ticks >= needed_ticks:
                    ticked.set()

    task = asyncio.create_task(ticker())
    found = await _dense(query, 20)
    ticked.set()
    await task
    assert len(found) == 20
    assert outcome == [True], "the event loop did not run while the scorer ran"


async def test_a_memory_that_another_connection_just_wrote_is_found_by_the_next_recall(
    db_engine_concurrent, scorer
):
    rng = random.Random(21)
    async with get_memory_sessionmaker()() as session:
        await store(session, [random_vector(rng) for _ in range(20)])
    query = random_vector(rng)
    before = await _dense(query, 5)
    database = db_engine_concurrent.url.database
    with closing(sqlite3.connect(database)) as other, other:
        other.execute(
            "INSERT INTO session_memory (sessionContentId, userId, sessionId, ts, role, content, "
            "embedding, \"embeddingModel\", \"enrichedAt\") VALUES (999, 'alice', 's', "
            "'2026-08-06T00:00:00.000Z', 'user', 'new', ?, ?, '2026-08-06T00:00:00.000Z')",
            (pack_vector(query), MODEL),
        )
        (new_id,) = other.execute("SELECT id FROM session_memory WHERE content = 'new'").fetchone()
    after = await _dense(query, 5)
    assert new_id not in _ids(before)
    assert after[0][0] == new_id
    assert after[0][1] == pytest.approx(1.0, abs=1e-6)


def test_the_standard_library_scorer_runs_when_numpy_cannot_be_imported(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.setattr(vector_scan, "_scorer", None)
    with caplog.at_level(logging.DEBUG, logger="memtrunk_memory"):
        assert vector_scan.active_scorer().name == "stdlib"
        assert vector_scan.active_scorer() is vector_scan.STDLIB_SCORER
    chosen = [r.getMessage() for r in caplog.records if "scorer" in r.getMessage()]
    assert chosen == ["SQLite vector scan scores with the stdlib scorer"]


_WIDTH = 8
_GOOD = pack_vector([1.0] * _WIDTH)
_NOT_COMPARABLE = {
    "33 bytes": _GOOD + b"\x00",
    "35 bytes": _GOOD + b"\x00\x00\x00",
    "31 bytes": _GOOD[:-1],
    "29 bytes": _GOOD[:-3],
    "2 bytes": b"\x00\x01",
    "empty": b"",
    "NaN row": struct.pack(f"<{_WIDTH}f", *[math.nan] * _WIDTH),
    "inf row": struct.pack(f"<{_WIDTH}f", *[math.inf] * _WIDTH),
    "-inf row": struct.pack(f"<{_WIDTH}f", *[-math.inf] * _WIDTH),
    "JSON number": "5",
    "JSON null": "null",
    "JSON strings": '["a", "b"]',
    "JSON object": '{"a": 1}',
    "JSON garbage": "not json",
    "JSON NaN": "[" + ", ".join(["NaN"] * _WIDTH) + "]",
    "JSON too large": "[" + ", ".join(["1e999"] * _WIDTH) + "]",
    "JSON deep nesting": "[" * 200_000,
    "JSON huge integer": "[" + ", ".join(["1" + "0" * 400] * _WIDTH) + "]",
    "integer": 7,
}


@pytest.mark.parametrize("label", list(_NOT_COMPARABLE))
def test_a_row_that_cannot_be_compared_is_skipped_and_never_raises(scorer, label):
    query = vector_scan.unit_vector([1.0] * _WIDTH)
    scores = scorer.score(query, [_GOOD, _NOT_COMPARABLE[label], _GOOD])
    assert scores[1] == -math.inf
    assert scores[0] == scores[2] == pytest.approx(1.0, abs=1e-6)


def test_a_skipped_row_never_reaches_the_hits(scorer):
    query = vector_scan.unit_vector([1.0] * _WIDTH)
    rows = [(i, value) for i, value in enumerate(_NOT_COMPARABLE.values(), 100)] + [(1, _GOOD)]
    scores = scorer.score(query, [value for _, value in rows])
    hits = vector_scan._best_in_batch(scores, rows, 5, False)
    assert [hit[0] for hit in hits] == [1]


async def test_dense_search_ignores_damaged_rows_and_returns_the_good_ones(db_session, scorer):
    rng = random.Random(23)
    vectors = [random_vector(rng) for _ in range(8)]
    ids = await store(db_session, vectors)
    damaged = {
        ids[1]: _GOOD + b"\x00",
        ids[2]: struct.pack(f"<{DIM}f", *[math.nan] * DIM),
        ids[3]: struct.pack(f"<{DIM}f", *[math.inf] * DIM),
        ids[4]: "not json",
        ids[5]: '{"a": 1}',
    }
    for memory_id, value in damaged.items():
        await db_session.execute(
            text("UPDATE session_memory SET embedding = :v WHERE id = :id"),
            {"v": value, "id": memory_id},
        )
    await db_session.commit()
    query = random_vector(rng)
    found = await _dense(query, 10)
    good = {i: v for i, v in zip(ids, vectors, strict=True) if i not in damaged}
    assert_same_ranking(found, reference_ranking(query, good, 10), 10)
    assert not damaged.keys() & _ids(found)


def test_the_same_vector_scores_alike_as_json_text_and_as_float32_bytes(scorer):
    vector = [3.0, -1.5, 0.25, 7.0, 0.1, 0.2, 0.3, 0.4]
    query = vector_scan.unit_vector([0.3, 0.1, -2.0, 1.0, 0.5, 0.0, 0.2, 0.9])
    as_text, as_bytes = scorer.score(query, [json.dumps(vector), pack_vector(vector)])
    assert as_text == as_bytes


def _fail_numpy_import(monkeypatch, error: Exception) -> None:
    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "numpy":
            raise error
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    monkeypatch.setattr(vector_scan, "_scorer", None)


def test_a_numpy_that_fails_with_a_runtime_error_falls_back_with_one_warning(monkeypatch, caplog):
    _fail_numpy_import(monkeypatch, RuntimeError("broken build"))
    with caplog.at_level(logging.WARNING, logger="memtrunk_memory"):
        assert vector_scan.active_scorer() is vector_scan.STDLIB_SCORER
        assert vector_scan.active_scorer() is vector_scan.STDLIB_SCORER
    messages = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert messages == ["NumPy failed to import (RuntimeError). The stdlib scorer is used."]
    assert "broken build" not in messages[0]


def test_a_numpy_that_is_missing_falls_back_without_a_warning(monkeypatch, caplog):
    _fail_numpy_import(monkeypatch, ModuleNotFoundError("numpy"))
    with caplog.at_level(logging.WARNING, logger="memtrunk_memory"):
        assert vector_scan.active_scorer() is vector_scan.STDLIB_SCORER
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_concurrent_first_scans_choose_and_log_the_scorer_once(monkeypatch, caplog):
    monkeypatch.setattr(vector_scan, "_scorer", None)
    barrier = threading.Barrier(8)

    def first_scan() -> vector_scan.Scorer:
        barrier.wait()
        return vector_scan.active_scorer()

    with caplog.at_level(logging.DEBUG, logger="memtrunk_memory"):
        threads = [threading.Thread(target=first_scan) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert len([r for r in caplog.records if "scorer" in r.getMessage()]) == 1


def test_the_numpy_scorer_runs_when_numpy_is_present(monkeypatch, caplog):
    pytest.importorskip("numpy")
    monkeypatch.setattr(vector_scan, "_scorer", None)
    with caplog.at_level(logging.DEBUG, logger="memtrunk_memory"):
        assert vector_scan.active_scorer().name == "numpy"
        vector_scan.active_scorer()
    chosen = [r.getMessage() for r in caplog.records if "scorer" in r.getMessage()]
    assert chosen == ["SQLite vector scan scores with the numpy scorer"]


async def test_the_scan_of_a_real_table_reports_the_scorer_it_used(db_session, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.setattr(vector_scan, "_scorer", None)
    await store(db_session, [[1.0, 0.0], [0.0, 1.0]])
    found = await _dense([1.0, 0.0], 1)
    assert math.isclose(found[0][1], 1.0, abs_tol=1e-6)
    assert vector_scan._scorer is vector_scan.STDLIB_SCORER


def test_the_two_scorers_agree_on_every_row():
    pytest.importorskip("numpy")
    numpy_scorer = vector_scan._numpy_scorer()
    assert numpy_scorer is not None
    rng = random.Random(22)
    stored: list[Any] = [pack_vector(random_vector(rng)) for _ in range(50)]
    stored += [pack_vector([0.0] * DIM), pack_vector(random_vector(rng, DIM - 4))]
    stored += ["[" + ", ".join(str(x) for x in random_vector(rng)) + "]"]
    query = vector_scan.unit_vector(random_vector(rng))
    base = vector_scan.STDLIB_SCORER.score(query, stored)
    fast = numpy_scorer.score(query, stored)
    assert len(base) == len(fast) == len(stored)
    for left, right in zip(base, fast, strict=True):
        if left == -math.inf:
            assert right == -math.inf
        else:
            assert right == pytest.approx(left, abs=1e-5)
