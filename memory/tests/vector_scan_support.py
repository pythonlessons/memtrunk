"""Helpers for the SQLite vector scan tests: a reference cosine and a corpus builder."""

from __future__ import annotations

import json
import math
import random
from typing import Any

from sqlalchemy import text

from memtrunk_memory.repositories.session_memory import insert_memories

MODEL = "fake"
DIM = 24
TOLERANCE = 1e-5


def reference_cosine(a: list[float], b: list[float]) -> float:
    """The cosine of the old pure-Python scan, kept here as the oracle."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def random_vector(rng: random.Random, dim: int = DIM, scale: float = 1.0) -> list[float]:
    return [scale * rng.uniform(-1.0, 1.0) for _ in range(dim)]


def memory_row(index: int, embedding: list[float] | None, **overrides: Any) -> dict[str, Any]:
    return {
        "sessionContentId": index,
        "userId": "alice",
        "sessionId": f"s{index}",
        "ts": "2026-08-06T00:00:00.000Z",
        "role": "user",
        "content": f"memory {index}",
        "embedding": embedding,
        "importance": None,
        "concepts": None,
        "enrichedAt": "2026-08-06T00:00:00.000Z",
        **overrides,
    }


async def store(
    session, vectors: list[list[float] | None], *, start: int = 1, **overrides: Any
) -> list[int]:
    """Insert one memory per vector, stamped with the test model, and return the ids."""
    ids = await insert_memories(
        session,
        [memory_row(i, vector, **overrides) for i, vector in enumerate(vectors, start)],
        current_model=MODEL,
    )
    await session.commit()
    return ids


async def as_json_text(session, ids: list[int], vectors: list[list[float]]) -> None:
    """Rewrite rows as the JSON text that an older file holds, with the vector as given."""
    for memory_id, vector in zip(ids, vectors, strict=True):
        await session.execute(
            text("UPDATE session_memory SET embedding = :v WHERE id = :id"),
            {"v": json.dumps(vector), "id": memory_id},
        )
    await session.commit()


def reference_ranking(
    query: list[float], vectors: dict[int, list[float]], limit: int
) -> list[tuple[int, float]]:
    """The old ranking: cosine for every row of the query's width, best first, ties by id."""
    scored = [
        (memory_id, reference_cosine(query, vector))
        for memory_id, vector in sorted(vectors.items())
        if len(vector) == len(query)
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:limit]


def assert_same_ranking(
    found: list[tuple[int, float]], expected: list[tuple[int, float]], limit: int
) -> None:
    """*found* has the scores of *expected* and, apart from ties, its ids.

    A row whose score lies within the tolerance of the last expected score may swap with a
    neighbour, because float32 rounding decides such a tie.
    """
    assert len(found) == len(expected) <= limit
    assert [score for _, score in found] == sorted((score for _, score in found), reverse=True), (
        "scores must be best first"
    )
    for (_, got), (_, want) in zip(found, expected, strict=True):
        assert abs(got - want) <= TOLERANCE
    floor = expected[-1][1] if expected else 0.0
    expected_ids = {memory_id for memory_id, score in expected if score > floor + TOLERANCE}
    assert expected_ids <= {memory_id for memory_id, _ in found}
