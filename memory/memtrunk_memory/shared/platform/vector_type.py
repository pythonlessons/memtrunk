"""Dialect-aware embedding column type: pgvector on PostgreSQL, float32 bytes on SQLite."""

from __future__ import annotations

from functools import cache
from typing import Any

from sqlalchemy import Text
from sqlalchemy.engine import Dialect
from sqlalchemy.types import TypeDecorator

from ..vector_codec import pack_vector, unpack_vector
from .logs import logger

# The single source of truth for the embedding width across the gateway
# — the native pgvector ``vector(VECTOR_DIM)`` column width (SessionMemory.embedding),
# FakeEmbedder(dim) on the test path, dense_search's ``CAST(:qvec AS vector(N))``
# query-vector cast, and the boot-time validator (asserts embedder.dim == VECTOR_DIM).
# Replaces an earlier dimension-less column: with a single fixed-width default model
# there is no mixed-width coexistence to support, so the column is a fixed
# ``vector(384)``. Its HNSW index is the half-precision expression index over
# ``embedding::halfvec(384)`` (migration ``0011_halfvec_parent_hnsw``), not a per-model partial
# index, so there is no literal-vs-bind planner foot-gun. Switching to a different-width model is
# future work, needing a NULL + re-type migration.
VECTOR_DIM = 384


@cache
def _warn_unreadable() -> None:
    """Log once for each process, so a damaged column does not log a line for every row."""
    logger.warn("A SQLite embedding value cannot be decoded. It reads as NULL.")


class Vector(TypeDecorator[list]):
    """A ``list[float]`` embedding column.

    PostgreSQL: backed by ``pgvector.sqlalchemy.Vector(dim)`` (native ``vector(N)``
    column + HNSW/cosine-distance support). Every other dialect (SQLite): a unit-length float32
    BLOB in a ``Text``-affinity column, so no vector extension is needed. A read accepts that BLOB and
    the JSON text that older SQLite rows hold (see ``shared/vector_codec.py``).

    ``pgvector`` is imported lazily inside ``load_dialect_impl`` so the SQLite test
    suite never needs it installed; the dependency lives behind the optional
    ``[memory]`` extra (see pyproject.toml) and is only resolved when an actual
    PostgreSQL dialect is in play.
    """

    impl = Text
    cache_ok = True

    def __init__(self, dim: int | None = None) -> None:
        """*dim* fixes the PostgreSQL column to ``vector(dim)`` — a native
        fixed-width pgvector column that can carry an HNSW index. The only parent vector
        index is the half-precision index over ``embedding::halfvec(384)``
        (revision ``0011_halfvec_parent_hnsw``).
        ``SessionMemory.embedding`` passes ``VECTOR_DIM`` (384); the
        ``embeddingModel`` companion column still records which embedder produced
        each vector so dense search recalls only current-model rows. *dim* = None
        maps to a DIMENSION-LESS ``vector`` column (no HNSW index) — retained for
        any column that must hold mixed-width vectors, but no longer used by
        ``session_memory``."""
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect: Dialect) -> Any:
        if dialect.name == "postgresql":
            # pgvector.sqlalchemy.Vector serializes via SQLAlchemy's own bind/result
            # processors (a text-encoded value cast to ``vector``), NOT an asyncpg
            # per-connection type codec (pgvector.asyncpg.register_vector). So it holds
            # no per-connection state to go stale, and stays correct under PgBouncer
            # transaction pooling with prepared-statement caching disabled — no
            # per-connection registration hook is needed on the pooled engine.
            from pgvector.sqlalchemy import Vector as _PGVector  # noqa: PLC0415

            return dialect.type_descriptor(_PGVector(self.dim))
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value: list[float] | None, dialect: Dialect) -> Any:
        if value is None:
            return None
        if dialect.name == "postgresql":
            return value  # the wrapped pgvector impl serializes this itself
        return pack_vector(value)

    def process_result_value(self, value: Any, dialect: Dialect) -> list[float] | None:
        if value is None:
            return None
        if dialect.name == "postgresql":
            return value  # already list[float] — the wrapped pgvector impl decoded it
        try:
            return unpack_vector(value)
        except (TypeError, ValueError):
            _warn_unreadable()
            return None
