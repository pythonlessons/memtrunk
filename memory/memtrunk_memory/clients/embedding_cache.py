"""Content-addressed cache of embedding vectors, in one SQLite file.

The vector of a text depends on the other texts in its batch, so the local embedder stores every
text alone. In tests with 16 and 32 short texts, the cosine between the alone vector and the
batch-of-8 vector was 0.980 to 0.997. A vector with the cache on can thus differ from a vector
with the cache off. A miss took 1.1 to 1.4 times the time per text of a batch of 8, under a
machine load of 100 to 120. The file has no size cap, grows by about 1.6 KB per distinct text, and
you can delete it at any time.
"""

from __future__ import annotations

import hashlib
import sqlite3
import struct
import threading
import time
from collections.abc import Sequence
from itertools import batched
from pathlib import Path
from typing import Final

from ..shared.platform.logs import logger

KEY_FORMAT: Final = b"memtrunk-embedding-cache-v1"
BUSY_TIMEOUT_SEC: Final = 60
_LOOKUP_CHUNK: Final = 500
_SCHEMA: Final = (
    "CREATE TABLE IF NOT EXISTS vectors (key BLOB PRIMARY KEY, vector BLOB NOT NULL) WITHOUT ROWID"
)
# A row of the wrong size is replaced. A row of the right size stays, so two writers of one key
# change nothing.
_UPSERT: Final = (
    "INSERT INTO vectors (key, vector) VALUES (?, ?) ON CONFLICT (key) DO UPDATE "
    "SET vector = excluded.vector WHERE length(vectors.vector) != length(excluded.vector)"
)
_STAT_NAMES: Final = ("hits", "misses", "errors", "stored")

_stats_lock = threading.Lock()
_stats = dict.fromkeys(_STAT_NAMES, 0)
_warned = False


def embedding_cache_stats() -> dict[str, int]:
    """The counters of this process: hits and misses in texts, errors, and stored rows. All zero
    when no cache is configured."""
    with _stats_lock:
        return dict(_stats)


def reset_embedding_cache_stats() -> None:
    """Zero the counters and allow the warning again. Tests use it."""
    global _warned
    with _stats_lock:
        _stats.update(dict.fromkeys(_STAT_NAMES, 0))
        _warned = False


def _record(**counts: int) -> None:
    with _stats_lock:
        for name, amount in counts.items():
            _stats[name] += amount


def _set_up(connection: sqlite3.Connection) -> None:
    """The one-time setup of a new connection. SQLite returns BUSY at once, without the busy
    timeout, when a journal mode change meets other open connections, so a locked database is
    retried here. A file that is already in WAL mode needs no change."""
    deadline = time.monotonic() + BUSY_TIMEOUT_SEC
    while True:
        try:
            if connection.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute(_SCHEMA)
            return
        except sqlite3.OperationalError as exc:
            busy = exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
            if not busy or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def _describe(exc: Exception) -> str:
    """The class name and the system or SQLite reason. ``str(exc)`` can hold a file path."""
    reason = getattr(exc, "strerror", None) or getattr(exc, "sqlite_errorname", None)
    return f"{type(exc).__name__}: {reason}" if reason else type(exc).__name__


def _failed(detail: str) -> None:
    global _warned
    with _stats_lock:
        _stats["errors"] += 1
        first, _warned = not _warned, True
    if first:
        logger.warn(f"[memory] embedding cache failed, embeds continue without it: {detail}")


def _frame(data: bytes) -> bytes:
    return struct.pack(">Q", len(data)) + data


class EmbeddingCache:
    """Vectors of ``dim`` float32 values, keyed by the model identity and the text."""

    def __init__(self, path: Path, identity: Sequence[str], dim: int) -> None:
        self._path = path
        self._vector = struct.Struct(f"<{dim}f")
        self._prefix = hashlib.sha256(_frame(KEY_FORMAT))
        for field in identity:
            self._prefix.update(_frame(field.encode()))
        self._local = threading.local()
        self._lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []

    def key(self, text: str) -> bytes:
        # surrogatepass: a lone surrogate must reach the model path, which decides what happens
        digest = self._prefix.copy()
        digest.update(_frame(text.encode(errors="surrogatepass")))
        return digest.digest()

    def get_many(self, keys: Sequence[bytes]) -> dict[bytes, list[float]]:
        found: dict[bytes, list[float]] = {}
        try:
            connection = self._connection()
            for chunk in batched(set(keys), _LOOKUP_CHUNK):
                marks = ",".join("?" * len(chunk))
                sql = f"SELECT key, vector FROM vectors WHERE key IN ({marks})"
                for key, blob in connection.execute(sql, chunk):
                    if len(blob) == self._vector.size:
                        found[key] = list(self._vector.unpack(blob))
                    else:
                        _failed("a stored vector has the wrong size")
        except (sqlite3.Error, OSError) as exc:
            _failed(_describe(exc))
        hits = sum(key in found for key in keys)
        _record(hits=hits, misses=len(keys) - hits)
        return found

    def put_many(self, vectors: dict[bytes, list[float]]) -> None:
        if not vectors:
            return
        try:
            connection = self._connection()
            rows = [(key, self._vector.pack(*vector)) for key, vector in vectors.items()]
            before = connection.total_changes
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.executemany(_UPSERT, rows)
                connection.commit()
            except sqlite3.Error:
                connection.rollback()
                raise
            _record(stored=connection.total_changes - before)
        except (sqlite3.Error, OSError, struct.error) as exc:
            _failed(_describe(exc))

    def close(self) -> None:
        """Close every connection. Call it when no thread uses the cache any more."""
        with self._lock:
            connections, self._connections = self._connections, []
        for connection in connections:
            connection.close()

    def _connection(self) -> sqlite3.Connection:
        if (connection := getattr(self._local, "connection", None)) is not None:
            return connection
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._path.touch(mode=0o600, exist_ok=True)
        connection = sqlite3.connect(
            self._path, timeout=BUSY_TIMEOUT_SEC, isolation_level=None, check_same_thread=False
        )
        try:
            _set_up(connection)
        except sqlite3.Error:
            connection.close()
            raise
        with self._lock:
            self._connections.append(connection)
        self._local.connection = connection
        return connection
