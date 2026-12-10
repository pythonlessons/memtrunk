"""Content-addressed cache of embedding vectors, in one SQLite file.

The key of a text is a SHA-256 over the cache format tag, the identity of the model and the text.
The caller gives the identity as a list of strings. The local embedder lists the model name, the
revision, the SHA-256 of every pinned model file, the dimension, the token limit, the pooling and
the batching rule.
A change in any of them gives other keys, so a vector of one model never answers for another model.
Thread count is not part of the key. Each field is length-prefixed, so two lists
of fields never give one record.

The value is the little-endian float32 bytes of the vector. A hit returns the same floats that the
model path returns, because the model produces float32.

The contract is this: a hit returns the bytes that the model produced for that text when the
cache stored it. The local embedder stores every text alone, as a batch of one, so a stored vector
is the vector of the text without neighbours. The key carries the field ``batching=single`` for
this rule. Measured with the pinned model on one machine (onnxruntime 1.32.0, fastembed 0.9.1):

- The vector of a text in a batch depends on the other texts in that batch. In a test of 16 short
  texts, no text gave the same bytes alone and in a batch of 8. The cosine similarity of the two
  vectors was 0.980 to 0.995. The largest difference of one component was 0.017 to 0.038. In a
  second test of 32 short texts with 2 threads, the cosine was 0.994 to 0.997 and the largest
  difference of one component was 0.012 to 0.020. The cause is not analysed.
- The same batch twice gave the same bytes. The order of the texts inside a batch changed
  nothing (8 of 8 texts, one other order).
- A text alone gave the same bytes with 1 thread and with 2 threads (16 of 16 texts).
- A vector that the cache stores equals the vector of the same text embedded alone with the cache
  off (32 of 32 texts). It does not depend on the other texts of the call that stored it, on their
  order, or on the cache history. The query path already embeds one text at a time, so a cached
  vector equals a query vector too.

With the cache off, ``embed_documents`` still embeds in batches of 8. So with the cache on, a
vector of the document path can differ from the vector with the cache off, by the cosine range
above. A miss is slower than a batch of 8 because each miss is its own model call. In two runs of
5 and 3 repeats with 32 short texts, 2 threads and a machine load of 100 to 120, a miss took 1.1
to 1.4 times the time per text of a batch of 8. The times were noisy: a batch of 8 took 0.08 to
0.18 s per text in those runs. A hit takes no model run.

The file has no size cap and no eviction. It grows by about 1.6 KB for each distinct text. It is
rebuildable, so delete it at any time. It holds vectors that derive from text, and the purge of a
user does not delete them. Share the file only between processes on one host, because SQLite
locking is not safe on a network file system.

A cache failure never fails an embed. The caller computes without the cache, the error counter
rises and the process logs one warning. Many processes and threads may use one file. Each thread
has its own connection, and each write is one transaction with ``BEGIN IMMEDIATE`` that waits up to
60 seconds for the lock.
"""

from __future__ import annotations

import hashlib
import sqlite3
import struct
import threading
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
            _failed(f"{type(exc).__name__}: {str(exc)[:200]}")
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
                connection.executemany(
                    "INSERT OR IGNORE INTO vectors (key, vector) VALUES (?, ?)", rows
                )
                connection.commit()
            except sqlite3.Error:
                connection.rollback()
                raise
            _record(stored=connection.total_changes - before)
        except (sqlite3.Error, OSError, struct.error) as exc:
            _failed(f"{type(exc).__name__}: {str(exc)[:200]}")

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
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute(_SCHEMA)
        except sqlite3.Error:
            connection.close()
            raise
        with self._lock:
            self._connections.append(connection)
        self._local.connection = connection
        return connection
