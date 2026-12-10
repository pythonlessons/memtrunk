"""The opt-in embedding cache of the ``local`` provider.

Most tests use a fake model object, so they load no model. The real-model test skips unless the
pinned model files are in the model cache, the stamp of the file check is current (so the load
writes nothing into that cache) and ``fastembed`` imports. It never downloads.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import stat
import struct
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from memtrunk_memory import hooks_cli
from memtrunk_memory import local_service as service_module
from memtrunk_memory.clients import embedder_client, local_embedder
from memtrunk_memory.clients.embedding_cache import (
    EmbeddingCache,
    embedding_cache_stats,
    reset_embedding_cache_stats,
)
from memtrunk_memory.clients.local_embedder import (
    LOCAL_MODEL_FILES,
    LOCAL_MODEL_SPEC,
    LocalEmbedder,
    LocalEmbedderUnavailable,
    build_local_embedder,
)
from tests.settings_support import reset_settings_caches

_WIDTH = 384
_MODEL_FILE = "onnx/model_quint8_avx2_not_recommended.onnx"
_GOLDEN_KEY = "7e54e6cacc5ebf21e54fe2fa64335db9b43fb9213b3f709115e8d4fffc357260"


def _vector(text: str, dim: int = _WIDTH) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).standard_normal(dim).astype(np.float32)


def _packed(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


class _Model:
    """Stands in for the fastembed model. It records every ``embed`` call."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int]] = []

    def embed(self, texts: list[str], batch_size: int = 256) -> Iterator[np.ndarray]:
        self.calls.append((list(texts), batch_size))
        yield from (_vector(text) for text in texts)


@pytest.fixture(autouse=True)
def _fresh_stats() -> None:
    reset_embedding_cache_stats()


@pytest.fixture
def make_embedder(tmp_path: Path) -> Iterator[Callable[..., LocalEmbedder]]:
    made: list[LocalEmbedder] = []

    def make(model: Any, *, path: Path | None = None, cache: bool = True) -> LocalEmbedder:
        target = (path or tmp_path / "vectors.db") if cache else None
        embedder = LocalEmbedder(tmp_path / "models", 1, target)
        if model is not None:
            embedder._model = model
        made.append(embedder)
        return embedder

    yield make
    for embedder in made:
        if embedder._vector_cache is not None:
            embedder._vector_cache.close()


def test_a_hit_returns_the_stored_vector_without_running_the_model(make_embedder) -> None:
    model = _Model()
    embedder = make_embedder(model)

    first = embedder.embed_documents(["alpha", "beta"])
    second = embedder.embed_documents(["alpha", "beta"])

    assert len(model.calls) == 2
    assert second == first == [_vector("alpha").tolist(), _vector("beta").tolist()]
    assert embedder.embed_query("alpha") == first[0]
    assert len(model.calls) == 2


def test_a_miss_runs_alone_as_a_batch_of_one_and_stores(make_embedder, tmp_path: Path) -> None:
    model = _Model()
    embedder = make_embedder(model)

    embedder.embed_documents(["alpha"])

    assert model.calls == [(["alpha"], 1)]
    other = make_embedder(_Model(), path=tmp_path / "vectors.db")
    assert other.embed_documents(["alpha"]) == [_vector("alpha").tolist()]
    assert other._model.calls == []


def test_a_call_of_only_hits_never_loads_the_model(
    make_embedder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_embedder(_Model()).embed_documents(["alpha", "beta"])
    cold = LocalEmbedder(tmp_path / "models", 1, tmp_path / "vectors.db")

    def refuse(*args: Any) -> None:
        raise AssertionError("the model loaded")

    monkeypatch.setattr(local_embedder, "_load_model", refuse)

    assert cold.embed_documents(["beta", "alpha"]) == [
        _vector("beta").tolist(),
        _vector("alpha").tolist(),
    ]
    assert cold._model is None
    cold._vector_cache.close()


def test_mixed_hits_and_misses_keep_the_input_order(make_embedder) -> None:
    model = _Model()
    embedder = make_embedder(model)
    embedder.embed_documents(["b", "d"])
    model.calls.clear()

    texts = ["a", "b", "c", "d", "e"]
    vectors = embedder.embed_documents(texts)

    assert model.calls == [(["a"], 1), (["c"], 1), (["e"], 1)]
    assert vectors == [_vector(text).tolist() for text in texts]


def test_duplicate_texts_run_the_model_once_and_return_separate_lists(make_embedder) -> None:
    model = _Model()
    embedder = make_embedder(model)

    vectors = embedder.embed_documents(["x", "y", "x", "x"])

    assert model.calls == [(["x"], 1), (["y"], 1)]
    assert vectors == [_vector(text).tolist() for text in ("x", "y", "x", "x")]
    assert vectors[0] is not vectors[2]


class _Sensitive(_Model):
    """A model whose vectors depend on the batch neighbours, as the real model does."""

    def embed(self, texts: list[str], batch_size: int = 256) -> Iterator[np.ndarray]:
        self.calls.append((list(texts), batch_size))
        shift = np.float32(sum(len(text) for text in texts)) * np.float32(1e-3)
        yield from (_vector(text) + shift for text in texts)


def test_a_cached_vector_is_the_single_text_vector_whatever_the_neighbours(
    make_embedder, tmp_path: Path
) -> None:
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    fresh = make_embedder(_Sensitive(), cache=False)
    alone = {text: _packed(fresh.embed_documents([text])[0]) for text in [*texts, "zz"]}
    assert _packed(fresh.embed_documents(texts)[1]) != alone["bb"]

    one = make_embedder(_Sensitive(), path=tmp_path / "one.db")
    stored = one.embed_documents(texts)
    read = make_embedder(_Sensitive(), path=tmp_path / "one.db").embed_documents(
        ["eeeee", "zz", "a"]
    )
    two = make_embedder(_Sensitive(), path=tmp_path / "two.db")
    reordered = two.embed_documents([*reversed(texts), "zz"])

    assert [_packed(v) for v in stored] == [alone[t] for t in texts]
    assert [_packed(v) for v in read] == [alone[t] for t in ("eeeee", "zz", "a")]
    assert [_packed(v) for v in reordered] == [alone[t] for t in [*reversed(texts), "zz"]]
    keys = [one._vector_cache.key(t) for t in texts]
    assert one._vector_cache.get_many(keys) == two._vector_cache.get_many(keys)


def test_an_empty_call_returns_an_empty_list_and_counts_nothing(make_embedder) -> None:
    model = _Model()

    assert make_embedder(model).embed_documents([]) == []
    assert model.calls == []
    assert embedding_cache_stats() == {"hits": 0, "misses": 0, "errors": 0, "stored": 0}


def test_with_the_cache_off_the_embedder_runs_the_model_every_time(make_embedder) -> None:
    model = _Model()
    embedder = make_embedder(model, cache=False)

    embedder.embed_documents(["alpha"])
    embedder.embed_documents(["alpha"])

    assert embedder._vector_cache is None
    assert len(model.calls) == 2
    assert embedding_cache_stats() == {"hits": 0, "misses": 0, "errors": 0, "stored": 0}


def test_the_stats_count_texts_stored_rows_and_reset(make_embedder) -> None:
    embedder = make_embedder(_Model())

    embedder.embed_documents(["a", "b", "a"])
    embedder.embed_documents(["a", "c"])

    assert embedding_cache_stats() == {"hits": 1, "misses": 4, "errors": 0, "stored": 3}
    reset_embedding_cache_stats()
    assert embedding_cache_stats() == {"hits": 0, "misses": 0, "errors": 0, "stored": 0}


_IDENTITY_CHANGES: dict[str, Callable[[pytest.MonkeyPatch], None]] = {
    "onnx hash": lambda mp: mp.setitem(LOCAL_MODEL_FILES[_MODEL_FILE], "sha256", "1" * 64),
    "tokenizer hash": lambda mp: mp.setitem(
        LOCAL_MODEL_FILES["tokenizer.json"], "sha256", "2" * 64
    ),
    "tokenizer config hash": lambda mp: mp.setitem(
        LOCAL_MODEL_FILES["tokenizer_config.json"], "sha256", "3" * 64
    ),
    "config hash": lambda mp: mp.setitem(LOCAL_MODEL_FILES["config.json"], "sha256", "4" * 64),
    "revision": lambda mp: mp.setitem(LOCAL_MODEL_SPEC, "revision", "0" * 40),
    "dimension": lambda mp: mp.setitem(LOCAL_MODEL_SPEC, "dim", 8),
    "pooling": lambda mp: mp.setitem(LOCAL_MODEL_SPEC, "pooling", "CLS"),
    "normalization": lambda mp: mp.setitem(LOCAL_MODEL_SPEC, "normalization", False),
    "token limit": lambda mp: mp.setattr(local_embedder, "MAX_SEQ_LEN", 128),
    "model name": lambda mp: mp.setattr(local_embedder, "LOCAL_MODEL_NAME", "other/model"),
}


def _key(tmp_path: Path) -> bytes:
    cache = EmbeddingCache(tmp_path / "k.db", local_embedder._cache_identity(), _WIDTH)
    key = cache.key("hello")
    cache.close()
    return key


@pytest.mark.parametrize("change", sorted(_IDENTITY_CHANGES))
def test_a_change_of_the_model_identity_changes_the_key(
    change: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _key(tmp_path)
    with monkeypatch.context() as patch:
        _IDENTITY_CHANGES[change](patch)
        assert _key(tmp_path) != before
    assert _key(tmp_path) == before


def test_another_model_hash_never_hits_the_file_of_the_first(
    make_embedder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_embedder(_Model()).embed_documents(["alpha"])
    monkeypatch.setitem(LOCAL_MODEL_FILES[_MODEL_FILE], "sha256", "1" * 64)
    model = _Model()

    make_embedder(model).embed_documents(["alpha"])

    assert model.calls == [(["alpha"], 1)]


def test_the_key_is_stable_and_length_prefixed(tmp_path: Path) -> None:
    def key(identity: list[str], text: str) -> bytes:
        cache = EmbeddingCache(tmp_path / "k.db", identity, 4)
        try:
            return cache.key(text)
        finally:
            cache.close()

    assert key(["model=m", "dim=4"], "hello").hex() == _GOLDEN_KEY
    assert key(["model=m", "dim=4"], "hello") == key(["model=m", "dim=4"], "hello")
    assert key(["model=m", "dim=4"], "hello") != key(["model=m", "dim=4"], "hello ")
    assert key(["ab", "c"], "t") != key(["a", "bc"], "t")
    assert key(["a"], "bt") != key(["ab"], "t")
    assert len(key(["a"], "\ud800")) == 32


def test_the_float32_round_trip_is_exact(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "v.db", ["id"], 8)
    tiny = float(np.float32(1e-45))
    original = {
        cache.key("a"): [
            float(x) for x in np.float32([0.1, -0.0, 1e-30, 3.4e38, tiny, 1.5, -2, 7])
        ],
        cache.key("b"): _vector("b", 8).tolist(),
    }
    cache.put_many(original)

    found = cache.get_many(list(original))

    assert {k: _packed(v) for k, v in found.items()} == {k: _packed(v) for k, v in original.items()}
    assert found == original
    cache.close()


def test_a_corrupt_file_falls_back_to_the_model_counts_errors_and_warns_once(
    make_embedder, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "vectors.db"
    path.write_bytes(b"this is not a database" * 200)
    model = _Model()
    embedder = make_embedder(model, path=path)

    with caplog.at_level(logging.WARNING, logger="memtrunk_memory"):
        first = embedder.embed_documents(["alpha"])
        second = embedder.embed_documents(["alpha"])

    assert first == second == [_vector("alpha").tolist()]
    assert len(model.calls) == 2
    assert embedding_cache_stats()["errors"] >= 2
    assert embedding_cache_stats()["stored"] == 0
    warnings = [r for r in caplog.records if "embedding cache failed" in r.getMessage()]
    assert len(warnings) == 1
    assert str(tmp_path) not in caplog.text


def test_a_path_with_no_possible_directory_falls_back_to_the_model(
    make_embedder, tmp_path: Path
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a directory")
    model = _Model()
    embedder = make_embedder(model, path=blocker / "sub" / "vectors.db")

    assert embedder.embed_documents(["alpha"]) == [_vector("alpha").tolist()]
    assert len(model.calls) == 1
    assert embedding_cache_stats()["errors"] >= 1


def test_a_stored_vector_of_the_wrong_size_is_a_miss_and_heals_on_the_next_store(
    tmp_path: Path,
) -> None:
    cache = EmbeddingCache(tmp_path / "v.db", ["id"], 4)
    key, good = cache.key("a"), [1.0, 2.0, 3.0, 4.0]
    cache.put_many({key: good})
    cache._connection().execute("UPDATE vectors SET vector = x'00'")

    assert cache.get_many([key]) == {}
    assert embedding_cache_stats()["errors"] == 1
    cache.put_many({key: good})

    assert cache.get_many([key]) == {key: good}
    assert cache.get_many([key]) == {key: good}
    assert embedding_cache_stats()["errors"] == 1
    cache.close()


def test_a_vector_of_the_wrong_length_does_not_fail_the_embed(
    make_embedder, tmp_path: Path
) -> None:
    class Short(_Model):
        def embed(self, texts: list[str], batch_size: int = 256) -> Iterator[np.ndarray]:
            yield from (np.zeros(3, dtype=np.float32) for _ in texts)

    assert make_embedder(Short()).embed_documents(["a"]) == [[0.0, 0.0, 0.0]]
    assert embedding_cache_stats()["errors"] == 1


@pytest.mark.parametrize("blocker", ["file in the way", "read-only directory"])
def test_the_warning_holds_the_reason_but_no_path(
    blocker: str, make_embedder, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    locked = tmp_path / "locked-parent"
    if blocker == "file in the way":
        locked.write_text("a file, not a directory")
        reason = "Not a directory"
    elif os.geteuid() == 0:
        pytest.skip("root ignores directory modes")
    else:
        locked.mkdir(mode=0o500)
        reason = "Permission denied"
    embedder = make_embedder(_Model(), path=locked / "sub" / "vectors.db")

    try:
        with caplog.at_level(logging.WARNING, logger="memtrunk_memory"):
            embedder.embed_documents(["alpha"])
    finally:
        locked.chmod(0o700)

    [message] = [
        r.getMessage() for r in caplog.records if "embedding cache failed" in r.getMessage()
    ]
    assert reason in message
    assert str(tmp_path) not in caplog.text and "locked-parent" not in caplog.text


def test_the_cache_file_and_its_directory_are_private_under_umask_022(tmp_path: Path) -> None:
    directory = tmp_path / "fresh"
    previous = os.umask(0o022)
    try:
        cache = EmbeddingCache(directory / "v.db", ["id"], 4)
        cache.put_many({cache.key("a"): [1.0, 2.0, 3.0, 4.0]})
    finally:
        os.umask(previous)

    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    present = [name for name in ("v.db", "v.db-wal", "v.db-shm") if (directory / name).exists()]
    assert "v.db" in present
    assert {name: stat.S_IMODE((directory / name).stat().st_mode) for name in present} == {
        name: 0o600 for name in present
    }
    cache.close()


@pytest.mark.parametrize("library", ["fastembed", "onnxruntime"])
def test_a_change_of_a_library_version_changes_the_key(
    library: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _key(tmp_path)
    real = importlib.metadata.version

    def version(name: str) -> str:
        return "9.9.9" if name == library else real(name)

    with monkeypatch.context() as patch:
        patch.setattr(importlib.metadata, "version", version)
        assert _key(tmp_path) != before
    assert _key(tmp_path) == before


def test_a_missing_library_gives_a_stable_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def version(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", version)

    assert _key(tmp_path) == _key(tmp_path)


def _count_loads(monkeypatch: pytest.MonkeyPatch, *, fail: bool = False) -> list[int]:
    loads: list[int] = []

    def load(cache_dir: Path, threads: int) -> _Model:
        loads.append(1)
        if fail:
            raise RuntimeError("the model does not load")
        return _Model()

    monkeypatch.setattr(local_embedder, "_load_model", load)
    return loads


def test_warm_loads_the_model_although_the_warm_up_text_is_cached(
    make_embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_embedder(_Model()).embed_query("warm up")
    cold = make_embedder(None)
    loads = _count_loads(monkeypatch)

    cold.warm()

    assert loads == [1] and cold._model is not None


def test_warm_raises_when_the_model_cannot_load_although_the_warm_up_text_is_cached(
    make_embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_embedder(_Model()).embed_query("warm up")
    cold = make_embedder(None)
    loads = _count_loads(monkeypatch, fail=True)

    with pytest.raises(LocalEmbedderUnavailable):
        cold.warm()

    assert loads == [1]
    assert cold.embed_query("warm up") == _vector("warm up").tolist()


def _service() -> Any:
    return service_module._Service(
        real_dir="unused", version="0", fingerprint="f", idle_seconds=60.0, send=lambda *a: None
    )


async def test_the_service_warm_up_loads_the_model_although_the_warm_up_text_is_cached(
    make_embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_embedder(_Model()).embed_query("warm up")
    cold = make_embedder(None)
    loads = _count_loads(monkeypatch)
    monkeypatch.setattr(hooks_cli, "_drop_uncached_model", lambda *, announce: None)
    monkeypatch.setattr(service_module, "get_embedder", lambda: cold)
    service = _service()

    await service.warm()

    assert loads == [1] and service.model_loaded


async def test_the_service_warm_up_fails_when_the_model_cannot_load_although_the_text_is_cached(
    make_embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_embedder(_Model()).embed_query("warm up")
    cold = make_embedder(None)
    loads = _count_loads(monkeypatch, fail=True)
    monkeypatch.setattr(hooks_cli, "_drop_uncached_model", lambda *, announce: None)
    monkeypatch.setattr(service_module, "get_embedder", lambda: cold)
    service = _service()

    with pytest.raises(service_module._StartFailed):
        await service.warm()

    assert loads == [1] and not service.model_loaded


async def test_the_hook_warm_up_loads_the_model_although_the_warm_up_text_is_cached(
    make_embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_embedder(_Model()).embed_query("warm up")
    cold = make_embedder(None)
    loads = _count_loads(monkeypatch)
    dropped: list[int] = []
    monkeypatch.setattr(hooks_cli, "get_embedder", lambda: cold)
    monkeypatch.setattr(hooks_cli, "_drop_model", lambda: dropped.append(1))

    await hooks_cli._lexical_unless_ready(5.0)

    assert loads == [1] and dropped == []


async def test_the_hook_warm_up_drops_the_model_when_it_cannot_load_although_the_text_is_cached(
    make_embedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_embedder(_Model()).embed_query("warm up")
    cold = make_embedder(None)
    loads = _count_loads(monkeypatch, fail=True)
    dropped: list[int] = []
    monkeypatch.setattr(hooks_cli, "get_embedder", lambda: cold)
    monkeypatch.setattr(hooks_cli, "_drop_model", lambda: dropped.append(1))

    await hooks_cli._lexical_unless_ready(5.0)

    assert loads == [1] and dropped == [1]


def test_build_local_embedder_turns_the_cache_off_for_a_path_that_is_not_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setenv("HOME", "relative-home")

    with caplog.at_level(logging.WARNING, logger="memtrunk_memory"):
        built = [
            build_local_embedder(str(tmp_path / "models"), 1, configured)
            for configured in ("vectors.db", "~/vectors.db")
        ]

    assert all(embedder is not None and embedder._vector_cache is None for embedder in built)
    warnings = [r for r in caplog.records if "embedding cache is off" in r.getMessage()]
    assert len(warnings) == 2
    assert "vectors.db" not in caplog.text


_WORKER = """
import json, sys
from pathlib import Path
from memtrunk_memory.clients.embedding_cache import EmbeddingCache, embedding_cache_stats

path, worker = Path(sys.argv[1]), int(sys.argv[2])
cache = EmbeddingCache(path, ["id=1"], 4)
keys = [cache.key(f"shared-{i}") for i in range(200)]
keys += [cache.key(f"own-{worker}-{i}") for i in range(200)]
sys.stdout.write("ready\\n")
sys.stdout.flush()
sys.stdin.readline()
for start in range(0, len(keys), 20):
    chunk = keys[start : start + 20]
    cache.put_many({key: [float(key[0]), float(key[1]), 1.0, 2.0] for key in chunk})
    cache.get_many(chunk)
sys.stdout.write("stats " + json.dumps(embedding_cache_stats()) + "\\n")
cache.close()
"""


def test_six_processes_that_start_together_on_a_new_file_count_no_error(tmp_path: Path) -> None:
    """Every worker opens its first connection after the same release, so the one-time setup of
    the new file runs in all of them at once. SQLite answers BUSY to a journal mode change at
    once, so the setup must retry."""
    numbers = range(1, 7)
    path = tmp_path / "shared" / "vectors.db"
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(path), str(number)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for number in numbers
    ]
    try:
        for worker in workers:
            assert worker.stdout is not None
            line = worker.stdout.readline()
            assert line.strip() == "ready", worker.stderr.read() if worker.stderr else line
        for worker in workers:
            assert worker.stdin is not None
            worker.stdin.write("go\n")
            worker.stdin.flush()
        outputs = [worker.communicate(timeout=120) for worker in workers]
    finally:
        for worker in workers:
            worker.kill()
    stats = [
        json.loads(line.removeprefix("stats "))
        for out, _ in outputs
        for line in out.splitlines()
        if line.startswith("stats ")
    ]
    assert [w.returncode for w in workers] == [0] * 6, outputs
    assert [s["errors"] for s in stats] == [0] * 6
    assert sum(s["stored"] for s in stats) == 200 + 6 * 200

    cache = EmbeddingCache(path, ["id=1"], 4)
    texts = [f"shared-{i}" for i in range(200)]
    texts += [f"own-{number}-{i}" for number in numbers for i in range(200)]
    keys = [cache.key(text) for text in texts]
    found = cache.get_many(keys)
    assert sorted(found) == sorted(keys)
    assert all(found[key] == [float(key[0]), float(key[1]), 1.0, 2.0] for key in keys)
    cache.close()


def test_build_local_embedder_turns_the_cache_on_only_for_a_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())

    off = build_local_embedder(str(tmp_path / "models"), 1, "")
    on = build_local_embedder(str(tmp_path / "models"), 1, str(tmp_path / "v.db"))

    assert off is not None and off._vector_cache is None
    assert on is not None and on._vector_cache is not None
    on._vector_cache.close()


def test_the_setting_reaches_the_embedder_that_get_embedder_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("MEMORY_EMBEDDING_CACHE_PATH", str(tmp_path / "v.db"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    reset_settings_caches()

    embedder = embedder_client.get_embedder()

    assert isinstance(embedder, LocalEmbedder) and embedder._vector_cache is not None
    embedder._vector_cache.close()


_REAL_CACHE_DIR = Path(
    os.environ.get("MEMORY_LOCAL_EMBEDDER_CACHE_DIR") or "~/.memtrunk/models"
).expanduser()
_REAL_TEXTS = [
    "ok",
    "The cat sat on the mat.",
    "Alice moved to Berlin in 2019.",
    "Where is the nearest pharmacy?",
    "Rust",
    "He never replied.",
    "Paris is the capital of France.",
    "Dinner at seven, then a walk by the river.",
]


@pytest.mark.skipif(
    importlib.util.find_spec("fastembed") is None
    or not local_embedder.model_cached(_REAL_CACHE_DIR)
    or not local_embedder.cache_verified(_REAL_CACHE_DIR),
    reason="needs fastembed and the pinned model in a verified model cache, never downloads",
)
def test_real_model_cached_vectors_equal_the_single_text_vectors_bit_for_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached vector equals, bit for bit, the vector of the same text embedded alone with the
    cache off. The order and the neighbours of the texts change no stored vector. The vector of a
    text in a batch of 8 differs from it (see ``embedding_cache.py``), and this test does not
    assert anything about batch vectors."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    fresh = LocalEmbedder(_REAL_CACHE_DIR, 1)
    alone = {text: _packed(fresh.embed_documents([text])[0]) for text in [*_REAL_TEXTS, "extra"]}
    expected = [alone[text] for text in _REAL_TEXTS]
    one, two = tmp_path / "one.db", tmp_path / "two.db"
    storing = LocalEmbedder(_REAL_CACHE_DIR, 1, one)
    storing._model = fresh._model

    stored = storing.embed_documents(_REAL_TEXTS)
    assert embedding_cache_stats() == {"hits": 0, "misses": 8, "errors": 0, "stored": 8}

    def refuse(*args: Any) -> None:
        raise AssertionError("the model loaded")

    monkeypatch.setattr(local_embedder, "_load_model", refuse)
    reading = LocalEmbedder(_REAL_CACHE_DIR, 1, one)
    hit = reading.embed_documents(list(reversed(_REAL_TEXTS)))

    assert [_packed(v) for v in stored] == expected
    assert [_packed(v) for v in hit] == expected[::-1]
    assert embedding_cache_stats()["hits"] == 8

    other_order = LocalEmbedder(_REAL_CACHE_DIR, 1, two)
    other_order._model = fresh._model
    shuffled = [*_REAL_TEXTS[4:], "extra", *_REAL_TEXTS[:4]]
    assert [_packed(v) for v in other_order.embed_documents(shuffled)] == [
        alone[text] for text in shuffled
    ]
    keys = [storing._vector_cache.key(text) for text in _REAL_TEXTS]
    assert storing._vector_cache.get_many(keys) == other_order._vector_cache.get_many(keys)

    monkeypatch.setitem(LOCAL_MODEL_FILES["tokenizer.json"], "sha256", "2" * 64)
    other = LocalEmbedder(_REAL_CACHE_DIR, 1, one)
    cache = other._vector_cache
    assert cache is not None
    assert cache.get_many([cache.key(text) for text in _REAL_TEXTS]) == {}
    for embedder in (storing, reading, other_order, other):
        assert embedder._vector_cache is not None
        embedder._vector_cache.close()
