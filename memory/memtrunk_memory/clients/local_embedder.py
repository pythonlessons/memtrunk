"""In-process embedder for the provider ``local``.

It runs the model of the embedder service through fastembed inside this process, so the stored
vectors and the model name equal the ones the service produces. This package cannot import the
service, so the registry entry, the tokenizer limit and the ONNX options below are copies of
``embedder/embedder_service/models.py``. ``embedder/tests/test_local_embedder_parity.py`` fails
when the copy drifts.

``fastembed`` is an optional extra (``memtrunk-memory[local]``), so every import of it sits inside
a function. The model loads on the first embed call, on the thread that makes the call. That call
blocks until the load ends. A caller that sets a deadline stops the wait, but not the thread.

Integrity: the provider pins the SHA-256 of each file that the load reads and checks it before
every load, for a cached file and for a new download. A file that differs is never loaded. The
check protects against a damaged or half-written file, a file planted by another user, and a
download that returns other bytes. It does not protect against a process that runs as the same
user and can write the cache, because that process can run any code as the user. A stamp file in
the cache skips the hash of a file whose size, modification time and inode did not change since
the last check. The stamp is only as trustworthy as the cache directory, which the provider
creates for the user alone and refuses to use when another user can write to it. When another user
can enter the cache root, the provider also refuses any directory or file below it that another
user can write, because that user could replace a file by rename or change it in place and then
restore its modification time. A cache root that only its owner can enter needs no such check.

``ensure_model`` downloads and checks the files without loading the model, so that an install
step can do the download before the first embed call.

An opt-in embedding cache (``MEMORY_EMBEDDING_CACHE_PATH``, see ``embedding_cache.py``) answers
``embed_documents`` for a text that it holds, without the model. A call whose texts are all in the
cache never loads the model.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any, Final, TypedDict
from urllib.parse import urlsplit

from ..shared.platform.logs import logger
from ..shared.runtime_config import get_settings
from .embedding_cache import EmbeddingCache

# ONNX Runtime reads this switch when it is imported. Without it, the import writes a device id
# and a queue of usage events under the home directory. A non-empty value that the user set stays.
if not os.environ.get("ORT_DISABLE_TELEMETRY"):
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"


class _ModelSpec(TypedDict):
    hf: str
    revision: str
    model_file: str
    dim: int
    pooling: str
    normalization: bool


class _PinnedFile(TypedDict):
    sha256: str
    size: int


LOCAL_MODEL_NAME: Final = "hotchpotch/bekko-embedding-v1-a25m-quint8"
LOCAL_MODEL_SPEC: Final[_ModelSpec] = {
    "hf": "hotchpotch/bekko-embedding-v1-a25m",
    "revision": "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c",
    "model_file": "onnx/model_quint8_avx2_not_recommended.onnx",
    "dim": 384,
    "pooling": "MEAN",
    "normalization": True,
}
LOCAL_MODEL_FILES: Final[dict[str, _PinnedFile]] = {
    "onnx/model_quint8_avx2_not_recommended.onnx": {
        "sha256": "0048a14dfdc9adc105920810e4faa467ce66b5311f863ebb5e22cf4842e09c3b",
        "size": 124034810,
    },
    "tokenizer.json": {
        "sha256": "8bd47075711f75a143d1b78e01a41cc65c1c591b00d3cfeffc23db07adce1392",
        "size": 34363442,
    },
    "tokenizer_config.json": {
        "sha256": "2ee40d1066ac855e1ea38ac422dbe1f3ddf84c9d415e79272adce569668f3de4",
        "size": 46634,
    },
    "config.json": {
        "sha256": "1719a7afae7032fd3b1320af2673740a17ac5fa7e6a12bb5b09e2611bfe8305a",
        "size": 1749,
    },
    "special_tokens_map.json": {
        "sha256": "6e3204c5a4004719c185007a745d1940471a6fb02521cfa0a00306dbb6bc5903",
        "size": 1051,
    },
}
MAX_SEQ_LEN: Final = 256
ONNX_BATCH_SIZE: Final = 8
RETRY_COOLDOWN_SEC = 60.0
_DOWNLOAD_MEGABYTES: Final = round(sum(f["size"] for f in LOCAL_MODEL_FILES.values()) / 1_000_000)
MODEL_FETCH_HINT: Final = f"Run: memtrunk model fetch (downloads about {_DOWNLOAD_MEGABYTES} MB)"
_DEFAULT_ENDPOINT: Final = "https://huggingface.co"
_STAMP_NAME: Final = "pinned-files-verified.json"
_REPO_DIR: Final = f"models--{LOCAL_MODEL_SPEC['hf'].replace('/', '--')}"
_NO_HOME: Final = (
    "MEMORY_EMBEDDING_PROVIDER=local has no home directory. "
    "Set MEMORY_LOCAL_EMBEDDER_CACHE_DIR to an absolute path."
)
_REMEDY: Final = f"Remove the directory {_REPO_DIR} inside it and run again."


class LocalEmbedderUnavailable(RuntimeError):
    """The model cannot load now. Callers treat it as an outage and keep recall lexical."""


class LocalModelError(RuntimeError):
    """A problem with the model files that the user can fix. The message is one printable line."""


def _library_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def _cache_identity() -> tuple[str, ...]:
    """Every fact of the model that changes a vector. The cache key hashes these fields."""
    spec = LOCAL_MODEL_SPEC
    return (
        f"model={LOCAL_MODEL_NAME}",
        f"hf={spec['hf']}",
        f"revision={spec['revision']}",
        *(f"sha256:{rel}={pin['sha256']}" for rel, pin in LOCAL_MODEL_FILES.items()),
        f"dim={spec['dim']}",
        f"max_seq_len={MAX_SEQ_LEN}",
        f"pooling={spec['pooling']}",
        f"normalization={spec['normalization']}",
        "batching=single",
        f"fastembed={_library_version('fastembed')}",
        f"onnxruntime={_library_version('onnxruntime')}",
    )


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


def _endpoint() -> str:
    """The download endpoint without credentials, path or query."""
    parts = urlsplit(os.environ.get("HF_ENDPOINT") or _DEFAULT_ENDPOINT)
    return f"{parts.scheme}://{parts.hostname}" + (f":{parts.port}" if parts.port else "")


def resolve_cache_dir(configured: str) -> Path:
    """The absolute cache directory. ``~`` needs a home directory. With no home, or with a
    relative one, raise ``LocalModelError``, never a path relative to the working directory."""
    try:
        path = Path(configured).expanduser()
    except RuntimeError as exc:
        raise LocalModelError(_NO_HOME) from exc
    if not path.is_absolute():
        raise LocalModelError(_NO_HOME)
    return path


def _check_cache_dir(cache_dir: Path) -> None:
    """Refuse a cache that another user owns or can write to, and, when another user can enter it,
    any path below it that another user can write. POSIX only."""
    if sys.platform == "win32" or not cache_dir.exists():
        return
    info = cache_dir.stat()
    if info.st_uid != os.getuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise LocalModelError(
            f"refusing the model cache {cache_dir}: another user owns it or can write to it "
            f"(mode {stat.S_IMODE(info.st_mode):04o}). Run chmod go-w on it, or set "
            "MEMORY_LOCAL_EMBEDDER_CACHE_DIR to a directory that only you can write."
        )
    if not info.st_mode & (stat.S_IXGRP | stat.S_IXOTH):
        return
    top = cache_dir / _REPO_DIR
    for directory, dirs, files in os.walk(top):
        for name in ("", *dirs, *files):
            path = Path(directory, name)
            mode = path.lstat().st_mode
            if not stat.S_ISLNK(mode) and mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise LocalModelError(
                    f"refusing {path} in the model cache {cache_dir}: another user can enter the "
                    f"cache and write to this path (mode {stat.S_IMODE(mode):04o}). Run chmod -R "
                    f"go-w on {top}, or chmod 700 on {cache_dir}."
                )


def _download(cache_dir: Path) -> None:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - optional extra

    offline = _offline()
    if not offline:
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        sys.stderr.write(
            f"memtrunk: downloading the embedding model {LOCAL_MODEL_NAME} (about "
            f"{_DOWNLOAD_MEGABYTES} MB) from {_endpoint()} to {cache_dir}. "
            "Set HF_HUB_OFFLINE=1 to stop downloads.\n"
        )
    snapshot_download(
        repo_id=LOCAL_MODEL_SPEC["hf"],
        revision=LOCAL_MODEL_SPEC["revision"],
        cache_dir=str(cache_dir),
        allow_patterns=list(LOCAL_MODEL_FILES),
        local_files_only=offline,
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_stamp(cache_dir: Path) -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError):
        stamp = json.loads((cache_dir / _STAMP_NAME).read_text())
        if isinstance(stamp, dict):
            return stamp
    return {}


def _verify(cache_dir: Path, snapshot: Path) -> None:
    """Raise ``LocalModelError`` unless each pinned file has its pinned SHA-256. A file whose
    size, modification time and inode match the stamp of an earlier check skips the hash."""
    stamp = _read_stamp(cache_dir)
    verified: dict[str, list[Any]] = {}
    for rel, pin in LOCAL_MODEL_FILES.items():
        path = snapshot / rel
        info = path.stat()
        seen = [pin["sha256"], info.st_size, info.st_mtime_ns, info.st_ino]
        if stamp.get(rel) != seen and (
            info.st_size != pin["size"] or _sha256(path) != pin["sha256"]
        ):
            raise LocalModelError(
                f"{rel} in the model cache {cache_dir} does not match its pinned SHA-256 and is "
                f"not loaded. {_REMEDY}"
            )
        verified[rel] = seen
    if verified != stamp:
        with contextlib.suppress(OSError):
            partial = cache_dir / f"{_STAMP_NAME}.partial"
            partial.write_text(json.dumps(verified))
            os.replace(partial, cache_dir / _STAMP_NAME)


def _snapshot_dir(cache_dir: Path) -> Path:
    return cache_dir / _REPO_DIR / "snapshots" / LOCAL_MODEL_SPEC["revision"]


def model_cached(cache_dir: Path) -> bool:
    """True when every pinned file exists in the snapshot directory of the pinned revision. It
    checks that the files exist and does not hash them. It never touches the network."""
    snapshot = _snapshot_dir(cache_dir)
    return all((snapshot / rel).is_file() for rel in LOCAL_MODEL_FILES)


def cache_verified(cache_dir: Path) -> bool:
    """True when the stamp of an earlier check lists every pinned file with its pinned SHA-256, and
    each file still has the size, modification time and inode of that check. It hashes nothing, so
    it is cheap. A file changed after the stamp, or a stamp that was never written, gives False."""
    stamp = _read_stamp(cache_dir)
    snapshot = _snapshot_dir(cache_dir)
    try:
        return all(
            stamp.get(rel)
            == [
                pin["sha256"],
                (info := (snapshot / rel).stat()).st_size,
                info.st_mtime_ns,
                info.st_ino,
            ]
            for rel, pin in LOCAL_MODEL_FILES.items()
        )
    except OSError:
        return False


def configured_model_verified() -> bool:
    """``cache_verified`` for the configured model cache."""
    try:
        return cache_verified(resolve_cache_dir(get_settings().memory_local_embedder_cache_dir))
    except LocalModelError:
        return False


def configured_model_cached() -> bool:
    """True when the configured model cache holds the model. It checks that the files exist, loads
    nothing and never touches the network. A cache directory that cannot be resolved holds none."""
    try:
        return model_cached(resolve_cache_dir(get_settings().memory_local_embedder_cache_dir))
    except LocalModelError:
        return False


def _verified_snapshot(cache_dir: Path) -> str:
    """The snapshot directory of the pinned revision, after every pinned file passed the check.
    A missing file downloads first, unless ``HF_HUB_OFFLINE`` forbids the network."""
    _check_cache_dir(cache_dir)
    snapshot = _snapshot_dir(cache_dir)
    if not model_cached(cache_dir):
        _download(cache_dir)
        if missing := next(
            (rel for rel in LOCAL_MODEL_FILES if not (snapshot / rel).is_file()), ""
        ):
            raise LocalModelError(
                f"{missing} is missing from the model cache {cache_dir}. Run again with network "
                f"access (HF_HUB_OFFLINE unset). Or remove the directory {_REPO_DIR} inside it "
                "and run again."
            )
    _verify(cache_dir, snapshot)
    return str(snapshot)


def _normalize_tokenizer_padding(model: Any) -> None:
    """Clamp truncation to ``MAX_SEQ_LEN`` and turn a fixed-length padding strategy into
    BatchLongest, exactly as the service does. Fail-open: a failure keeps the default behavior."""
    try:
        tokenizer = model.model.tokenizer
        padding = tokenizer.padding
        tokenizer.enable_truncation(max_length=MAX_SEQ_LEN)
        if not padding or padding.get("length") is None:
            return
        tokenizer.enable_padding(
            pad_id=padding.get("pad_id", 0),
            pad_token=padding.get("pad_token", "[PAD]"),
            direction=padding.get("direction", "right"),
            pad_type_id=padding.get("pad_type_id", 0),
        )
    except Exception as exc:
        logger.warn(f"[memory] local embedder tokenizer setup failed: {type(exc).__name__}")


def _load_model(cache_dir: Path, threads: int) -> Any:
    from fastembed import TextEmbedding  # noqa: PLC0415 - optional extra
    from fastembed.common.model_description import ModelSource, PoolingType  # noqa: PLC0415

    spec = LOCAL_MODEL_SPEC
    if not any(
        (m["model"] if isinstance(m, dict) else m.model) == LOCAL_MODEL_NAME
        for m in TextEmbedding.list_supported_models()
    ):
        TextEmbedding.add_custom_model(
            model=LOCAL_MODEL_NAME,
            pooling=PoolingType[spec["pooling"]],
            normalization=spec["normalization"],
            sources=ModelSource(hf=spec["hf"]),
            dim=spec["dim"],
            model_file=spec["model_file"],
        )
    model = TextEmbedding(
        LOCAL_MODEL_NAME,
        cache_dir=str(cache_dir),
        enable_cpu_mem_arena=False,
        specific_model_path=_verified_snapshot(cache_dir),
        threads=threads or None,
    )
    _normalize_tokenizer_padding(model)
    return model


class LocalEmbedder:
    """Embedder over fastembed's ONNX ``TextEmbedding``, loaded lazily and shared by all threads.

    A failed load is remembered for ``RETRY_COOLDOWN_SEC``. Calls inside that time raise
    ``LocalEmbedderUnavailable`` at once, so a missing network never repeats the load on every
    recall. Queries and passages take the same path, as in the service ``/embed`` endpoint.
    ``threads`` caps the ONNX Runtime thread pool, and 0 leaves it uncapped. ``embedding_cache_path``
    turns on the vector cache. ``embed_documents`` then embeds each text that the cache lacks alone,
    as a batch of one, because a vector depends on its batch neighbours (see ``embedding_cache.py``).
    """

    def __init__(
        self, cache_dir: Path, threads: int = 0, embedding_cache_path: Path | None = None
    ) -> None:
        self._cache_dir = cache_dir
        self._threads = threads
        self._vector_cache = (
            EmbeddingCache(embedding_cache_path, _cache_identity(), LOCAL_MODEL_SPEC["dim"])
            if embedding_cache_path is not None
            else None
        )
        self._lock = threading.Lock()
        self._model: Any = None
        self._retry_at = 0.0

    @property
    def cached(self) -> bool:
        """True when the model files are in the cache, so a load needs no download."""
        return model_cached(self._cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if (cache := self._vector_cache) is None:
            return self._embed(texts)
        keys = [cache.key(text) for text in texts]
        vectors = cache.get_many(keys)
        if missing := {
            key: text for key, text in zip(keys, texts, strict=True) if key not in vectors
        }:
            fresh = {key: self._embed([text], 1)[0] for key, text in missing.items()}
            cache.put_many(fresh)
            vectors |= fresh
        return [list(vectors[key]) for key in keys]

    def _embed(self, texts: list[str], batch_size: int = ONNX_BATCH_SIZE) -> list[list[float]]:
        return [vec.tolist() for vec in self._loaded().embed(texts, batch_size=batch_size)]

    def warm(self) -> None:
        """Load and verify the model now. A vector cache never answers for this call, so a model
        that cannot load raises ``LocalEmbedderUnavailable`` even when every text is cached."""
        self._loaded()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _loaded(self) -> Any:
        if (model := self._model) is not None:
            return model
        with self._lock:
            if self._model is not None:
                return self._model
            if (wait := self._retry_at - time.monotonic()) > 0:
                raise LocalEmbedderUnavailable(
                    f"model load failed earlier, next try in {wait:.0f} s"
                )
            try:
                self._model = _load_model(self._cache_dir, self._threads)
            except Exception as exc:
                self._retry_at = time.monotonic() + RETRY_COOLDOWN_SEC
                detail = (
                    str(exc)
                    if isinstance(exc, LocalModelError)
                    else f"{type(exc).__name__}: {next(iter(str(exc).splitlines()), '')[:200]}"
                )
                logger.warn(
                    f"[memory] local embedder cannot load its model, recall stays lexical: {detail}"
                )
                raise LocalEmbedderUnavailable(f"model load failed: {type(exc).__name__}") from exc
            return self._model


def ensure_model(cache_dir: Path | None = None) -> Path:
    """Download the pinned files that the cache lacks, check every one, write the stamp and return
    the snapshot directory. It prints the first-use line when it downloads and never imports
    ``fastembed``. ``cache_dir`` defaults to ``MEMORY_LOCAL_EMBEDDER_CACHE_DIR``.

    A problem that the user can fix raises ``LocalModelError`` with a one-line message. A network
    failure raises the error of the download library."""
    if cache_dir is None:
        cache_dir = resolve_cache_dir(get_settings().memory_local_embedder_cache_dir)
    return Path(_verified_snapshot(cache_dir))


def build_local_embedder(
    configured_cache_dir: str, threads: int = 0, configured_embedding_cache_path: str = ""
) -> LocalEmbedder | None:
    """The embedder for ``MEMORY_EMBEDDING_PROVIDER=local``, or None with one error line when the
    optional ``fastembed`` package is missing or no cache directory can be resolved. It loads
    nothing: the first embed call does. An empty ``configured_embedding_cache_path`` leaves the
    vector cache off. A path that cannot resolve turns it off with one warning."""
    if importlib.util.find_spec("fastembed") is None:
        logger.error(
            "[memory] MEMORY_EMBEDDING_PROVIDER=local needs the fastembed package: install "
            "memtrunk-memory[local]. Recall stays lexical."
        )
        return None
    try:
        cache_dir = resolve_cache_dir(configured_cache_dir)
    except LocalModelError as exc:
        logger.error(f"[memory] {exc} Recall stays lexical.")
        return None
    embedding_cache_path = None
    if configured_embedding_cache_path:
        try:
            resolved = Path(configured_embedding_cache_path).expanduser()
        except RuntimeError:
            resolved = None
        if resolved is not None and resolved.is_absolute():
            embedding_cache_path = resolved
        else:
            logger.warn(
                "[memory] MEMORY_EMBEDDING_CACHE_PATH is not an absolute path and has no home "
                "directory to expand, so the embedding cache is off"
            )
    return LocalEmbedder(cache_dir, threads, embedding_cache_path)
