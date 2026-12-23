"""On-device embedding + reranking models for the standalone embedder app.

The model-construction code that only ever runs inside the sidecar. The gateway keeps
only the HTTP client (`RemoteEmbedder`/`RemoteReranker`) + fakes; this module
owns the real ONNX models.

Two provider seams behind the Embedder/Reranker protocols, selected via config
(`memory_embedding_provider` / `memory_reranker_provider`):

  - "onnx" -> fastembed (real on-device models via onnxruntime; lazily imported
    so the module always imports cleanly without fastembed installed — the
    fake-path test suite relies on this).
  - "fake" -> deterministic hashing-trick / lexical-overlap doubles, no download.
  - "none" -> disabled; factories return `None`.

A model that fails to load is fail-open: the factories catch the failure and return
`None` rather than raising. A model name that the license gate refuses is not a load
failure. It raises `ModelConfigError` so that the service fails at startup.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from .config import get_settings
from .logging_ import logger
from .runtime_overrides import (
    effective_reranker_provider,
    onnx_batch_size,
    reranker_override,
    set_reranker_override,
)

# ONNX Runtime reads this switch when it is imported. Without it, the import writes a device id
# and a queue of usage events under the home directory. A non-empty value that the user set stays.
if not os.environ.get("ORT_DISABLE_TELEMETRY"):
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[float]: ...


_WORD_RE = re.compile(r"\w+")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_MODEL_RETRY_COOLDOWN_SEC = 5.0


def _onnx_kwargs() -> dict[str, Any]:
    """Shared fastembed construction kwargs for both `TextEmbedding` and
    `TextCrossEncoder` (they take the same `threads`/`providers` seam):

      - `enable_cpu_mem_arena`: always `False`, unconditionally. The ONNX-Runtime
        CPU BFC arena extends across inferences and never releases memory back
        to the OS, so RSS climbs unbounded under sustained load until the
        container hits its cgroup cap and OOMs; disabling it trades a little
        per-inference allocator overhead for bounded RSS. Applies to every
        session built through this seam — the embedder and the single reranker
        (`_construct_reranker`, which has no cascade). `enable_cpu_mem_arena` is also the
        ONLY arena knob reachable here: fastembed only threads through the kwargs listed in
        `OnnxModel.EXPOSED_SESSION_OPTIONS` (`fastembed/common/onnx_model.py`),
        which does not include `arena_extend_strategy` — so that finer-grained
        alternative isn't an option through this seam.
      - `threads`: intra/inter-op ONNX pool size when `memory_onnx_threads > 0`,
        else omitted (onnxruntime sizes its own pool — one thread per core).
      - `providers`: `["CUDAExecutionProvider", "CPUExecutionProvider"]` when
        `memory_onnx_cuda` is set (GPU offload box), else omitted (CPU-only, the
        default for every real deployment target). Listing CPU as the second
        provider makes onnxruntime fall back per-node instead of failing when a
        node has no CUDA kernel.
    """
    settings = get_settings()
    kwargs: dict[str, Any] = {"enable_cpu_mem_arena": False}
    if settings.memory_onnx_threads and settings.memory_onnx_threads > 0:
        kwargs["threads"] = settings.memory_onnx_threads
    if settings.memory_onnx_cuda:
        kwargs["providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return kwargs


# --- fake (deterministic, test-only) ------------------------------------------


def _hash_bucket(word: str, dim: int) -> int:
    digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


class FakeEmbedder:
    """Deterministic hashing-trick bag-of-words embedder — no download, no ML.

    The same input text always produces the same vector, and texts sharing words
    land closer in cosine space than unrelated texts — all the test suite needs
    from a "sane" embedding double.
    """

    def __init__(self, dim: int) -> None:
        self._dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for word in _WORD_RE.findall(text.lower()):
            vec[_hash_bucket(word, self._dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeReranker:
    """Deterministic lexical-overlap reranker double: score = shared word count."""

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        q_words = set(_WORD_RE.findall(query.lower()))
        return [float(len(q_words & set(_WORD_RE.findall(d.lower())))) for d in documents]


# --- onnx (fastembed, real on-device models) ----------------------------------


# Custom embedding models not in fastembed's registry, loadable by setting
# MEMORY_EMBEDDING_MODEL to the key. Every key needs a row in ALLOWED_MODELS below.
# Xenova's ONNX export of MiniLM ships an int8-quantized graph (~23 MB vs 90 MB
# fp32; mean-pooled + normalized, dim 384 — same output contract).
_CUSTOM_EMBEDDING_MODELS: dict[str, dict[str, Any]] = {
    "Xenova/all-MiniLM-L6-v2-int8": {
        "hf": "Xenova/all-MiniLM-L6-v2",
        "revision": "751bff37182d3f1213fa05d7196b954e230abad9",
        "model_file": "onnx/model_quantized.onnx",
        "dim": 384,
        "pooling": "MEAN",
        "normalization": True,
    },
    # The quint8 export is the only Bekko variant that fits the embedder memory
    # budget. It is the default embedding model.
    "hotchpotch/bekko-embedding-v1-a25m-quint8": {
        "hf": "hotchpotch/bekko-embedding-v1-a25m",
        "revision": "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c",
        "model_file": "onnx/model_quint8_avx2_not_recommended.onnx",
        "dim": 384,
        "pooling": "MEAN",
        "normalization": True,
    },
}


# fastembed reads an absent config.json or special_tokens_map.json as empty. A partial snapshot
# would then load with other token settings and no error.
_TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def _resolve_pinned_hf_snapshot(spec: Mapping[str, Any], cache_dir: str) -> str:
    """Resolve an immutable commit-SHA snapshot directory for a custom HF model."""
    revision = spec.get("revision")
    if not isinstance(revision, str) or not _COMMIT_SHA_RE.match(revision):
        raise ValueError(f"HF revision must be a 40-char commit SHA, got {revision!r}")
    hf_repo = str(spec["hf"])
    model_file = str(spec["model_file"])
    local_snapshot = Path(cache_dir) / f"models--{hf_repo.replace('/', '--')}" / "snapshots" / revision
    required = (model_file, *_TOKENIZER_FILES)
    if all((local_snapshot / name).is_file() for name in required):
        return str(local_snapshot)

    # Lazy import keeps huggingface_hub off module-import path and respects offline tests.
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    local_only = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
    snapshot = Path(
        snapshot_download(
            repo_id=hf_repo,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=[model_file, f"{model_file}_data", "*.json", "*.txt", "onnx/*.json"],
            local_files_only=local_only,
        )
    )
    # With the hub offline or down, huggingface_hub can return a partial local folder.
    if absent := [name for name in required if not (snapshot / name).is_file()]:
        raise FileNotFoundError(f"the snapshot of {hf_repo} has no {', '.join(absent)}")
    return str(snapshot)


def _register_custom_embedding_model(name: str) -> None:
    from fastembed import TextEmbedding  # noqa: PLC0415
    from fastembed.common.model_description import (  # noqa: PLC0415
        ModelSource,
        PoolingType,
    )

    spec = _CUSTOM_EMBEDDING_MODELS[name]
    if any(
        (m["model"] if isinstance(m, dict) else m.model) == name
        for m in TextEmbedding.list_supported_models()
    ):
        return  # already registered this process
    TextEmbedding.add_custom_model(
        model=name,
        pooling=PoolingType[spec["pooling"]],
        normalization=spec["normalization"],
        sources=ModelSource(hf=spec["hf"]),
        dim=spec["dim"],
        model_file=spec["model_file"],
    )


def _normalize_tokenizer_padding(model: Any) -> None:
    """Bound the embedder tokenizer's sequence width, and undo any fixed-length
    padding strategy a custom-registered tokenizer.json ships with — e.g.
    Xenova/all-MiniLM-L6-v2-int8's shipped config pins
    `padding: {"strategy": {"Fixed": 128}}`.

    fastembed's `load_tokenizer` (`fastembed/common/preprocessor_utils.py`)
    unconditionally forces truncation to 512 but only sets padding
    `if not tokenizer.padding` — so a shipped fixed-length strategy survives
    untouched. Any text past that fixed length then comes back UNPADDED, so a
    batch mixing longer and shorter texts produces ragged per-text `ids` and
    `np.array([e.ids for e in encoded])` raises "setting an array element
    with a sequence" at embed time (natively-supported fastembed models ship
    `padding: null` and never hit this).

    Two independent, fail-open adjustments:

    1. Truncation clamp: re-arm truncation to
       `settings.embedder_max_seq_len` (default 256), OVERRIDING fastembed's
       512 loader default. `tokenizers` truncates BEFORE it pads, so every
       encoding is <=N and BatchLongest then pads to <=N — the transient embed
       tensor width can never exceed N, which bounds peak RSS. Applied before
       the padding early-return so BatchLongest- and fixed-shipping models are
       clamped alike; `enable_truncation` leaves the padding config untouched,
       so it never weakens the ragged-batch fix below. Embedder-only: the
       reranker never runs through this function (it needs longer sequences).
    2. Padding normalization: re-enabling padding with no `length=` switches the
       strategy to BatchLongest — fastembed's own default for every
       natively-supported model, matching upstream sentence-transformers, and
       cheaper than a fixed-width forward pass for short texts. Every other
       padding field is carried over from the shipped config, because
       `enable_padding` resets whatever it isn't given back to its own defaults —
       only the length strategy is meant to change here.

    Fully fail-open: any failure here just leaves today's behavior in place
    rather than breaking construction.
    """
    try:
        tok = model.model.tokenizer
        padding = tok.padding
        max_seq_len = get_settings().embedder_max_seq_len
        tok.enable_truncation(max_length=max_seq_len)
        if not padding or padding.get("length") is None:
            logger.info(f"[embedder] tokenizer truncation clamped to max_length={max_seq_len}")
            return
        tok.enable_padding(
            pad_id=padding.get("pad_id", 0),
            pad_token=padding.get("pad_token", "[PAD]"),
            direction=padding.get("direction", "right"),
            pad_type_id=padding.get("pad_type_id", 0),
        )
        logger.info(
            f"[embedder] tokenizer normalized: fixed({padding.get('length')}) padding "
            f"-> BatchLongest, truncation clamped to max_length={max_seq_len}"
        )
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[embedder] tokenizer padding normalization failed: {type(exc).__name__}")


class FastEmbedEmbedder:
    """Dense embedder over fastembed's ONNX `TextEmbedding`.

    Note: bge-large-en-v1.5 truncates input past ~512 tokens; per-turn chunking
    of long content is future work (v1 accepts this).
    """

    def __init__(self) -> None:
        settings = get_settings()
        model_name = settings.memory_embedding_model
        _require_allowed_model("embedding", model_name)
        from fastembed import TextEmbedding  # noqa: PLC0415

        extra: dict[str, Any] = _onnx_kwargs()
        if model_name in _CUSTOM_EMBEDDING_MODELS:
            _register_custom_embedding_model(model_name)
            extra["specific_model_path"] = _resolve_pinned_hf_snapshot(
                _CUSTOM_EMBEDDING_MODELS[model_name], settings.fastembed_cache_path
            )
        self._model = TextEmbedding(model_name, cache_dir=settings.fastembed_cache_path, **extra)
        _normalize_tokenizer_padding(self._model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Resolved per call (never captured at construction) so a POST /config
        # override applies to the very next request without a restart.
        return [vec.tolist() for vec in self._model.embed(texts, batch_size=onnx_batch_size())]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def _sanity_check_reranker(model: Any) -> None:
    """Force a real forward pass so a broken ONNX graph/tokenizer fails loudly
    right here (during construction), not on the first real rerank call."""
    list(model.rerank("q", ["a", "b"]))


# Custom reranker models not in fastembed's registry, loadable by setting
# MEMORY_RERANKER_MODEL to the key — the reranker mirror of _CUSTOM_EMBEDDING_MODELS
# above. Every key needs a row in ALLOWED_MODELS below. The registration key stays the
# plain upstream name while `hf` names the repo actually downloaded from;
# `add_custom_model` keeps those two fields decoupled.
#
# cross-encoder/ms-marco-TinyBERT-L2-v2 is the default reranker. The upstream
# repository ships the ONNX export (`onnx/model.onnx`) and declares its license, so
# `hf` points at the upstream repository itself.
_CUSTOM_RERANKER_MODELS: dict[str, dict[str, Any]] = {
    "cross-encoder/ms-marco-TinyBERT-L2-v2": {
        "hf": "cross-encoder/ms-marco-TinyBERT-L2-v2",
        "revision": "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc",
        "model_file": "onnx/model.onnx",
    },
}


class ModelConfigError(ValueError):
    """A configured model name is refused by the license gate."""


Role = Literal["embedding", "reranker"]
EmbedderState = Literal["loaded", "loading", "failed", "disabled"]


@dataclass(frozen=True, slots=True)
class AllowedModel:
    """One model the service may download, with the license its repository declares.

    `name` is the value of the model setting. `repo` is the Hugging Face repository
    that the download uses. `native` is True when `name` is a fastembed native name,
    and False when `name` is a key of a custom registry above."""

    name: str
    repo: str
    role: Role
    license: str
    license_url: str
    native: bool = False


# The single source of truth for the models that the service loads without an opt-in.
# The license value is the one that the repository's model card declares. A test ties
# this table to the custom registries, so an entry without a row fails the suite.
ALLOWED_MODELS: tuple[AllowedModel, ...] = (
    AllowedModel(
        name="hotchpotch/bekko-embedding-v1-a25m-quint8",
        repo="hotchpotch/bekko-embedding-v1-a25m",
        role="embedding",
        license="mit",
        license_url="https://huggingface.co/hotchpotch/bekko-embedding-v1-a25m",
    ),
    AllowedModel(
        name="Xenova/all-MiniLM-L6-v2-int8",
        repo="Xenova/all-MiniLM-L6-v2",
        role="embedding",
        license="apache-2.0",
        license_url="https://huggingface.co/Xenova/all-MiniLM-L6-v2",
    ),
    AllowedModel(
        name="jinaai/jina-reranker-v1-tiny-en",
        repo="jinaai/jina-reranker-v1-tiny-en",
        role="reranker",
        license="apache-2.0",
        license_url="https://huggingface.co/jinaai/jina-reranker-v1-tiny-en",
        native=True,
    ),
    AllowedModel(
        name="cross-encoder/ms-marco-TinyBERT-L2-v2",
        repo="cross-encoder/ms-marco-TinyBERT-L2-v2",
        role="reranker",
        license="apache-2.0",
        license_url="https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2",
    ),
)

# fastembed lists these native names, but both download from a repository that
# declares no license. MEMORY_ALLOW_UNLISTED_MODELS does not lift this refusal. The
# names are lowercase because fastembed matches names with `.lower()` and the gate
# compares `name.strip().lower()`.
_NO_LICENSED_ONNX_SOURCE = frozenset({"baai/bge-reranker-v2-m3", "baai/bge-reranker-v2-m3-int8"})
_SETTING_BY_ROLE: dict[Role, str] = {
    "embedding": "MEMORY_EMBEDDING_MODEL",
    "reranker": "MEMORY_RERANKER_MODEL",
}


def allowed_model_names(role: Role) -> list[str]:
    return [row.name for row in ALLOWED_MODELS if row.role == role]


def _require_allowed_model(role: Role, name: str) -> None:
    """Refuse a model name that is not on the allowed list, unless the operator opts in
    with `memory_allow_unlisted_models`. Raises `ModelConfigError` so that the failure
    is loud at startup and never becomes a silent "model off".

    fastembed matches names without regard to case, so the rule for spelling is: a name
    that differs from a listed or blocked name only by case or outer whitespace is that
    name. A blocked name stays refused. A listed name in another spelling is refused,
    with or without the opt-in, and the error shows the exact name to write."""
    setting = _SETTING_BY_ROLE[role]
    listed = allowed_model_names(role)
    allowed = ", ".join(listed)
    normalized = name.strip().lower()
    if normalized in _NO_LICENSED_ONNX_SOURCE:
        raise ModelConfigError(
            f"{setting}={name!r} is refused: the model has no licensed ONNX source. "
            f"Allowed {role} models: {allowed}."
        )
    if name in listed:
        return
    if exact := next((item for item in listed if item.lower() == normalized), None):
        raise ModelConfigError(
            f"{setting}={name!r} differs from the allowed name {exact!r} only by case or "
            "outer spaces. Write the exact name."
        )
    if not get_settings().memory_allow_unlisted_models:
        raise ModelConfigError(
            f"{setting}={name!r} is not an allowed {role} model. Allowed {role} models: "
            f"{allowed}. Set MEMORY_ALLOW_UNLISTED_MODELS=true to load another fastembed "
            "model."
        )
    logger.warn(
        f"[embedder] {setting}={name!r} is not on the allowed list. "
        "Its license is the operator's responsibility."
    )


def _register_custom_reranker_model(name: str) -> None:
    from fastembed.common.model_description import ModelSource  # noqa: PLC0415
    from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: PLC0415

    spec = _CUSTOM_RERANKER_MODELS[name]
    if any(
        (m["model"] if isinstance(m, dict) else m.model) == name
        for m in TextCrossEncoder.list_supported_models()
    ):
        return  # already registered this process; add_custom_model raises on a dupe
    TextCrossEncoder.add_custom_model(
        model=name,
        model_file=spec["model_file"],
        sources=ModelSource(hf=spec["hf"]),
    )


def _construct_reranker(cache_dir: str) -> Any:
    """Build the single configured cross-encoder (`memory_reranker_model`). A key of
    `_CUSTOM_RERANKER_MODELS` is registered with fastembed first. Any other name goes to
    fastembed unchanged and must be in its native registry. The name first passes through
    `_require_allowed_model`, which raises `ModelConfigError` for a refused name."""
    model_name = get_settings().memory_reranker_model
    _require_allowed_model("reranker", model_name)
    from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: PLC0415

    extra: dict[str, Any] = _onnx_kwargs()
    if model_name in _CUSTOM_RERANKER_MODELS:
        _register_custom_reranker_model(model_name)
        extra["specific_model_path"] = _resolve_pinned_hf_snapshot(
            _CUSTOM_RERANKER_MODELS[model_name], cache_dir
        )
    model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir, **extra)
    _sanity_check_reranker(model)
    return model


class FastEmbedReranker:
    """Cross-encoder reranker over the ONE configured model (`memory_reranker_model`,
    default `cross-encoder/ms-marco-TinyBERT-L2-v2`).

    There is deliberately no primary/fallback cascade: a model that fails to build
    raises out of here and `get_reranker()` fail-opens to `None` (the rerank stage
    becomes identity), so the service can never silently serve a reranker other than
    the configured one. A name that the license gate refuses raises `ModelConfigError`
    out of here, and `get_reranker()` does not catch it.

    Which model loaded is exposed via `_model_name` and cached for the lifetime of
    the process (get_reranker()'s lazy singleton); /healthz reports it.
    """

    def __init__(self) -> None:
        self._model = _construct_reranker(get_settings().fastembed_cache_path)
        self._model_name = get_settings().memory_reranker_model
        logger.info(f"[embedder] reranker loaded: {self._model_name}")

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        return [float(score) for score in self._model.rerank(query, documents)]


# --- factories: lazy module-level singletons, fail-open with retry cooldown ----

_embedder: Embedder | None = None
_embedder_loaded = False
_embedder_building = False
_embedder_last_error: str | None = None
_embedder_retry_after = 0.0
_embedder_lock = threading.Lock()

_reranker: Reranker | None = None
_reranker_loaded = False
_reranker_last_error: str | None = None
_reranker_retry_after = 0.0
_reranker_lock = threading.Lock()


def get_embedder() -> Embedder | None:
    """Lazy singleton: build the configured embedder, fail-open to None.

    A model name that the license gate refuses raises `ModelConfigError` instead.

    A successful build (or "fake"/"none" provider) is cached; a failed ONNX build
    is NOT latched forever — after `_MODEL_RETRY_COOLDOWN_SEC`, subsequent calls
    retry construction so transient download/cache failures recover without restart.
    """
    global _embedder, _embedder_loaded, _embedder_building
    global _embedder_last_error, _embedder_retry_after
    if _embedder_loaded:
        return _embedder
    with _embedder_lock:
        if _embedder_loaded:
            return _embedder
        provider = get_settings().memory_embedding_provider
        if provider == "fake":
            _embedder = FakeEmbedder(get_settings().memory_embedding_dim)
            _embedder_loaded = True
            _embedder_last_error = None
            return _embedder
        if provider == "none":
            _embedder = None
            _embedder_loaded = True
            _embedder_last_error = None
            return None
        if time.monotonic() < _embedder_retry_after:
            return None
        try:
            _embedder_building = True
            _embedder = FastEmbedEmbedder()
            _embedder_loaded = True
            _embedder_last_error = None
            _embedder_retry_after = 0.0
            logger.info(f"[embedder] embedder loaded: {get_settings().memory_embedding_model}")
        except ModelConfigError:
            raise
        except Exception as exc:  # noqa: BLE001
            _embedder = None
            _embedder_last_error = f"{type(exc).__name__}: {exc}"
            _embedder_retry_after = time.monotonic() + _MODEL_RETRY_COOLDOWN_SEC
            logger.error(f"[embedder] embedder unavailable: {exc}", exc_info=True)
        finally:
            _embedder_building = False
        return _embedder


def get_reranker() -> Reranker | None:
    """Lazy singleton: build the configured reranker, fail-open to None with retry.

    Returns None without a load while the effective provider is "none". The provider is
    read again under the lock, so a disable that arrives during a wait for the lock
    wins. A model name that the license gate refuses raises `ModelConfigError` instead.
    """
    global _reranker, _reranker_loaded, _reranker_last_error, _reranker_retry_after
    if effective_reranker_provider() == "none":
        return None
    if _reranker_loaded:
        return _reranker
    with _reranker_lock:
        provider = effective_reranker_provider()
        if provider == "none":
            return None
        if _reranker_loaded:
            return _reranker
        if provider == "fake":
            _reranker = FakeReranker()
            _reranker_loaded = True
            _reranker_last_error = None
            return _reranker
        if time.monotonic() < _reranker_retry_after:
            return None
        try:
            _reranker = FastEmbedReranker()
            _reranker_loaded = True
            _reranker_last_error = None
            _reranker_retry_after = 0.0
        except ModelConfigError:
            raise
        except Exception as exc:  # noqa: BLE001
            _reranker = None
            _reranker_last_error = f"{type(exc).__name__}: {exc}"
            _reranker_retry_after = time.monotonic() + _MODEL_RETRY_COOLDOWN_SEC
            logger.warn(
                f"[embedder] reranker unavailable, rerank stage degrades: {exc}",
                exc_info=True,
            )
        return _reranker


def release_reranker() -> None:
    """Drop the loaded reranker so a later enable loads it again.

    Does nothing while the effective provider is not "none". The check runs under the
    lock, so an enable that arrived first keeps the model. The release also resets the
    error and the retry cooldown, so no stale state blocks a later enable. A worker that
    is mid-rerank keeps its own reference until the call ends.
    """
    global _reranker, _reranker_loaded, _reranker_last_error, _reranker_retry_after
    with _reranker_lock:
        if effective_reranker_provider() != "none":
            return
        released = _reranker is not None
        _reranker = None
        _reranker_loaded = False
        _reranker_last_error = None
        _reranker_retry_after = 0.0
    if released:
        gc.collect()
        logger.info("[embedder] reranker released")


def reconcile_reranker() -> None:
    """Make the loaded state follow the effective provider. Blocking: call it off the
    event loop. A failed load stays fail-open, so the reranker is then absent."""
    if effective_reranker_provider() == "none":
        release_reranker()
    else:
        get_reranker()


def apply_reranker_override(enabled: bool | None) -> None:
    """Install the reranker switch, then load or release the model to match it.

    None clears the switch, so the model then follows the env provider.

    Raises `ModelConfigError` when the license gate refuses the configured model. The
    previous override is then restored, so the switch never claims a model that cannot load.
    """
    previous = reranker_override()
    set_reranker_override(enabled)
    try:
        reconcile_reranker()
    except ModelConfigError:
        set_reranker_override(previous)
        raise


def is_embedder_loaded() -> bool:
    return _embedder_loaded and _embedder is not None


def embedder_load_state() -> EmbedderState:
    """Where the embedder load stands. Reads state only and never loads a model."""
    # One read of the flag: a load on another thread can end between two reads.
    if _embedder_loaded:
        return "disabled" if _embedder is None else "loaded"
    if _embedder_building or _embedder_last_error is None:
        return "loading"
    return "failed"


def embedder_load_error() -> str | None:
    return _embedder_last_error


def is_reranker_loaded() -> bool:
    return _reranker_loaded and _reranker is not None


def reranker_load_error() -> str | None:
    return _reranker_last_error


def loaded_reranker_model() -> str | None:
    """The reranker model name that actually loaded, or None when no reranker is
    loaded / the fake double is in use. Surfaced on /healthz so the gateway displays
    the real reranker from the probe. Reads state only and never loads a model."""
    return getattr(_reranker, "_model_name", None)


def reset_model_singletons() -> None:
    """Reset both lazy singletons so the next call rebuilds from current settings.
    The test suite's autouse fixtures call this (via the alias below)."""
    global _embedder, _embedder_loaded, _embedder_building
    global _embedder_last_error, _embedder_retry_after
    global _reranker, _reranker_loaded, _reranker_last_error, _reranker_retry_after
    _embedder = None
    _embedder_loaded = False
    _embedder_building = False
    _embedder_last_error = None
    _embedder_retry_after = 0.0
    _reranker = None
    _reranker_loaded = False
    _reranker_last_error = None
    _reranker_retry_after = 0.0


# Historical name — the test suites' autouse fixtures call this alias.
reset_models_for_testing = reset_model_singletons


def warm_models() -> None:
    """Force embedder + reranker construction now, off the request hot path.

    Called at lifespan start so the first request never pays a cold ONNX load,
    and a refused model name fails the container at startup. A model load failure is
    fail-open.
    """
    try:
        embedder = get_embedder()
        reranker = get_reranker()
        logger.info(
            f"[embedder] warm complete: embedder={'loaded' if embedder else 'none'}, "
            f"reranker={'loaded' if reranker else 'none'}"
        )
    except ModelConfigError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[embedder] warm_models failed: {exc}")


__all__ = [
    "ALLOWED_MODELS",
    "AllowedModel",
    "Embedder",
    "EmbedderState",
    "Reranker",
    "FakeEmbedder",
    "FakeReranker",
    "FastEmbedEmbedder",
    "FastEmbedReranker",
    "ModelConfigError",
    "allowed_model_names",
    "apply_reranker_override",
    "embedder_load_error",
    "embedder_load_state",
    "get_embedder",
    "get_reranker",
    "is_embedder_loaded",
    "is_reranker_loaded",
    "loaded_reranker_model",
    "reconcile_reranker",
    "release_reranker",
    "reranker_load_error",
    "reset_model_singletons",
    "reset_models_for_testing",
    "warm_models",
]
