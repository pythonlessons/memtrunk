"""Configuration for the standalone embedder app.

Fully independent of the gateway — no import from `memtrunk`. The env var names
match the gateway's historical embedder keys (MEMORY_EMBEDDING_MODEL,
FASTEMBED_CACHE_PATH, EMBEDDER_SERVICE_PORT, ...) so existing compose/CI/deploy
env carries over unchanged. `embedder_service_mode` is gone: this process always
loads local models — there is no gateway server-setting override to guard against.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Hard bounds for the internal ONNX sub-batch. 8 is the largest value ever
# measured under the sidecar's memory budget (8x256 = 403.9 MiB raw; the next size up,
# 24x256, already peaked at 588 MiB and failed the <=700 MiB gate), so raising it
# re-opens the OOM the lever closes. They bind BOTH input paths: the env var below
# (a boot-time validation failure past the ceiling) and any runtime override pushed
# through POST /config (`runtime_overrides.set_onnx_batch_size`).
ONNX_BATCH_SIZE_MIN = 1
ONNX_BATCH_SIZE_MAX = 8


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    # Which models this service loads: "onnx" = real fastembed models (the
    # production/default posture); "fake" = deterministic in-process doubles (the
    # test suite forces this so it never downloads models); "none" = disabled. The
    # reranker default is "none": the service loads no reranker until an operator sets
    # MEMORY_RERANKER_PROVIDER=onnx, and /rerank answers 503 until then.
    memory_embedding_provider: str = "onnx"
    memory_reranker_provider: str = "none"

    # The embedding model + its native output width. `memory_embedding_dim` must
    # match the model's output size. Default is the quint8 ONNX export of
    # hotchpotch/bekko-embedding-v1-a25m (the only Bekko variant that
    # fits the embedder's memory budget), registered as a custom model in
    # models.py `_CUSTOM_EMBEDDING_MODELS`; its dim is 384, unchanged from the
    # prior Xenova/all-MiniLM-L6-v2-int8 default. The gateway
    # SOURCES the model identity from this service (the /embed response + cached
    # /healthz) rather than duplicating it in its own Settings; the gateway's
    # single `VECTOR_DIM` schema constant must equal this dim, and a boot-time
    # validator asserts embedder.dim == VECTOR_DIM.
    memory_embedding_model: str = "hotchpotch/bekko-embedding-v1-a25m-quint8"
    memory_embedding_dim: int = 384
    # The cross-encoder reranker model, used when the reranker provider is "onnx". ONE
    # knob, and its default is the model that an opt-in deployment runs.
    # `cross-encoder/ms-marco-TinyBERT-L2-v2` is a key of
    # `_CUSTOM_RERANKER_MODELS` (models.py), loaded from a pinned revision. Another
    # model is selected BY VALUE, never by a fallback
    # flag: a key of `_CUSTOM_RERANKER_MODELS` (models.py) is registered through
    # fastembed's `add_custom_model`. The name must be in `ALLOWED_MODELS`, or the
    # operator must set `memory_allow_unlisted_models`. There is no second tier — a
    # model that fails to build degrades fail-open to NO rerank stage, so a box can
    # never silently serve a different reranker than the one configured here.
    memory_reranker_model: str = "cross-encoder/ms-marco-TinyBERT-L2-v2"
    # Opt-in to a fastembed native model name that is not in `ALLOWED_MODELS`
    # (models.py). Default false: an unlisted name fails at startup with a config
    # error. When true, the service logs one warning line for the unlisted model. The
    # operator is responsible for its license. A name with no licensed ONNX source
    # stays refused.
    memory_allow_unlisted_models: bool = False

    # On-disk cache dir for downloaded ONNX models (~2 GB). Overridden to the
    # container volume (/data/model-cache) in Docker.
    fastembed_cache_path: str = str(Path(__file__).resolve().parents[1] / ".cache" / "fastembed")
    # onnxruntime intra-op thread pool cap per model session (fastembed `threads=`).
    # 0 = let onnxruntime size it (one thread per core).
    memory_onnx_threads: int = 0
    # Construct the models with the CUDA execution provider (CPU per-node fallback)
    # instead of CPU-only. Requires onnxruntime-gpu; harmless no-op on CPU boxes.
    memory_onnx_cuda: bool = False

    # HTTP service.
    embedder_service_port: int = 8082
    # Shared bearer token: when set, every /embed, /rerank, /logs request must
    # carry it (constant-time compare); /healthz stays open for container probes.
    memory_embedder_auth_token: str = ""

    # Worker pool: N dedicated threads sharing ONE in-process ONNX model instance
    # (ONNX releases the GIL, so requests interleave). `embedder_max_queue` bounds
    # the backlog beyond the running workers; a request that would push in-flight
    # past workers+max_queue is rejected with a 503 (backpressure), never queued
    # unboundedly. NOT multiple uvicorn processes — that multiplies model RAM.
    embedder_workers: int = 2
    embedder_max_queue: int = 32

    # Truncation clamp for the EMBEDDER tokenizer. Every
    # encoding is truncated to at most this many tokens BEFORE BatchLongest
    # padding, so the transient embed tensor stays bounded (batch x <=N x hidden,
    # attention batch x heads x <=N x <=N) regardless of input length — the lever
    # that bounds peak RSS. Orthogonal to the 384 output dim: fewer
    # input tokens still yield a 384-d vector. Applies to the embedder only; the
    # reranker never runs through `_normalize_tokenizer_padding`. Env
    # EMBEDDER_MAX_SEQ_LEN (256 = all-MiniLM-L6-v2's native sentence-transformers
    # width, below fastembed's 512 loader default).
    embedder_max_seq_len: int = 256

    # Internal fastembed sub-batch size for the EMBEDDER forward pass (the
    # second RSS lever alongside embedder_max_seq_len). fastembed's
    # `TextEmbedding.embed` runs the ONNX forward pass over SEQUENTIAL sub-batches of
    # this size, so the peak transient embed tensor is bounded by
    # internal_batch x <=embedder_max_seq_len x hidden REGARDLESS of the /embed
    # request size — a 64-text request at internal batch 8 peaks like an 8-text
    # request, not a 64-text one. Seq width (embedder_max_seq_len) and this internal
    # batch together cap peak RSS independent of caller batch size. Output is
    # unchanged: each text is still embedded independently (pad tokens are
    # attention-masked), so results are batch-size-invariant within float tolerance.
    # Env EMBEDDER_ONNX_BATCH_SIZE (8 = the largest internal batch that
    # stays comfortably under the sidecar's memory budget at seq 256 — rss_smoke sweep),
    # bounded to [ONNX_BATCH_SIZE_MIN, ONNX_BATCH_SIZE_MAX] above so an env value past
    # the measured ceiling fails boot instead of silently re-opening the OOM. The
    # EFFECTIVE value is resolved through `runtime_overrides.onnx_batch_size()`, which
    # layers a live POST /config override over this env-derived default.
    embedder_onnx_batch_size: int = Field(default=8, ge=ONNX_BATCH_SIZE_MIN, le=ONNX_BATCH_SIZE_MAX)


@lru_cache
def get_settings() -> Settings:
    return Settings()
