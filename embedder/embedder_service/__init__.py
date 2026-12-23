"""Standalone MemTrunk embedder app — the ONNX embedding + reranking models as
their own independently-built, independently-deployed service.

No import from the gateway (`memtrunk`) and no import back — the two apps are
fully decoupled; the ONLY coupling is the stable `/embed`, `/rerank`, `/healthz`
HTTP contract the gateway's `RemoteEmbedder`/`RemoteReranker` client calls.
"""

from __future__ import annotations

# Bump on an embedding/reranker MODEL change, an /embed or /rerank or /healthz
# or /stats request/response CONTRACT change, a new endpoint, or an
# int8-registration change -- NOT on gateway feature releases. Deliberately
# decoupled from the gateway's own version: this is the "am I talking to
# the same embedder instance" signal for the probe/health surfaces, not a
# gateway release marker. Bumped 1.4.0 -> 1.5.0: new GET/POST/DELETE /config
# control-plane endpoint — a live, bounded [1, 8] override for EMBEDDER_ONNX_BATCH_SIZE
# that takes effect without a restart, and a clear back to the env-derived default.
# Bumped 1.5.0 -> 1.6.0: registered `cross-encoder/ms-marco-TinyBERT-L2-v2` as a new
# selectable (non-default) reranker model.
# Bumped 1.6.0 -> 1.7.0: pinned HF model revisions, retryable ONNX load with
# degraded /healthz status, X-Request-ID logging, and Prometheus /metrics.
# Bumped 1.7.0 -> 1.8.0: license-gated model list (a name outside the list fails at
# startup unless MEMORY_ALLOW_UNLISTED_MODELS is set), the `cross-encoder/
# ms-marco-TinyBERT-L2-v2` entry now downloads from its upstream repository, and the
# `BAAI/bge-reranker-v2-m3` entry is removed.
# Bumped 1.8.0 -> 1.9.0: the default reranker model is now `cross-encoder/
# ms-marco-TinyBERT-L2-v2`, and `jinaai/jina-reranker-v1-tiny-en` stays an allowed model.
# Bumped 1.9.0 -> 1.10.0: the reranker is opt-in. The default of MEMORY_RERANKER_PROVIDER is
# `none`, so a default service loads no reranker and answers /rerank with 503.
# Bumped 1.10.0 -> 1.11.0: POST /config accepts `rerankerEnabled` to load or release the
# reranker at runtime. GET/POST/DELETE /config report `rerankerEnabled`, `rerankerOverride`
# and `rerankerLoaded`. /healthz adds `rerankerEnabled`. It never loads the reranker, but a
# probe can start the embedder load.
# Bumped 1.11.0 -> 1.12.0: POST /config accepts an explicit `rerankerEnabled: null` that
# clears only the reranker override and follows the env provider again.
# Bumped 1.12.0 -> 1.13.0: /healthz adds `embedderState`, which is `loaded`, `loading`,
# `failed` or `disabled`.
EMBEDDER_SERVICE_VERSION = "1.13.0"

__all__ = ["EMBEDDER_SERVICE_VERSION"]
