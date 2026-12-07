"""Embedder client and weights."""

from __future__ import annotations

from ..clients.embedder_client import (
    MAX_EMBEDDER_ENDPOINTS,
    MAX_EMBEDDER_WEIGHT,
    clear_onnx_batch_size_override,
    current_embedder_model,
    effective_embedder_endpoints,
    effective_embedder_provider,
    effective_embedder_token,
    effective_embedder_url,
    effective_reranker_provider,
    probe_embedder_health,
    push_onnx_batch_size,
    reset_model_singletons,
)
from ..clients.embedder_weights import adaptive_weight, effective_embedder_adaptive_weight_smoothing
from ..shared.models import EmbedderHealth
from ..shared.platform.vector_type import VECTOR_DIM


__all__: list[str] = [
    "MAX_EMBEDDER_ENDPOINTS",
    "MAX_EMBEDDER_WEIGHT",
    "VECTOR_DIM",
    "EmbedderHealth",
    "adaptive_weight",
    "clear_onnx_batch_size_override",
    "current_embedder_model",
    "effective_embedder_adaptive_weight_smoothing",
    "effective_embedder_endpoints",
    "effective_embedder_provider",
    "effective_embedder_token",
    "effective_embedder_url",
    "effective_reranker_provider",
    "probe_embedder_health",
    "push_onnx_batch_size",
    "reset_model_singletons",
]
