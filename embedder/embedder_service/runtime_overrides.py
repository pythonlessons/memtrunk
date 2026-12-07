"""Process-local runtime overrides for the embedder's memory levers.

The control plane behind `GET`/`POST /config`: a lever set here takes effect on the
NEXT inference call — the read sites resolve the effective value per call, so no
process restart, container recreate or SSH is needed to change it.

Deliberately NOT persisted, and that is not a bug: this app owns no database,
so a restart drops every override and the env-derived `Settings` value
takes over again. Whoever pushed the override (the gateway's admin surface) is the
durable store and re-pushes after a restart.

Every setter enforces the lever's own hard bounds (`config.ONNX_BATCH_SIZE_MIN` /
`ONNX_BATCH_SIZE_MAX`) independently of its caller. The gateway is a separate app
reached over HTTP, so a buggy or hostile value must not be able to raise the peak
ONNX tensor past the measured `8 x 256` ceiling. This module, not the
caller, is where that holds.

No lock: this sidecar always runs `workers=1` (`__main__.py`), and the worker
threads sharing the one ONNX model only ever read a single int or bool, whose
assignment is atomic under the GIL. The reranker override only records the wish. The
load and the release of the model run under the lock in `models.py`.
"""

from __future__ import annotations

from .config import ONNX_BATCH_SIZE_MAX, ONNX_BATCH_SIZE_MIN, get_settings

_onnx_batch_size: int | None = None
_reranker_enabled: bool | None = None


def onnx_batch_size() -> int:
    """The effective internal ONNX sub-batch size — the override when one is set,
    else the env-derived `embedder_onnx_batch_size`."""
    return get_settings().embedder_onnx_batch_size if _onnx_batch_size is None else _onnx_batch_size


def onnx_batch_size_override() -> int | None:
    """The installed override, or None when the effective value is env-derived."""
    return _onnx_batch_size


def validate_onnx_batch_size(value: int) -> None:
    """Raise `ValueError` outside `[ONNX_BATCH_SIZE_MIN, ONNX_BATCH_SIZE_MAX]`. Changes
    nothing, so a caller can check a value before it mutates any other state."""
    if not ONNX_BATCH_SIZE_MIN <= value <= ONNX_BATCH_SIZE_MAX:
        raise ValueError(
            f"embedderOnnxBatchSize must be between {ONNX_BATCH_SIZE_MIN} and "
            f"{ONNX_BATCH_SIZE_MAX} to bound ONNX memory use, got {value}"
        )


def set_onnx_batch_size(value: int) -> None:
    """Install a runtime override for the internal ONNX sub-batch size.

    Raises `ValueError` outside `[ONNX_BATCH_SIZE_MIN, ONNX_BATCH_SIZE_MAX]`, leaving
    any existing override untouched; the route layer translates that into a 422.
    """
    global _onnx_batch_size
    validate_onnx_batch_size(value)
    _onnx_batch_size = value


def reranker_override() -> bool | None:
    """The installed reranker switch, or None when the env provider decides."""
    return _reranker_enabled


def set_reranker_override(value: bool | None) -> None:
    """Install the reranker switch. None removes it, so the env provider decides again."""
    global _reranker_enabled
    _reranker_enabled = value


def effective_reranker_provider() -> str:
    """The reranker provider that every read site uses: startup, `get_reranker`,
    `/healthz` and `GET /config`.

    False selects "none". True keeps a real env provider ("onnx" or "fake") and selects
    "onnx" only when the env provider is "none". With no override, the env value applies.
    """
    env_provider = get_settings().memory_reranker_provider
    if _reranker_enabled is None:
        return env_provider
    if not _reranker_enabled:
        return "none"
    return "onnx" if env_provider == "none" else env_provider


def reranker_enabled() -> bool:
    return effective_reranker_provider() != "none"


def reset_overrides() -> None:
    """Drop every override so the next read falls back to `Settings`.

    Two call sites, same semantics — `DELETE /config` (the operator's way back to the
    deployed env default) and the test suite's autouse fixture (so an override can't
    leak between tests). Idempotent: clearing when nothing is set is a no-op.
    """
    global _onnx_batch_size, _reranker_enabled
    _onnx_batch_size = None
    _reranker_enabled = None
