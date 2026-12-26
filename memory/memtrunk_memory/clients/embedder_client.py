"""Embedder/reranker clients for the gateway.

The slim client half of the former embedder module. The ONNX model code lives in the
standalone `embedder/` app and, for the opt-in provider "local", in `local_embedder.py`
through the optional fastembed extra. With the default provider the gateway holds no model
code and never imports fastembed. This module holds the lazy factories and the fail-open batch
embed calls. It also re-exports the public names of its parts:

  - embedder_types.py — the Embedder/Reranker protocols (the seam recall/enrichment call) and
    FakeEmbedder/FakeReranker.
  - embedder_endpoints.py — effective_embedder_endpoints(), the effective providers and the
    reported model identity.
  - embedder_router.py — RemoteEmbedder/RemoteReranker and RouterEmbedder/RouterReranker.
  - embedder_control.py — probe_embedder_health(), the dimension check and the /config push.
  - local_embedder.py — LocalEmbedder, in-process embedding, provider="local".

Provider seam (`memory_embedding_provider` / `memory_reranker_provider`):
Embedder: "remote" | "local" | "fake" | "none" (default "remote"). Reranker: "remote" |
"fake" | "none" (default "none"). "remote" resolves to the remote embedder when a URL is
configured, else None. "local" resolves to the in-process LocalEmbedder, or to None when
fastembed is missing. Every construction is fail-open: a missing URL / unreachable embedder
/ unavailable model degrades recall/enrichment, never breaks a proxied request.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

from ..shared.platform.vector_type import VECTOR_DIM
from ..shared.platform.logs import logger
from ..shared._recall_executor import run_on_recall_executor
from ..shared.runtime_config import get_settings, server_settings
from . import embedder_endpoints
from .embedder_control import (
    clear_onnx_batch_size_override,
    clear_onnx_batch_size_override_accepted,
    probe_embedder_health,
    push_onnx_batch_size,
    push_reranker_enabled,
    validate_embedder_dim,
)
from .embedder_endpoints import (
    MAX_EMBEDDER_ENDPOINTS as MAX_EMBEDDER_ENDPOINTS,
    MAX_EMBEDDER_WEIGHT as MAX_EMBEDDER_WEIGHT,
    EmbedderEndpointConfig,
    _set_effective_model,
    current_embedder_model as current_embedder_model,
    effective_embedder_endpoints,
    effective_embedder_provider as effective_embedder_provider,
    effective_embedder_token,
    effective_embedder_url,
    effective_reranker_provider as effective_reranker_provider,
)
from .embedder_router import (
    RemoteEmbedder,
    RemoteReranker,
    RouterEmbedder,
    RouterReranker,
    _endpoint_believed_healthy,
    reset_health_cache,
)
from .embedder_types import (
    Embedder,
    EmbedFailureKind,
    FakeEmbedder,
    FakeReranker,
    Reranker,
    _classify_embed_exception,
)
from .local_embedder import (
    LOCAL_MODEL_NAME,
    MODEL_FETCH_HINT,
    build_local_embedder,
    configured_model_cached,
    configured_model_verified,
)


# --- factories: lazy module-level singletons, fail-open -----------------------

_embedder: Embedder | None = None
_embedder_loaded = False
_reranker: Reranker | None = None
_reranker_loaded = False
_no_url_warned = False

_FAKE_MODEL = "fake"


def _warn_no_embedder_url() -> None:
    """Throttled to once per process (until `reset_model_singletons()`) and shared
    across `get_embedder()`/`get_reranker()`, so a gateway with no embedder URL
    configured logs this once, not twice."""
    global _no_url_warned
    if _no_url_warned:
        return
    _no_url_warned = True
    logger.warn(
        "[memory] no embedder is configured, so recall runs lexical. Set MEMORY_EMBEDDER_URL "
        "to use the embedder service, or MEMORY_EMBEDDING_PROVIDER=local to embed in process."
    )


def get_embedder() -> Embedder | None:
    """Lazy singleton: build the configured embedder once, fail-open to None.

    A failed (or "none"-provider) build is cached too — construction is never
    retried on every call. With the default provider the gateway holds no model
    code: a configured URL upgrades to `RemoteEmbedder`; with none configured, this
    fails open to `None` (logging once). The provider "local" builds a `LocalEmbedder`
    that loads its model on the first embed call, never here, and reports the model
    name of the embedder service at once. It fails open to `None` (logging once) when
    fastembed is missing.

    2+ configured endpoints (effective_embedder_endpoints())
    upgrade to `RouterEmbedder` for weighted-concurrent routing; exactly 1 stays
    a bare `RemoteEmbedder` — unchanged from before this feature (nothing to
    route between with a single candidate, and every existing caller/test that
    checks `isinstance(get_embedder(), RemoteEmbedder)` or reaches into
    `._client` keeps working unmodified).
    """
    global _embedder, _embedder_loaded
    if _embedder_loaded:
        return _embedder
    _embedder_loaded = True

    provider = effective_embedder_provider()
    if provider == "fake":
        _embedder = FakeEmbedder(VECTOR_DIM)
        _set_effective_model(_FAKE_MODEL)
    elif provider == "none":
        # Checked before effective_embedder_endpoints() below: a deliberate disable
        # is never resurrected by a configured/stale embedder URL.
        _embedder = None
    elif provider == "local":
        settings = get_settings()
        try:
            _embedder = build_local_embedder(
                settings.memory_local_embedder_cache_dir,
                settings.memory_local_embedder_threads,
                settings.memory_embedding_cache_path,
            )
        except Exception as exc:  # noqa: BLE001 - a broken provider must never break lexical recall
            logger.error(f"[memory] local embedder build failed, recall stays lexical: {exc!r}")
            _embedder = None
        if _embedder is not None:
            _set_effective_model(LOCAL_MODEL_NAME)
    elif endpoints := embedder_endpoints.effective_embedder_endpoints():
        try:
            if len(endpoints) == 1:
                _embedder = RemoteEmbedder(url=endpoints[0].url, token=endpoints[0].auth_token)
                logger.info(f"[memory] remote embedder: {endpoints[0].url}")
            else:
                _embedder = RouterEmbedder(endpoints)
                logger.info(
                    f"[memory] remote embedder: {len(endpoints)} endpoints (weighted routing)"
                )
        except Exception as exc:  # noqa: BLE001
            logger.warn(f"[memory] remote embedder misconfigured, recall degrades: {exc}")
            _embedder = None
    else:
        _warn_no_embedder_url()
        _embedder = None
    return _embedder


def drop_embedder() -> None:
    """Make ``get_embedder()`` return None for the rest of the process. A short-lived command whose
    model is not ready calls it, so recall stays lexical and enrichment stores no vector."""
    global _embedder, _embedder_loaded
    _embedder, _embedder_loaded = None, True


@dataclass(frozen=True, slots=True)
class DenseState:
    """Whether dense recall can serve now. *reason* and *fix* are empty when it can."""

    provider: str
    model: str | None
    live: bool
    reason: str = ""
    fix: str = ""


def dense_state() -> DenseState:
    """Whether the embedder can serve now. It loads no model, downloads nothing and sends no
    request. A remote embedder counts as live unless its cached probe says unhealthy or disabled,
    so the answer can be one probe interval old. It reads that cache with ``asyncio.run``, so call
    it off the event loop."""
    provider = effective_embedder_provider()
    embedder = get_embedder()
    model = current_embedder_model()

    def state(reason: str = "", fix: str = "") -> DenseState:
        return DenseState(provider, model, not reason, reason, fix)

    if provider == "none":
        return state(
            "the embedding provider is none",
            "Set MEMORY_EMBEDDING_PROVIDER=local and install memtrunk-memory[local].",
        )
    if embedder is None:
        if provider == "local":
            if not configured_model_cached():
                return state("the embedding model is not in the cache", MODEL_FETCH_HINT)
            return state(
                "the in-process embedder is not available",
                "Install memtrunk-memory[local] when the package fastembed is missing.",
            )
        return state("no embedder is configured", "Set MEMORY_EMBEDDER_URL.")
    if provider == "local" and not configured_model_cached():
        return state("the embedding model is not in the cache", MODEL_FETCH_HINT)
    if provider == "local" and not configured_model_verified():
        return state(
            "the files of the embedding model are not verified, or changed after the last check",
            "Run: memtrunk model fetch. It checks every file and names the one that fails.",
        )
    if provider == "remote" and not any(
        _endpoint_believed_healthy(endpoint.url)
        for endpoint in embedder_endpoints.effective_embedder_endpoints()
    ):
        return state(
            "the embedder is disabled or failed its last health probe",
            "Check the embedder and MEMORY_EMBEDDER_URL.",
        )
    return state()


def get_reranker() -> Reranker | None:
    """Lazy singleton: build the configured reranker once, fail-open to None.

    Same gateway/remote split as `get_embedder()` above — see its docstring,
    including the N-endpoint router upgrade.
    """
    global _reranker, _reranker_loaded
    if _reranker_loaded:
        return _reranker
    _reranker_loaded = True

    provider = effective_reranker_provider()
    if provider == "fake":
        _reranker = FakeReranker()
    elif provider == "none":
        _reranker = None
    elif endpoints := embedder_endpoints.effective_embedder_endpoints():
        try:
            _reranker = (
                RemoteReranker(url=endpoints[0].url, token=endpoints[0].auth_token)
                if len(endpoints) == 1
                else RouterReranker(endpoints)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warn(f"[memory] remote reranker misconfigured, rerank degrades: {exc}")
            _reranker = None
    else:
        _warn_no_embedder_url()
        _reranker = None
    return _reranker


def _httpx_clients_to_close(model: Embedder | Reranker | None) -> list[Any]:
    """Every httpx.Client a resolved embedder/reranker may be holding, so
    reset_model_singletons() below can close them before dropping the last
    reference: a bare RemoteEmbedder/RemoteReranker holds one (._client); a
    RouterEmbedder/RouterReranker holds up to len(endpoints) of them, one
    per candidate already built in its _EndpointPool. FakeEmbedder/FakeReranker/None
    hold none."""
    if isinstance(model, (RouterEmbedder, RouterReranker)):
        candidates: list[Any] = model._pool._clients
    else:
        candidates = [model]
    return [c._client for c in candidates if c is not None and hasattr(c, "_client")]


def reset_model_singletons() -> None:
    """Reset both lazy singletons so the next call rebuilds from current settings —
    production seam for runtime embedder-connection changes (the Memory page
    settings PUT calls this so a new embedder URL applies to the very next embed,
    no restart). Closes every httpx.Client the outgoing embedder/reranker was
    holding first (best-effort — a client already closed or never built is a
    no-op): dropping the last reference below without closing would otherwise leak
    the underlying connection pool. Also clears the no-URL and endpoints-truncated
    warn flags so a settings change that leaves either condition unresolved
    re-warns, and drops the health-preference cache so a changed endpoint
    list starts with no stale belief about any of its (possibly reordered)
    entries."""
    global _embedder, _embedder_loaded, _reranker, _reranker_loaded, _no_url_warned
    for client in (*_httpx_clients_to_close(_embedder), *_httpx_clients_to_close(_reranker)):
        with contextlib.suppress(Exception):
            client.close()
    _embedder = None
    _embedder_loaded = False
    _reranker = None
    _reranker_loaded = False
    _no_url_warned = False
    embedder_endpoints.reset_truncation_warning()
    embedder_endpoints.reset_effective_model()
    reset_health_cache()


# Historical name — the test suites' autouse fixtures call this alias.
reset_models_for_testing = reset_model_singletons


def warm_models() -> None:
    """Force embedder + reranker construction now, off the request hot path.

    Called as a non-blocking background task at lifespan start (only when memory
    enrichment is enabled) so the remote client singletons resolve early. Fully
    fail-open — never raises.
    """
    try:
        embedder = get_embedder()
        reranker = get_reranker()
        logger.info(
            f"[memory] warm complete: embedder={'loaded' if embedder else 'none'}, "
            f"reranker={'loaded' if reranker else 'none'}"
        )
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"[memory] warm_models failed: {exc}")


def stored_reranker_enabled() -> bool | None:
    """The RAW stored memoryRerankerEnabled as a bool, or None while an admin never set it.
    Maps like bool_setting(): only the literal True reads as on."""
    return None if (raw := server_settings().get("memoryRerankerEnabled")) is None else raw is True


async def embed_documents_off_loop(
    embedder: Embedder | None, texts: list[str], *, log_prefix: str
) -> list[list[float] | None]:
    """Batch-embed *texts* off the event loop in ONE call, fail-open.

    Centralizes the two invariants every per-row/per-chunk embed call site used
    to duplicate inline: the mandatory `asyncio.to_thread` (ONNX releases the
    GIL, so embedding a whole batch never stalls the proxy on a CPU-starved
    host) and fail-open degradation to `[None, ...]` on ANY failure — a down or
    misconfigured embedder must degrade the caller, never raise into it.
    *embedder* is the caller's own `get_embedder()` result, passed in
    rather than re-resolved here: callers that already need it for another
    check (enrichment's throttle gate, an `is not None` guard) get one
    consistent resolution, and test doubles that patch a caller's own
    `get_embedder` keep working unchanged. Empty *texts* short-circuits to `[]`
    without touching the embedder at all.

    Thin wrapper over `embed_documents_classified` for the callers that only
    need the vectors — a caller that must ATTRIBUTE the failure (data vs
    outage) calls that one directly.
    """
    vectors, _kind, _error_type = await embed_documents_classified(
        embedder, texts, log_prefix=log_prefix
    )
    return vectors


async def embed_documents_classified(
    embedder: Embedder | None, texts: list[str], *, log_prefix: str
) -> tuple[list[list[float] | None], EmbedFailureKind, str | None]:
    """Same fail-open batch embed as `embed_documents_off_loop`, plus WHY it failed.

    Returns `(vectors, kind, error_type)`, where *kind* attributes the failure:

      - "none"        — success (or empty *texts*).
      - "rejected"    — the embedder itself READ this payload and refused it (a
                        non-gateway `httpx.HTTPStatusError`). Attributable to the
                        data, so a caller may charge the rows a failure attempt.
      - "unavailable" — the embedder could not answer at all: transport failure,
                        a gateway-class status (429/502/503/504 — the reverse
                        proxy answered, or the embedder shed load, so the payload
                        was never judged), no embedder configured, a malformed
                        response, or any unexpected error. NOT attributable — a
                        caller must charge nothing, or a transient embedder
                        restart would back off the entire corpus. When in doubt,
                        "unavailable".

    *error_type* is the exception TYPE name (never a message, never row content
    — it is persisted as `session_memory.embedLastError`), or None when nothing
    raised.
    """
    import httpx  # noqa: PLC0415 — keep module import light

    if not texts:
        return [], "none", None
    if embedder is None:
        return [None] * len(texts), "unavailable", None
    try:
        vectors: list[list[float] | None] = list(
            await run_on_recall_executor(embedder.embed_documents, texts)
        )
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        kind = _classify_embed_exception(exc)
        # Never the exception itself: str(HTTPStatusError) embeds the embedder URL,
        # and this ring buffer is served by /api/logs/stream.
        logger.warn(
            f"[{log_prefix}] embedder returned {status} for batch of "
            f"{len(texts)} ({kind}): {type(exc).__name__}"
        )
        return [None] * len(texts), kind, type(exc).__name__
    except httpx.TransportError as exc:
        logger.warn(f"[{log_prefix}] embedder unreachable: {type(exc).__name__}: {exc}")
        return [None] * len(texts), _classify_embed_exception(exc), type(exc).__name__
    except Exception as exc:  # noqa: BLE001 — fail-open is the whole point
        logger.warn(f"[{log_prefix}] batched embed failed: {type(exc).__name__}: {exc}")
        return [None] * len(texts), _classify_embed_exception(exc), type(exc).__name__
    if len(vectors) != len(texts):
        logger.warn(
            f"[{log_prefix}] embedder returned {len(vectors)} vectors for {len(texts)} texts"
        )
        return [None] * len(texts), "unavailable", "MalformedEmbedResponse"
    return vectors, "none", None


__all__ = [
    "Embedder",
    "EmbedderEndpointConfig",
    "EmbedFailureKind",
    "Reranker",
    "FakeEmbedder",
    "FakeReranker",
    "RemoteEmbedder",
    "RemoteReranker",
    "RouterEmbedder",
    "RouterReranker",
    "drop_embedder",
    "effective_embedder_endpoints",
    "effective_embedder_url",
    "effective_embedder_token",
    "get_embedder",
    "get_reranker",
    "embed_documents_classified",
    "embed_documents_off_loop",
    "probe_embedder_health",
    "reset_model_singletons",
    "reset_models_for_testing",
    "warm_models",
    "validate_embedder_dim",
    "push_onnx_batch_size",
    "clear_onnx_batch_size_override",
    "clear_onnx_batch_size_override_accepted",
    "push_reranker_enabled",
    "stored_reranker_enabled",
]
