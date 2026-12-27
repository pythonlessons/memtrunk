"""The remote clients of the embedder app and the routing over several endpoints.

RemoteEmbedder/RemoteReranker POST to the embedder app's /embed, /rerank.
RouterEmbedder/RouterReranker do N-endpoint weighted-concurrent routing behind the same
get_embedder()/get_reranker() seam of embedder_client: each embed/rerank call draws a
weighted-random candidate from the endpoints currently believed healthy (an admin-pinned
per-endpoint weight if set, else an adaptive weight derived from that endpoint's own recent call
latency — embedder_weights.py), retrying among the remaining candidates on an
"unavailable"-classified failure (never on "rejected" — the payload itself was refused, a
different endpoint can't help). Exactly 1 configured endpoint bypasses the router entirely and
resolves to a bare RemoteEmbedder/RemoteReranker, unchanged from before this feature — there
is nothing to route between with a single candidate."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable
from typing import Any

from ..shared import send_gate
from ..shared.platform.logs import logger
from ..shared.runtime_config import effective_embedder_timeout_sec, get_settings
from . import embedder_endpoints, embedder_weights
from .embedder_endpoints import EmbedderEndpointConfig, _set_effective_model
from .embedder_types import _classify_embed_exception


# --- remote provider: the isolated embedder app -------------------------------
#
# Blocking httpx clients ON PURPOSE: every call site already runs the embedder/
# reranker through asyncio.to_thread (the ONNX-off-the-event-loop rule), so a
# sync client slots into the same seam with zero call-site changes. Errors
# (timeout, 5xx, embedder down) propagate to the callers' existing fail-open
# handling — recall degrades to lexical/concept, enrichment stores a null
# embedding for the re-embed sweep to heal later.


class _RemoteModelClient:
    """Shared HTTP plumbing for the embedder app's /embed and /rerank endpoints."""

    def __init__(self, *, url: str | None = None, token: str | None = None) -> None:
        import httpx  # noqa: PLC0415 — keep module import light

        # url/token default to the EFFECTIVE embedder (unchanged single-
        # endpoint resolution) when omitted — every existing zero-arg construction
        # site keeps working byte-identically. RouterEmbedder/RouterReranker below
        # pass both explicitly, one per configured endpoint.
        base_url = (url if url is not None else embedder_endpoints.effective_embedder_url()).rstrip(
            "/"
        )
        if not base_url:
            raise ValueError("remote embedder requires MEMORY_EMBEDDER_URL or the admin setting")
        headers = {}
        resolved_token = (
            token if token is not None else embedder_endpoints.effective_embedder_token()
        )
        if resolved_token:
            headers["Authorization"] = f"Bearer {resolved_token}"
        self._client = httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=effective_embedder_timeout_sec(),
        )

    def _post(self, path: str, payload: dict) -> dict:
        send_gate.check_from_thread()
        response = self._client.post(path, json=payload)
        response.raise_for_status()
        return response.json()


class RemoteEmbedder(_RemoteModelClient):
    """Embedder that delegates to the embedder app's POST /embed."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = self._post("/embed", {"texts": texts})
        # Record the model that ACTUALLY produced these vectors (the most
        # accurate stamping source) so enrichment stamps + the drift filter agree.
        _set_effective_model(resp.get("model"))
        return resp["embeddings"]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class RemoteReranker(_RemoteModelClient):
    """Reranker that delegates to the embedder app's POST /rerank."""

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        return self._post("/rerank", {"query": query, "documents": documents})["scores"]


# --- N-endpoint weighted-concurrent routing --------------------------------------
#
# Health-preference cache: which configured endpoint(s) the health sampler
# most recently probed as unhealthy or disabled, so the router can EXCLUDE such a
# candidate from the weighted draw entirely instead of drawing it cold. Absent/
# never-probed data fails open to "believed healthy" — a fresh candidate is always
# worth including. TTL-gated (cadence: EMBEDDER_HEALTH_SAMPLE_INTERVAL_SEC, the same
# setting the health sampler ticks on) so the router NEVER hits the DB on every
# embed/rerank call — only at most once per interval, regardless of call volume.

_health_cache: dict[str, str] = {}
_health_cache_at: float | None = None


async def _fetch_health_snapshot_async() -> dict[str, str]:
    """One-shot async read of every embedder_health row's (url -> status)."""
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine  # noqa: PLC0415

    from ..shared.platform.engine import (  # noqa: PLC0415
        _is_postgres,
        _pgbouncer_connect_args,
        memory_database_url,
    )
    from ..repositories.embedder_health import list_all  # noqa: PLC0415

    # A FRESH, throwaway engine — never the shared, POOLED engine of shared/platform/engine.py.
    # This function runs inside embed/rerank's off-event-loop worker
    # thread via asyncio.run() below, which spins up its OWN event loop
    # for that thread; asyncpg/aiosqlite connections are loop-affine, so a
    # connection checked out from the app's shared pool here could later be
    # returned to (or reused from) the real event loop and break there. Creating
    # and disposing a dedicated engine within this one call has no such cross-loop
    # connection to leak — the small per-refresh connection cost is the trade,
    # amortized by the TTL gate below to at most once per interval.
    #
    # Behind PgBouncer in transaction-pooling mode (docker-compose.yml POOL_MODE),
    # an asyncpg engine with prepared-statement caching ON eventually hits
    # DuplicatePreparedStatementError once the pooler hands this connection a
    # backend another engine already prepared a statement on — reuses shared/platform/engine.py's
    # own connect_args (see _pgbouncer_connect_args's docstring) rather than
    # hand-rolling a second copy; SQLite (test-only) needs none of this.
    url = memory_database_url()
    connect_args = _pgbouncer_connect_args() if _is_postgres(url) else {}
    engine = create_async_engine(url, connect_args=connect_args, hide_parameters=True)
    try:
        async with AsyncSession(engine) as session:
            rows = await list_all(session)
        return {row.url: row.status for row in rows}
    finally:
        await engine.dispose()


def _refresh_health_cache_if_stale() -> None:
    """TTL-gated read-through (mirrors the gateway's own read-throughs
    for model discovery and pool burn rate) — refreshes _health_cache at most once per
    EMBEDDER_HEALTH_SAMPLE_INTERVAL_SEC, regardless of call volume. Not role-gated like
    those two precedents: they skip entirely on role=all/jobs because THEIR cache is
    already kept warm in-process by a same-role periodic writer. This cache has no
    in-process writer, so every role reads through on the same TTL.
    Fails open on any error: the previous (possibly stale or still-empty) cache is
    left untouched, never raised.
    """
    global _health_cache, _health_cache_at
    now = time.monotonic()
    interval = max(get_settings().embedder_health_sample_interval_sec, 1)
    if _health_cache_at is not None and now - _health_cache_at < interval:
        return
    _health_cache_at = now
    try:
        _health_cache = asyncio.run(_fetch_health_snapshot_async())
    except Exception as exc:  # noqa: BLE001 — fail-open: keep the previous cache
        logger.debug(f"[memory] embedder health cache refresh failed: {type(exc).__name__}")


def reset_health_cache() -> None:
    """Drop the cached health, so the next routing decision reads it again."""
    global _health_cache, _health_cache_at
    _health_cache = {}
    _health_cache_at = None


def _endpoint_believed_healthy(url: str) -> bool:
    """True unless *url*'s cached health snapshot says "unhealthy" or "disabled" — an unknown
    or never-probed url defaults to healthy (fail-open bias toward including a
    fresh candidate in the routing pool)."""
    _refresh_health_cache_if_stale()
    return _health_cache.get(url) not in ("unhealthy", "disabled")


def _healthy_candidate_indices(endpoints: list[EmbedderEndpointConfig]) -> list[int]:
    """Indices of every endpoint currently believed healthy, or — when
    NOTHING looks healthy — every index (fail-open: generalizes the old
    "default to index 0" bias to "consider everyone" now that selection is a
    weighted draw rather than a single priority chain). Recomputed on every call:
    recovery is never sticky, so a candidate excluded on one call re-enters the
    pool the instant its cached health recovers."""
    healthy = [
        i for i, endpoint in enumerate(endpoints) if _endpoint_believed_healthy(endpoint.url)
    ]
    return healthy or list(range(len(endpoints)))


def _effective_weight(endpoint: EmbedderEndpointConfig) -> float:
    """*endpoint*'s routing weight: its own admin-pinned value if set, else the
    adaptive weight embedder_weights derives from its observed call latency."""
    if endpoint.weight is not None:
        return endpoint.weight
    return embedder_weights.adaptive_weight(endpoint.url)


def _weighted_choice(
    candidates: list[int], weights: list[float], *, rng: random.Random | None = None
) -> int:
    """One weighted-random draw from *candidates* (parallel to *weights*) — a
    thin, directly-testable wrapper over random.choices so callers (tests
    included) can inject a seeded Random for determinism."""
    return (rng or random).choices(candidates, weights=weights, k=1)[0]


class _EndpointPool:
    """Lazily-built per-endpoint clients + weighted-concurrent call dispatch,
    shared by RouterEmbedder/RouterReranker below."""

    def __init__(
        self,
        endpoints: list[EmbedderEndpointConfig],
        build: Callable[[EmbedderEndpointConfig], Any],
    ) -> None:
        self._endpoints = endpoints
        self._build = build
        self._clients: list[Any | None] = [None] * len(endpoints)

    def _client(self, index: int) -> Any:
        if self._clients[index] is None:
            self._clients[index] = self._build(self._endpoints[index])
        return self._clients[index]

    def call(self, method: str, *args: Any) -> Any:
        """Call *method* on a weighted-random draw among the believed-healthy
        candidates (see _healthy_candidate_indices/_effective_weight).
        On an "unavailable"-classified failure (see
        _classify_embed_exception), the failed candidate is dropped from the
        remaining pool and a fresh weighted draw is made among what's left. A
        "rejected" failure propagates immediately — no failover, since a
        different endpoint can't change a payload refusal. Re-raises the LAST
        failure once every candidate is exhausted. Records call latency
        (embedder_weights.record_call_latency) ONLY on the success path — a
        failed attempt must never feed the adaptive-weight signal."""
        remaining = _healthy_candidate_indices(self._endpoints)
        last_exc: BaseException | None = None
        while remaining:
            weights = [_effective_weight(self._endpoints[i]) for i in remaining]
            index = _weighted_choice(remaining, weights)
            remaining = [i for i in remaining if i != index]
            try:
                client = self._client(index)
                started = time.perf_counter()
                result = getattr(client, method)(*args)
            except Exception as exc:  # noqa: BLE001 — reraised below, immediately or after exhausting
                if _classify_embed_exception(exc) == "rejected":
                    raise
                last_exc = exc
                continue
            embedder_weights.record_call_latency(
                self._endpoints[index].url, time.perf_counter() - started
            )
            return result
        assert last_exc is not None  # endpoints is non-empty — get_embedder/get_reranker guard this
        raise last_exc


class RouterEmbedder:
    """Embedder over 2+ endpoints, weighted-concurrent routing (config
    resolution: effective_embedder_endpoints()) — same construction/error posture
    as RemoteEmbedder, plus a weighted-random draw with inline failover across
    the remaining candidates. Never constructed for exactly 1 endpoint
    (get_embedder() bypasses straight to a bare RemoteEmbedder then — nothing to
    route between with a single candidate)."""

    def __init__(self, endpoints: list[EmbedderEndpointConfig]) -> None:
        self._pool = _EndpointPool(
            endpoints, lambda ep: RemoteEmbedder(url=ep.url, token=ep.auth_token)
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._pool.call("embed_documents", texts)

    def embed_query(self, text: str) -> list[float]:
        return self._pool.call("embed_query", text)


class RouterReranker:
    """Reranker twin of RouterEmbedder — see its docstring."""

    def __init__(self, endpoints: list[EmbedderEndpointConfig]) -> None:
        self._pool = _EndpointPool(
            endpoints, lambda ep: RemoteReranker(url=ep.url, token=ep.auth_token)
        )

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        return self._pool.call("rerank", query, documents)
