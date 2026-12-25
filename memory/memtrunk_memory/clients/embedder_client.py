"""Embedder/reranker clients for the gateway.

The slim client half of the former embedder module. The ONNX model code lives in the
standalone `embedder/` app and, for the opt-in provider "local", in `local_embedder.py`
through the optional fastembed extra. With the default provider the gateway holds no model
code and never imports fastembed. This module:

  - Embedder/Reranker protocols — the seam recall/enrichment call.
  - RemoteEmbedder/RemoteReranker — POST to the embedder app's /embed, /rerank.
  - LocalEmbedder (from local_embedder.py) — in-process embedding, provider="local".
  - FakeEmbedder/FakeReranker — deterministic in-process doubles for the test
    suite (provider="fake"; no network, no models).
  - probe_embedder_health() — the /healthz probe shared by the Memory page test
    button and the background health sampler.
  - effective_embedder_endpoints() / RouterEmbedder / RouterReranker — N-endpoint
    weighted-concurrent routing behind the same get_embedder()/get_reranker() seam: each embed/
    rerank call draws a weighted-random candidate from the endpoints currently
    believed healthy (an admin-pinned per-endpoint weight if set, else an
    adaptive weight derived from that endpoint's own recent call latency —
    embedder_weights.py), retrying among the remaining candidates on an
    "unavailable"-classified failure (never on "rejected" — the payload itself
    was refused, a different endpoint can't help). Exactly 1 configured
    endpoint bypasses the router entirely and resolves to a bare
    RemoteEmbedder/RemoteReranker, unchanged from before this feature — there
    is nothing to route between with a single candidate.

Provider seam (`memory_embedding_provider` / `memory_reranker_provider`):
Embedder: "remote" | "local" | "fake" | "none" (default "remote"). Reranker: "remote" |
"fake" | "none" (default "none"). "remote" resolves to the remote embedder when a URL is
configured, else None. "local" resolves to the in-process LocalEmbedder, or to None when
fastembed is missing. Every construction is fail-open: a missing URL / unreachable embedder
/ unavailable model degrades recall/enrichment, never breaks a proxied request.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
import random
import re
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from ..shared.platform.vector_type import VECTOR_DIM
from ..shared.platform.logs import logger
from ..shared._recall_executor import run_on_recall_executor
from ..shared.runtime_config import (
    bool_setting,
    effective_embedder_timeout_sec,
    get_settings,
    list_setting,
    server_settings,
    str_setting,
)
from . import embedder_weights
from .local_embedder import (
    LOCAL_MODEL_NAME,
    MODEL_FETCH_HINT,
    build_local_embedder,
    configured_model_cached,
    configured_model_verified,
)


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[float]: ...


# Why a failed embed failed, for callers that must decide whether the DATA is at
# fault: only "rejected" (the embedder answered and refused) is attributable to a
# row — see embed_documents_classified.
EmbedFailureKind = Literal["none", "rejected", "unavailable"]

# HTTP statuses that mean the request never reached a healthy embedder: the reverse
# proxy in front of it answered instead (rolling restart, model warm-up) or the
# embedder shed load. The payload was never judged, so these are NOT attributable.
_GATEWAY_STATUSES = frozenset({429, 502, 503, 504})


def _classify_embed_exception(exc: BaseException) -> EmbedFailureKind:
    """Attribute an embed/rerank call FAILURE to "rejected" (a non-gateway HTTP
    status — the embedder read the payload and refused it) or "unavailable"
    (everything else: a gateway-class status, a transport failure, or any other
    exception) — see EmbedFailureKind above. The ONE decision point
    shared by embed_documents_classified() (what it returns as `kind`) and the
    weighted-concurrent router below (whether to advance to the next candidate) —
    never duplicate this logic at either call site.
    """
    import httpx  # noqa: PLC0415 — keep module import light

    if isinstance(exc, httpx.HTTPStatusError):
        return "unavailable" if exc.response.status_code in _GATEWAY_STATUSES else "rejected"
    return "unavailable"


_WORD_RE = re.compile(r"\w+")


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


# --- remote provider: the isolated embedder app -------------------------------
#
# Blocking httpx clients ON PURPOSE: every call site already runs the embedder/
# reranker through asyncio.to_thread (the ONNX-off-the-event-loop rule), so a
# sync client slots into the same seam with zero call-site changes. Errors
# (timeout, 5xx, embedder down) propagate to the callers' existing fail-open
# handling — recall degrades to lexical/concept, enrichment stores a null
# embedding for the re-embed sweep to heal later.


def _server_connection_override(key: str) -> str:
    """Runtime (admin-set) embedder connection value from server settings — lets
    an operator point the gateway at an embedder (even a GPU box) from the Memory
    page with no restart. Fails open to "" whenever server settings can't be read."""
    return str_setting(key)


def effective_embedder_url() -> str:
    """Admin server setting first, env fallback — the single source of truth for
    where remote embed/rerank calls go."""
    return (
        _server_connection_override("memoryEmbedderUrl").strip()
        or get_settings().memory_embedder_url
    )


def effective_embedder_token() -> str:
    return (
        _server_connection_override("memoryEmbedderAuthToken")
        or get_settings().memory_embedder_auth_token
    )


@dataclass(frozen=True, slots=True)
class EmbedderEndpointConfig:
    """One configured embedder/reranker endpoint — see effective_embedder_endpoints().

    *weight* is the admin-pinned routing weight, or None to draw the
    endpoint's share from its own adaptive latency signal instead
    (embedder_weights.adaptive_weight). Unlike *url*/*auth_token*, list ORDER no
    longer carries any ranking meaning — routing is weighted-concurrent, not
    priority-ordered failover."""

    url: str
    auth_token: str | None = field(default=None, repr=False)
    weight: float | None = None


# Defensive backstop only — full validation of an admin-supplied endpoint list is
# the settings PUT handler's job; this just stops a malformed or huge stored array
# from building an unbounded candidate chain.
MAX_EMBEDDER_ENDPOINTS = 5
_endpoints_truncated_warned = False

# The pinned-weight ceiling — the HTTP bound on an admin-pinned weight and
# _coerce_weight's stored-value bound below share this one literal so they can never
# drift apart. Distinct from embedder_weights._MAX_ADAPTIVE_WEIGHT, which caps the
# independently-derived ADAPTIVE weight — the two share this value by design
# coincidence, not because they're the same constant.
MAX_EMBEDDER_WEIGHT = 1000.0


def _warn_endpoints_truncated(count: int) -> None:
    """Throttled to once per process (until reset_model_singletons()) — mirrors
    _warn_no_embedder_url so a too-long memoryEmbedderEndpoints list logs once, not
    on every effective_embedder_endpoints() call (the health sampler calls
    this every tick)."""
    global _endpoints_truncated_warned
    if _endpoints_truncated_warned:
        return
    _endpoints_truncated_warned = True
    logger.warn(
        f"[memory] memoryEmbedderEndpoints has {count} entries, "
        f"truncating to {MAX_EMBEDDER_ENDPOINTS}"
    )


def _coerce_weight(raw: Any) -> float | None:
    """Float-coerce an admin JSON-array entry's ``weight``; missing,
    non-numeric, zero, negative, or over the MAX_EMBEDDER_WEIGHT ceiling (matching
    EmbedderEndpointInput.weight's gt=0/le=MAX_EMBEDDER_WEIGHT HTTP bound) all
    resolve to None (adaptive) — a malformed or out-of-range stored value is not
    fatal, the endpoint just falls back to adaptive weighting rather than breaking
    the whole settings read OR handing random.choices a weight vector that sums to
    zero or less, which raises ValueError (a single non-positive weight alongside
    positive siblings is merely never drawn, never an error)."""
    if raw is None:
        return None
    try:
        weight = float(raw)
    except (TypeError, ValueError):
        return None
    return weight if 0 < weight <= MAX_EMBEDDER_WEIGHT else None


def effective_embedder_endpoints() -> list[EmbedderEndpointConfig]:
    """Configured embedder/reranker endpoints for weighted-concurrent routing.

    Precedence:
      1. A non-empty admin `memoryEmbedderEndpoints` JSON array wins OUTRIGHT,
         verbatim, in order — each entry is
         `{"url": ..., "authToken": ..., "weight": ...}`; entries missing a url
         are skipped. `weight` is optional per entry: omitted/null/invalid/
         out-of-range means "adaptive" (see embedder_weights.adaptive_weight;
         see _coerce_weight for the exact (0, 1000] acceptance range), a
         positive number at or below 1000 pins that endpoint's routing weight.
      2. Otherwise: entry 0 is today's single effective_embedder_url()/
         effective_embedder_token() pair, UNCHANGED — followed by
         MEMORY_EMBEDDER_URL_2/_3 (with their _AUTH_TOKEN_2/_3 siblings) for any
         slot whose url is set, skipping unset slots but preserving order. Every
         entry built on this path carries weight=None (adaptive) — there is no
         numbered-env-var pinning mechanism. If entry 0's url is empty/unset
         (today's "no embedder configured" state), returns [] rather than
         synthesizing a bogus entry from a numbered slot.

    Every url is right-stripped of a trailing "/". Capped at
    MAX_EMBEDDER_ENDPOINTS (see its own docstring). List ORDER carries no
    ranking meaning any more — it is preserved only for stable display.
    """
    admin_list = list_setting("memoryEmbedderEndpoints")
    if admin_list:
        endpoints = [
            EmbedderEndpointConfig(
                url=str(entry["url"]).rstrip("/"),
                auth_token=entry.get("authToken") or None,
                weight=_coerce_weight(entry.get("weight")),
            )
            for entry in admin_list
            if isinstance(entry, dict) and entry.get("url")
        ]
    else:
        endpoints = []
        primary_url = effective_embedder_url().rstrip("/")
        if primary_url:
            endpoints.append(
                EmbedderEndpointConfig(
                    url=primary_url, auth_token=effective_embedder_token() or None
                )
            )
            settings = get_settings()
            for url_attr, token_attr in (
                ("memory_embedder_url_2", "memory_embedder_auth_token_2"),
                ("memory_embedder_url_3", "memory_embedder_auth_token_3"),
            ):
                if url := getattr(settings, url_attr):
                    endpoints.append(
                        EmbedderEndpointConfig(
                            url=url.rstrip("/"), auth_token=getattr(settings, token_attr) or None
                        )
                    )
    if len(endpoints) > MAX_EMBEDDER_ENDPOINTS:
        _warn_endpoints_truncated(len(endpoints))
        endpoints = endpoints[:MAX_EMBEDDER_ENDPOINTS]
    return endpoints


def effective_reranker_provider() -> str:
    """Effective reranker provider — admin toggle first, env fallback.

    The admin toggle PROMOTES as well as gates: enabling it on a deployment whose
    env says "none" resolves to "remote", because turning the cross-encoder back
    on from the Memory page with no redeploy is the toggle's whole purpose. An
    unset toggle defers to the env value, so an operator's MEMORY_RERANKER_PROVIDER
    is never silently overridden, and "fake" is preserved verbatim.
    """
    env = get_settings().memory_reranker_provider
    if not bool_setting("memoryRerankerEnabled", default=env != "none"):
        return "none"
    return env if env != "none" else "remote"


def effective_embedder_provider() -> str:
    """Effective embedder provider — admin toggle first, env fallback.

    Mirrors effective_reranker_provider() exactly (same promote-and-gate shape): the
    toggle PROMOTES as well as gates, so enabling it on a deployment whose env says
    "none" resolves to "remote" — turning embedding back on from the Memory page with
    no redeploy is the point. An unset toggle defers to the env value, so an operator's
    MEMORY_EMBEDDING_PROVIDER is never silently overridden, and "fake" is preserved
    verbatim.
    """
    env = get_settings().memory_embedding_provider
    if not bool_setting("memoryEmbedderEnabled", default=env != "none"):
        return "none"
    return env if env != "none" else "remote"


def _no_answer(status: str, last_error: str | None) -> dict[str, Any]:
    """The probe result without a /healthz body: no URL, or a failed request."""
    return {
        "status": status,
        "latencyMs": None,
        "model": None,
        "dim": None,
        "reranker": False,
        "rerankerModel": None,
        "rerankerEnabled": None,
        "version": None,
        "lastError": last_error,
        "embedderState": None,
    }


async def probe_embedder_health(url: str | None = None, token: str | None = None) -> dict[str, Any]:
    """Probe an embedder's /healthz endpoint. Never raises — a network/HTTP failure
    reports status "unhealthy" with the error in lastError. embedderState is the model
    load state as the embedder sends it, or None when there is none.

    *url*/*token* default to the EFFECTIVE embedder (admin setting
    first, env fallback) when omitted, preserving every existing zero-arg call
    site unchanged: the Memory page "Test connection" button
    and the gateway's background health sampler, both of
    which still probe only the single effective endpoint. Pass both explicitly to
    probe a SPECIFIC configured endpoint instead — this module's own
    validate_embedder_dim() loop below does, and a future per-endpoint sampler/
    test-connection route will too.

    NEVER put the auth token in lastError or any log: it is only ever sent as a
    header value, never interpolated into a message, so an httpx exception string
    can't echo it either.
    """
    import httpx  # noqa: PLC0415 — keep module import light

    resolved_url = (url if url is not None else effective_embedder_url()).rstrip("/")
    if not resolved_url:
        return _no_answer("disabled", None)
    resolved_token = token if token is not None else effective_embedder_token()
    headers = {"Authorization": f"Bearer {resolved_token}"} if resolved_token else {}
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{resolved_url}/healthz", headers=headers)
            response.raise_for_status()
            body = response.json()
    except Exception as exc:  # noqa: BLE001 — the whole point is reporting failures
        return _no_answer("unhealthy", f"{type(exc).__name__}: {exc}")
    # Feed the cached model identity from the probe too, so recall's
    # drift filter + display have a value even before the first /embed of a process.
    if isinstance(body.get("model"), str):
        _set_effective_model(body["model"])
    return {
        "status": "ok" if body.get("embedder") else "unhealthy",
        "latencyMs": round((time.perf_counter() - start) * 1000, 1),
        "model": body.get("model"),
        "dim": body.get("dim"),
        "reranker": bool(body.get("reranker")),
        # The embedder reports which reranker model actually
        # loaded (which cascade tier won) — the gateway displays it from here
        # rather than local config, which it no longer carries. None-tolerant: an
        # older embedder that omits the field yields None everywhere.
        "rerankerModel": body.get("rerankerModel"),
        # Whether the embedder's effective provider is not "none". None when an older
        # embedder omits the field, so a caller can tell "off" from "unknown".
        "rerankerEnabled": body.get("rerankerEnabled"),
        "version": body.get("version"),
        "lastError": None,
        "embedderState": body.get("embedderState"),
    }


class _RemoteModelClient:
    """Shared HTTP plumbing for the embedder app's /embed and /rerank endpoints."""

    def __init__(self, *, url: str | None = None, token: str | None = None) -> None:
        import httpx  # noqa: PLC0415 — keep module import light

        # url/token default to the EFFECTIVE embedder (unchanged single-
        # endpoint resolution) when omitted — every existing zero-arg construction
        # site keeps working byte-identically. RouterEmbedder/RouterReranker below
        # pass both explicitly, one per configured endpoint.
        base_url = (url if url is not None else effective_embedder_url()).rstrip("/")
        if not base_url:
            raise ValueError("remote embedder requires MEMORY_EMBEDDER_URL or the admin setting")
        headers = {}
        resolved_token = token if token is not None else effective_embedder_token()
        if resolved_token:
            headers["Authorization"] = f"Bearer {resolved_token}"
        self._client = httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=effective_embedder_timeout_sec(),
        )

    def _post(self, path: str, payload: dict) -> dict:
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
# most recently probed as unhealthy, so the router can EXCLUDE a known-down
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
    already kept warm in-process by a same-role periodic writer; this cache has no
    such writer yet (the health sampler probes only the effective endpoint, not every
    configured one) — every role reads through on the same TTL until it does.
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


def _endpoint_believed_healthy(url: str) -> bool:
    """True unless *url*'s cached health snapshot says "unhealthy" — an unknown or
    never-probed url defaults to healthy (fail-open bias toward including a
    fresh candidate in the routing pool)."""
    _refresh_health_cache_if_stale()
    return _health_cache.get(url) != "unhealthy"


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


# --- factories: lazy module-level singletons, fail-open -----------------------

_embedder: Embedder | None = None
_embedder_loaded = False
_reranker: Reranker | None = None
_reranker_loaded = False
_no_url_warned = False

# The gateway sources the embedding-model IDENTITY from the embedder
# (never its own Settings). `_effective_embedder_model` is the last model the
# embedder reported — via a /embed response (RemoteEmbedder — the model that
# actually produced the vector) or the cached /healthz probe. Enrichment stamps
# it, recall's dense-search filter + the re-embed drift target read it, and the
# dense-search model predicate compares against this exact literal.
_FAKE_MODEL = "fake"
_effective_embedder_model: str | None = None


def _set_effective_model(model: str | None) -> None:
    global _effective_embedder_model
    if model:
        _effective_embedder_model = model


def current_embedder_model() -> str | None:
    """The embedder's currently-reported embedding-model name, or None if it has
    neither embedded nor been probed yet this process (callers fail-open: recall
    skips the dense stage, enrichment skips the tick)."""
    return _effective_embedder_model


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
    elif endpoints := effective_embedder_endpoints():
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
    request. A remote embedder counts as live unless its cached health probe says unhealthy, so the
    answer can be one probe interval old. It reads that cache with ``asyncio.run``, so call it
    off the event loop."""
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
        _endpoint_believed_healthy(endpoint.url) for endpoint in effective_embedder_endpoints()
    ):
        return state(
            "the embedder failed its last health probe",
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
    elif endpoints := effective_embedder_endpoints():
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
    global _effective_embedder_model, _health_cache, _health_cache_at
    global _endpoints_truncated_warned
    for client in (*_httpx_clients_to_close(_embedder), *_httpx_clients_to_close(_reranker)):
        with contextlib.suppress(Exception):
            client.close()
    _embedder = None
    _embedder_loaded = False
    _reranker = None
    _reranker_loaded = False
    _no_url_warned = False
    _endpoints_truncated_warned = False
    _effective_embedder_model = None
    _health_cache = {}
    _health_cache_at = None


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


async def _validate_one_endpoint_dim(
    endpoint: EmbedderEndpointConfig, *, attempts: int, delay_sec: float
) -> tuple[int | None, str | None]:
    """One endpoint's dim probe+assert — the per-entry body of
    validate_embedder_dim() below. Returns (dim, model) once reachable (even on a
    dim MISMATCH, so the cross-endpoint model-name check still sees it), or
    (None, None) if never reachable within *attempts*."""
    for attempt in range(attempts):
        try:
            health = await probe_embedder_health(endpoint.url, endpoint.auth_token)
            dim, model = health.get("dim"), health.get("model")
        except Exception as exc:  # noqa: BLE001 — validation must never break boot
            logger.warn(f"[memory] embedder dim validation: probe failed ({exc})")
            dim, model = None, None
        if dim is not None:
            if dim == VECTOR_DIM:
                logger.info(f"[memory] embedder dim OK: {dim} == VECTOR_DIM ({endpoint.url})")
            else:
                logger.error(
                    f"[memory] EMBEDDER DIM MISMATCH ({endpoint.url}): embedder reports "
                    f"dim={dim} but session_memory.embedding is vector({VECTOR_DIM}). "
                    f"The store cannot index vectors from this embedder, so dense recall "
                    f"fails for new rows. Point the embedder at a {VECTOR_DIM}-d model "
                    f"or migrate the schema. Serving continues (fail-open) and recall "
                    f"degrades to lexical/concept."
                )
            return dim, model
        if attempt < attempts - 1:
            await asyncio.sleep(delay_sec)
    logger.warn(
        f"[memory] embedder dim validation skipped ({endpoint.url}) — unreachable at "
        f"boot (the health sampler keeps probing; dense recall stays fail-open)"
    )
    return None, None


async def validate_embedder_dim(*, attempts: int = 3, delay_sec: float = 2.0) -> None:
    """Probe EVERY configured embedder endpoint's
    /healthz and assert each reported
    ``dim`` matches ``VECTOR_DIM``, the fixed ``session_memory.embedding`` width. A
    mismatch means that endpoint's vectors can't be stored/indexed, so dense recall
    would silently fail for rows it embeds; logged LOUDLY (``logger.error``) per
    endpoint but strictly FAIL-OPEN — never raises, never fails the caller — matching the
    memory subsystem's posture. Each endpoint retries a few times so a
    co-located embedder still coming up at boot is caught; one never reachable is
    skipped (the health sampler keeps probing).

    It additionally WARNS (never errors — a subtler misconfiguration than a
    dim mismatch, and not attributable to any single endpoint) when two-or-more
    endpoints report the SAME dim but DIFFERENT model names: same vector width,
    wrong semantic space — recall would quietly mix vectors from different
    embedding models with no dimension-level signal to catch it.

    No production code calls this function, and the memory service does not run it at startup.
    The production check is ``service_workers.probe_embedder_dim``. ``start_embedder_dim_probe``
    starts it from the app startup and repeats it on a timer.
    """
    endpoints = effective_embedder_endpoints()
    if not endpoints:
        logger.warn("[memory] embedder dim validation skipped — no embedder endpoint configured")
        return
    models_by_dim: dict[int, set[str]] = defaultdict(set)
    for endpoint in endpoints:
        dim, model = await _validate_one_endpoint_dim(
            endpoint, attempts=attempts, delay_sec=delay_sec
        )
        if dim is not None and model:
            models_by_dim[dim].add(model)
    for dim, models in models_by_dim.items():
        if len(models) > 1:
            logger.warn(
                f"[memory] EMBEDDER MODEL MISMATCH: {sorted(models)} all report dim={dim} "
                f"but different model names — recall may silently mix vectors from "
                f"different semantic spaces despite matching width"
            )


_BATCH_SIZE_PUSH_TIMEOUT_SEC = 5.0
# A reranker switch can cold-load the model inside the embedder's POST /config handler, so this
# call needs far more room than the batch-size push. The settings save runs it in the background.
_RERANKER_PUSH_TIMEOUT_SEC = 30.0


async def _send_config_request(
    endpoint: EmbedderEndpointConfig,
    method: str,
    payload: dict[str, Any] | None,
    *,
    timeout: float,
    action: str,
) -> bool:
    """Send one /config request to one endpoint with that endpoint's own token. Never raises.

    The log line carries the exception type name and the HTTP status only: str(HTTPStatusError)
    embeds the URL."""
    import httpx  # noqa: PLC0415 — keep module import light

    headers = {"Authorization": f"Bearer {endpoint.auth_token}"} if endpoint.auth_token else {}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.request(
                method, f"{endpoint.url}/config", json=payload, headers=headers
            )
            response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 — fail-open is the whole point
        status = f" {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else ""
        logger.warn(f"[memory] failed to {action}: {type(exc).__name__}{status}")
        return False
    return True


async def _send_config_requests(
    method: str,
    payload: dict[str, Any] | None,
    *,
    timeout: float,
    action: str,
    endpoints: Sequence[EmbedderEndpointConfig] | None = None,
) -> list[tuple[EmbedderEndpointConfig, bool]]:
    """Send one /config request to every endpoint at once, or to *endpoints* when given.

    Returns each endpoint with whether it accepted the request. One failing endpoint never delays
    or cancels the others."""
    targets = effective_embedder_endpoints() if endpoints is None else endpoints
    results = await asyncio.gather(
        *(
            _send_config_request(endpoint, method, payload, timeout=timeout, action=action)
            for endpoint in targets
        )
    )
    return list(zip(targets, results, strict=True))


def _all_accepted(outcomes: list[tuple[EmbedderEndpointConfig, bool]]) -> bool:
    """True only when every endpoint accepted the request. False when none is configured."""
    return bool(outcomes) and all(accepted for _, accepted in outcomes)


async def push_onnx_batch_size(value: int) -> bool:
    """POST the admin-chosen ONNX sub-batch size to the /config of every embedder endpoint.

    Never raises, and returns False (logged) when any endpoint fails, so the settings save never
    fails because an embedder is unreachable. The gateway's own DB row is the durable state. This
    call is the best-effort delivery of it to each embedder's process-local override."""
    return _all_accepted(
        await _send_config_requests(
            "POST",
            {"embedderOnnxBatchSize": value},
            timeout=_BATCH_SIZE_PUSH_TIMEOUT_SEC,
            action="push embedder onnx batch size",
        )
    )


async def _clear_overrides() -> list[tuple[EmbedderEndpointConfig, bool]]:
    return await _send_config_requests(
        "DELETE",
        None,
        timeout=_BATCH_SIZE_PUSH_TIMEOUT_SEC,
        action="clear embedder onnx batch size override",
    )


async def clear_onnx_batch_size_override_accepted() -> list[EmbedderEndpointConfig]:
    """DELETE the runtime overrides of every embedder endpoint. Returns the endpoints that accepted.

    DELETE /config clears BOTH the onnx batch size and the reranker switch, so a caller that still
    wants a stored reranker switch must push it again to the endpoints that cleared. Same
    fail-open contract as push_onnx_batch_size()."""
    return [endpoint for endpoint, accepted in await _clear_overrides() if accepted]


async def clear_onnx_batch_size_override() -> bool:
    """DELETE the runtime overrides of every embedder endpoint, reverting them to their env defaults.

    True only when every endpoint accepted. Same fail-open contract as push_onnx_batch_size()."""
    return _all_accepted(await _clear_overrides())


async def push_reranker_enabled(
    value: bool | None, *, endpoints: Sequence[EmbedderEndpointConfig] | None = None
) -> bool:
    """POST the admin-chosen reranker switch to the /config of every embedder endpoint, or of
    *endpoints* when given. None sends a JSON null, which clears only the reranker override of the
    embedder. An embedder older than 1.12.0 answers 422 to a null. Same fail-open contract as
    push_onnx_batch_size()."""
    return _all_accepted(
        await _send_config_requests(
            "POST",
            {"rerankerEnabled": value},
            timeout=_RERANKER_PUSH_TIMEOUT_SEC,
            action="push embedder reranker switch",
            endpoints=endpoints,
        )
    )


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
