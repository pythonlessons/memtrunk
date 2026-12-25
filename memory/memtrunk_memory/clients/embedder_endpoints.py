"""Where the embedder is and which provider serves: the effective URL and token, the configured
endpoint list, the effective providers and the model identity that the embedder reports.

The other clients modules read effective_embedder_url(), effective_embedder_token() and
effective_embedder_endpoints() through this module at call time, so one patch here reaches them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..shared.platform.logs import logger
from ..shared.runtime_config import bool_setting, get_settings, list_setting, str_setting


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


def reset_truncation_warning() -> None:
    """Let the next too-long endpoint list warn again."""
    global _endpoints_truncated_warned
    _endpoints_truncated_warned = False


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


# The gateway sources the embedding-model IDENTITY from the embedder
# (never its own Settings). `_effective_embedder_model` is the last model the
# embedder reported — via a /embed response (RemoteEmbedder — the model that
# actually produced the vector) or the cached /healthz probe. Enrichment stamps
# it, recall's dense-search filter + the re-embed drift target read it, and the
# dense-search model predicate compares against this exact literal.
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


def reset_effective_model() -> None:
    """Forget the reported model, so the next /embed response or probe sets it again."""
    global _effective_embedder_model
    _effective_embedder_model = None
