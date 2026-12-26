"""Calls that manage an embedder and do not embed: probe_embedder_health(), the /healthz probe
shared by the Memory page test button and the background health sampler, the vector dimension
check, and the push and clear calls for the /config overrides."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from ..shared.platform.logs import logger
from ..shared.platform.vector_type import VECTOR_DIM
from . import embedder_endpoints
from .embedder_endpoints import EmbedderEndpointConfig, _set_effective_model


def _no_answer(status: str, last_error: str | None) -> dict[str, Any]:
    """The probe result without a usable /healthz body."""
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


def _of_type(body: dict[str, Any], key: str, kind: type) -> Any:
    """The value of *key* only when its JSON type is *kind*, else None. A bool is not an int."""
    return value if type(value := body.get(key)) is kind else None


async def probe_embedder_health(url: str | None = None, token: str | None = None) -> dict[str, Any]:
    """Probe an embedder's /healthz endpoint. Never raises — a network/HTTP failure, or an
    answer that is not a JSON object, reports status "unhealthy" with the error in lastError.

    A field with a wrong JSON type reads as if the embedder did not send it. model, rerankerModel,
    version and embedderState (the model load state) are a string, else None. dim is an integer
    that is not a bool, else None. rerankerEnabled is a bool, else None. reranker is True only for
    JSON true.

    status is "ok" only when the embedder field is JSON true. Else it is "disabled" when
    embedderState is "disabled". Else it is "unhealthy". status is also "disabled", with no
    embedderState, when there is no URL to probe.

    *url*/*token* default to the EFFECTIVE embedder (admin setting
    first, env fallback) when omitted. The connection test, the health sampler and
    the dimension checks pass both, to probe one specific endpoint.

    NEVER put the auth token in lastError or any log: it is only ever sent as a
    header value, never interpolated into a message, so an httpx exception string
    can't echo it either.
    """
    import httpx  # noqa: PLC0415 — keep module import light

    resolved_url = (url if url is not None else embedder_endpoints.effective_embedder_url()).rstrip(
        "/"
    )
    if not resolved_url:
        return _no_answer("disabled", None)
    resolved_token = token if token is not None else embedder_endpoints.effective_embedder_token()
    headers = {"Authorization": f"Bearer {resolved_token}"} if resolved_token else {}
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{resolved_url}/healthz", headers=headers)
            response.raise_for_status()
            body = response.json()
    except Exception as exc:  # noqa: BLE001 — the whole point is reporting failures
        return _no_answer("unhealthy", f"{type(exc).__name__}: {exc}")
    if not isinstance(body, dict):
        return _no_answer("unhealthy", "the /healthz answer is not a JSON object")
    # Feed the cached model identity from the probe too, so recall's
    # drift filter + display have a value even before the first /embed of a process.
    if (model := _of_type(body, "model", str)) is not None:
        _set_effective_model(model)
    state = _of_type(body, "embedderState", str)
    if body.get("embedder") is True:
        status = "ok"
    else:
        status = "disabled" if state == "disabled" else "unhealthy"
    return {
        "status": status,
        "latencyMs": round((time.perf_counter() - start) * 1000, 1),
        "model": model,
        "dim": _of_type(body, "dim", int),
        "reranker": body.get("reranker") is True,
        # The embedder reports which reranker model actually
        # loaded (which cascade tier won) — the gateway displays it from here
        # rather than local config, which it no longer carries. None-tolerant: an
        # older embedder that omits the field yields None everywhere.
        "rerankerModel": _of_type(body, "rerankerModel", str),
        # Whether the embedder's effective provider is not "none". None when an older
        # embedder omits the field, so a caller can tell "off" from "unknown".
        "rerankerEnabled": _of_type(body, "rerankerEnabled", bool),
        "version": _of_type(body, "version", str),
        "lastError": None,
        "embedderState": state,
    }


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
    endpoints = embedder_endpoints.effective_embedder_endpoints()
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
    targets = embedder_endpoints.effective_embedder_endpoints() if endpoints is None else endpoints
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
