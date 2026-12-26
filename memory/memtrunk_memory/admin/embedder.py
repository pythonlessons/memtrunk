"""The standalone embedder app seen from the memory console: connection test, log history, log stream."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from ..clients.embedder_client import (
    effective_embedder_token,
    effective_embedder_url,
    probe_embedder_health,
)
from .envelope import AdminCall, AdminResult, AdminStream, MemoryActor

# 60s read timeout is 4x the embedder's 15s SSE keepalive, bounding idle stalls without
# dropping healthy streams.
_LOGS_STREAM_TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)
_DISABLED_ERROR = (
    "the embedder is disabled because its embedding provider is none "
    "(embedder env MEMORY_EMBEDDING_PROVIDER)"
)
_NO_URL_ERROR = "no embedder URL configured (in-process mode)"


async def probe_connection(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """Probe the explicit candidate endpoint and map the probe contract onto the response shape the
    console has always received. Never raises on an unreachable embedder: the payload carries the failure."""
    health = await probe_embedder_health(call.body["url"], call.body["authToken"])
    if health["status"] == "disabled":
        # A missing URL gives the same status, with no load state.
        error = _DISABLED_ERROR if health.get("embedderState") == "disabled" else _NO_URL_ERROR
        return AdminResult({"ok": False, "error": error})
    if health["lastError"] is not None:
        return AdminResult({"ok": False, "error": health["lastError"]})
    return AdminResult(
        {
            "ok": health["status"] == "ok",
            "model": health["model"],
            "dim": health["dim"],
            "reranker": health["reranker"],
            "rerankerModel": health["rerankerModel"],
            "version": health["version"],
            "latencyMs": health["latencyMs"],
        }
    )


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if (token := effective_embedder_token()) else {}


async def logs(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """The embedder's recent log history, fail-open: an unreachable embedder yields an empty list plus
    the error, never a 5xx."""
    url = effective_embedder_url().rstrip("/")
    if not url:
        return AdminResult({"logs": [], "error": "no embedder URL configured"})
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{url}/logs", headers=_auth_headers())
            resp.raise_for_status()
            return AdminResult({"logs": resp.json().get("logs", []), "error": None})
    except Exception as exc:  # noqa: BLE001 — surface the failure, never break the page
        return AdminResult({"logs": [], "error": f"{type(exc).__name__}: {exc}"})


async def logs_stream(actor: MemoryActor, call: AdminCall) -> AdminStream:
    """The embedder's log SSE. Fail-open: an unreachable embedder yields one comment frame and closes."""
    url = effective_embedder_url().rstrip("/")
    headers = _auth_headers()

    async def chunks() -> AsyncIterator[bytes]:
        if not url:
            yield b": no embedder URL configured\n\n"
            return
        try:
            async with httpx.AsyncClient(timeout=_LOGS_STREAM_TIMEOUT) as client:
                async with client.stream("GET", f"{url}/logs/stream", headers=headers) as resp:
                    resp.raise_for_status()
                    async for chunk in resp.aiter_bytes():
                        yield chunk
        except Exception as exc:  # noqa: BLE001 — degrade to a comment frame, never 5xx
            yield f": embedder logs unavailable: {type(exc).__name__}\n\n".encode()

    return AdminStream(
        chunks(), "text/event-stream", {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
