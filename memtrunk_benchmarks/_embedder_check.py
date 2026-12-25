"""The check of the embedder service that runs before a real scale benchmark run."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Final

import httpx

_HTTP_TIMEOUT_SEC: Final = 30.0
_LOAD_WAIT_LIMIT_SEC: Final = 120.0


class BenchmarkError(Exception):
    """A refused or failed run whose message is safe to print: it never holds a secret."""


@dataclass(frozen=True, slots=True)
class EmbedderService:
    url: str
    headers: dict[str, str]
    embedding_model: str
    reranker_model: str | None
    version: str | None


def _health_after_load(url: str) -> dict[str, Any]:
    """The health answer once no model load is pending. Each probe can start the next try, so a
    failed load can still recover."""
    deadline, waiting = time.monotonic() + _LOAD_WAIT_LIMIT_SEC, False
    while True:
        health = httpx.get(f"{url}/healthz", timeout=_HTTP_TIMEOUT_SEC).json()
        if not isinstance(health, dict):
            raise BenchmarkError("the /healthz answer of the embedder service is not a JSON object")
        # An absent field passes this guard, but a null does not.
        if not isinstance(health.get("embedder", False), bool):
            raise BenchmarkError(
                "the /healthz answer of the embedder service has an embedder field that is not a boolean"
            )
        state = health.get("embedderState")
        if health.get("embedder") or state not in ("loading", "failed"):
            return health
        if time.monotonic() >= deadline:
            raise BenchmarkError(
                f"the embedder service loaded no embedding model in {_LOAD_WAIT_LIMIT_SEC:.0f} s, "
                f"last state: {state}"
            )
        if not waiting:
            print("scale_bench: waiting for the embedder service to load", file=sys.stderr)
            waiting = True
        time.sleep(1.0)


def _optional_text(health: dict[str, Any], field: str) -> str | None:
    """A ``/healthz`` field that is a string, ``null`` or absent."""
    if (value := health.get(field)) is None or isinstance(value, str):
        return value
    raise BenchmarkError(
        f"the /healthz answer of the embedder service has a {field} field that is not a string"
    )


def check_embedder_service(*, reranker: bool) -> EmbedderService:
    """Fail loudly when the embedder, or in the ``on`` arm the reranker, cannot be reached before
    the run starts. The per-call checks then prove that each recall used them."""
    if not (url := os.environ.get("MEMORY_EMBEDDER_URL", "").rstrip("/")):
        raise BenchmarkError(
            "MEMORY_EMBEDDER_URL is not set. A real run needs the embedder service"
            + (" and its reranker, which --reranker on measures" if reranker else "")
            + ". Use --smoke for the offline stub run."
        )
    token = os.environ.get("MEMORY_EMBEDDER_AUTH_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        if reranker:
            rerank = httpx.post(
                f"{url}/rerank",
                json={"query": "probe", "documents": ["probe"]},
                headers=headers,
                timeout=_HTTP_TIMEOUT_SEC,
            )
            if rerank.status_code != 200:
                raise BenchmarkError(
                    f"--reranker on needs a reranker: the embedder service answered /rerank "
                    f"with HTTP {rerank.status_code}. Start the embedder with "
                    "MEMORY_RERANKER_PROVIDER=onnx."
                )
        health = _health_after_load(url)
    except httpx.InvalidURL:
        # The error text of httpx can quote a part of the URL, which can be a password.
        raise BenchmarkError("MEMORY_EMBEDDER_URL or a proxy variable is not a valid URL") from None
    except (httpx.HTTPError, ValueError) as exc:
        what = "reranker" if reranker else "embedder service"
        raise BenchmarkError(
            f"cannot reach the {what} at MEMORY_EMBEDDER_URL ({type(exc).__name__})"
        ) from None
    if not health.get("embedder"):
        raise BenchmarkError("the embedder service reports no embedding model loaded")
    if not isinstance(model := health.get("model"), str) or not model:
        raise BenchmarkError(
            "the /healthz answer of the embedder service has no model name in its model field"
        )
    return EmbedderService(
        url=url,
        headers=headers,
        embedding_model=model,
        reranker_model=(_optional_text(health, "rerankerModel") or "unknown") if reranker else None,
        version=_optional_text(health, "version"),
    )
