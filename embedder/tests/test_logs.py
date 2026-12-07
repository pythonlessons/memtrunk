"""The embedder's own ring-buffer logger + /logs history + /logs/stream registration.

The SSE stream is exercised at the pub/sub level (what the route relies on) rather
than through TestClient streaming, which deadlocks on an open-ended event-stream.
"""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from embedder_service.app import create_app
from embedder_service.logging_ import logger


def _client() -> TestClient:
    return TestClient(create_app())


def test_logs_history_endpoint() -> None:
    logger.clear()
    logger.info("hello embedder logs")
    with _client() as c:
        r = c.get("/logs")
        assert r.status_code == 200
        assert any("hello embedder logs" in e["message"] for e in r.json()["logs"])


def test_logs_stream_route_registered() -> None:
    paths = {getattr(r, "path", None) for r in create_app().routes}
    assert "/logs" in paths
    assert "/logs/stream" in paths


async def test_logger_pubsub_delivers_to_subscriber() -> None:
    logger.clear()
    q = logger.subscribe()
    try:
        logger.info("live pubsub entry")
        entry = await asyncio.wait_for(q.get(), timeout=2.0)
        assert entry["level"] == "INFO"
        assert "live pubsub entry" in entry["message"]
    finally:
        logger.unsubscribe(q)


def test_ring_buffer_history_is_bounded() -> None:
    logger.clear()
    for i in range(5):
        logger.info(f"entry {i}")
    history = logger.get_history()
    assert [e["message"] for e in history][-3:] == ["entry 2", "entry 3", "entry 4"]
