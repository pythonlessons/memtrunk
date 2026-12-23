"""The embedder's own ring-buffer logger + /logs history + /logs/stream registration.

The SSE stream is exercised at the pub/sub level (what the route relies on) rather
than through TestClient streaming, which deadlocks on an open-ended event-stream.
"""

from __future__ import annotations

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from embedder_service import logging_
from embedder_service.app import create_app
from embedder_service.logging_ import logger

# Ends a wait that only broken code reaches, so it is no performance threshold.
_GIVE_UP_SEC = 30.0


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


def _log_on_another_thread(*messages: str) -> list[Exception]:
    """Log each message on one worker thread. Return what the log calls raised."""
    errors: list[Exception] = []

    def write() -> None:
        for message in messages:
            try:
                logger.info(message)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    thread = threading.Thread(target=write)
    thread.start()
    thread.join(_GIVE_UP_SEC)
    return errors


async def _take(q: asyncio.Queue[dict], count: int) -> list[str]:
    async with asyncio.timeout(_GIVE_UP_SEC):
        return [(await q.get())["message"] for _ in range(count)]


def test_a_log_call_on_another_thread_wakes_a_waiting_subscriber() -> None:
    async def scenario() -> None:
        q = logger.subscribe()
        try:
            waiting = asyncio.create_task(_take(q, 1))
            await asyncio.sleep(0)

            assert _log_on_another_thread("from a worker") == []
            assert await waiting == ["from a worker"]
        finally:
            logger.unsubscribe(q)

    # A plain loop: a task that lost its wake-up would block the teardown of `asyncio.Runner`.
    loop = asyncio.new_event_loop()
    # A debug loop raises for a call that is not safe from another thread.
    loop.set_debug(True)
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()


async def test_entries_of_two_threads_arrive_in_the_order_of_the_log_calls() -> None:
    q = logger.subscribe()
    try:
        assert _log_on_another_thread("one", "two") == []
        logger.info("three")

        assert await _take(q, 3) == ["one", "two", "three"]
    finally:
        logger.unsubscribe(q)


async def test_a_full_queue_drops_the_entry_without_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(logging_, "_SUBSCRIBER_QUEUE_SIZE", 2)
    reported: list[dict] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    q = logger.subscribe()
    try:
        assert _log_on_another_thread("one", "two", "three") == []
        await asyncio.sleep(0)

        assert await _take(q, 2) == ["one", "two"]
        assert q.empty()
        assert reported == []
    finally:
        logger.unsubscribe(q)
        loop.set_exception_handler(None)


def test_a_log_call_survives_a_closed_loop() -> None:
    async def subscribe() -> asyncio.Queue[dict]:
        return logger.subscribe()

    with asyncio.Runner() as runner:
        stale = runner.run(subscribe())
    with asyncio.Runner() as runner:
        live = runner.run(subscribe())
        try:
            logger.info("after the first loop closed")

            assert runner.run(_take(live, 1)) == ["after the first loop closed"]
        finally:
            logger.unsubscribe(stale)
            logger.unsubscribe(live)


def test_ring_buffer_history_is_bounded() -> None:
    logger.clear()
    for i in range(5):
        logger.info(f"entry {i}")
    history = logger.get_history()
    assert [e["message"] for e in history][-3:] == ["entry 2", "entry 3", "entry 4"]
