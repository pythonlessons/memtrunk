"""Shared constants, builders, fixtures and assert helpers of the embedder health alert tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from memtrunk_memory import service_workers
from memtrunk_memory.clients.embedder_client import EmbedderEndpointConfig
from memtrunk_memory.observability import embedder_health_alert
from memtrunk_memory.repositories import embedder_health, events
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

URL = "http://embedder.test:8080"
OTHER_URL = "http://other.test"
LINK = "#/system-health?tab=embedder"
THROTTLE_SEC = 12 * 3600
BUCKET = 1000
CONNECT_ERROR = "ConnectError: refused"
MIN_KEY = "embedderHealthMinConsecutiveFailures"
THROTTLE_KEY = "embedderHealthThrottleHours"


def _endpoint(url: str = URL) -> EmbedderEndpointConfig:
    return EmbedderEndpointConfig(url, "tok", None)


def _health(**over: Any) -> dict[str, Any]:
    return {
        "status": "ok",
        "latencyMs": 1.0,
        "model": "m",
        "dim": 384,
        "reranker": False,
        "rerankerModel": None,
        "rerankerEnabled": None,
        "version": "1",
        "lastError": None,
    } | over


def _unhealthy(last_error: str | None = CONNECT_ERROR) -> dict[str, Any]:
    return _health(status="unhealthy", lastError=last_error)


@pytest.fixture
def probe(db_engine, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """One configured endpoint whose probe answers whatever the test sets as ``return_value``."""
    spy = AsyncMock(return_value=_health())
    monkeypatch.setattr(service_workers, "effective_embedder_endpoints", lambda: [_endpoint()])
    monkeypatch.setattr(service_workers, "probe_embedder_health", spy)
    return spy


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Pin the throttle bucket: set ``bucket`` to move into another window."""
    pinned = SimpleNamespace(bucket=BUCKET, time=lambda: pinned.bucket * THROTTLE_SEC + 5.0)
    monkeypatch.setattr(embedder_health_alert, "time", pinned)
    return pinned


@pytest.fixture
def warn(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    spy = MagicMock()
    monkeypatch.setattr(service_workers.logger, "warn", spy)
    return spy


def _broken_sessionmaker() -> None:
    raise RuntimeError("outbox down")


@pytest.fixture
def outbox(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Make the next ``fail`` event writes fail inside ``emit_memory_event``, which then returns False."""
    state = SimpleNamespace(fail=0)
    real = embedder_health_alert.get_memory_sessionmaker

    def sessionmaker() -> Any:
        if state.fail > 0:
            state.fail -= 1
            return _broken_sessionmaker
        return real()

    monkeypatch.setattr(embedder_health_alert, "get_memory_sessionmaker", sessionmaker)
    return state


async def _tick(probe: AsyncMock, outcome: dict[str, Any], times: int = 1) -> None:
    probe.return_value = outcome
    for _ in range(times):
        await service_workers._sample_embedders()


async def _events() -> list[events.MemoryEventRecord]:
    return await events.list_unacked(get_memory_sessionmaker(), 100)


async def _row(url: str = URL):
    async with get_memory_sessionmaker()() as session:
        return await embedder_health.get_by_url(session, url)


async def _ack_all() -> None:
    await events.ack(get_memory_sessionmaker(), [event.id for event in await _events()])


def _assert_unhealthy(
    event: events.MemoryEventRecord, *, failures: int, bucket: int | str = BUCKET
) -> None:
    assert (event.kind, event.severity, event.audience) == (
        "embedder_unhealthy",
        "warning",
        "admins",
    )
    assert event.title == "Embedder unhealthy: embedder.test:8080"
    assert event.message == (
        f"embedder.test:8080 has been unhealthy for {failures} consecutive checks."
        " Last error: ConnectError."
    )
    assert event.link == LINK
    assert event.metadata == {
        "host": "embedder.test:8080",
        "status": "unhealthy",
        "consecutiveFailures": failures,
    }
    assert event.dedupe_key == f"embedder_unhealthy:embedder.test:8080:{bucket}"


async def _assert_recovered(event: events.MemoryEventRecord) -> None:
    assert (event.kind, event.severity, event.audience) == ("embedder_recovered", "info", "admins")
    assert event.title == "Embedder recovered: embedder.test:8080"
    assert event.message == "embedder.test:8080 is healthy again."
    assert event.link == LINK
    assert event.metadata == {
        "host": "embedder.test:8080",
        "status": "ok",
        "consecutiveFailures": 0,
    }
    assert event.dedupe_key == f"embedder_recovered:embedder.test:8080:{(await _row()).checkedAt}"


def _emit_failures(warn: MagicMock, kind: str) -> int:
    expected = f"memory event emit failed for {kind}: RuntimeError"
    return sum(call.args[0] == expected for call in warn.call_args_list)
