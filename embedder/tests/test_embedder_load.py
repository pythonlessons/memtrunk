"""Each model loads off the event loop, in one shared background load for each role.

Each test starts the service with a failed load, as a hub outage does. A fake clock then
passes the retry cooldown. A stub replaces the model build, and an event holds it.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from embedder_service import app as app_module
from embedder_service import models, runtime_overrides
from embedder_service.config import get_settings
from embedder_service.logging_ import logger

# Ends a wait that only broken code reaches, so it is no performance threshold.
_GIVE_UP_SEC = 30.0

_HEALTH_KEYS = {
    "status",
    "embedder",
    "embedderState",
    "reranker",
    "rerankerEnabled",
    "model",
    "dim",
    "rerankerModel",
    "version",
}


class _Build:
    """Stands in for a model class, `FastEmbedEmbedder` by default. The first `failures` builds
    raise. A later build off the event loop waits for `release`."""

    def __init__(self, *, failures: int = 1, model: Callable[[], Any] | None = None) -> None:
        self.failures = failures
        self.model = model or (lambda: models.FakeEmbedder(get_settings().memory_embedding_dim))
        self.release = threading.Event()
        self.threads: list[int] = []
        self.loop_thread = threading.get_ident()

    def __call__(self) -> Any:
        self.threads.append(threading.get_ident())
        if len(self.threads) <= self.failures:
            raise RuntimeError("model download failed")
        # A build on the loop thread cannot be released, so it does not wait.
        if self.threads[-1] != self.loop_thread and not self.release.wait(_GIVE_UP_SEC):
            raise RuntimeError("the test did not release the build")
        return self.model()

    def off_loop(self) -> bool:
        return self.loop_thread not in self.threads


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The clock of the retry cooldown only. The event loop keeps the real clock."""
    now = [1000.0]
    monkeypatch.setattr(models, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


@asynccontextmanager
async def _service(
    monkeypatch: pytest.MonkeyPatch, build: _Build
) -> AsyncIterator[httpx.AsyncClient]:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "onnx")
    get_settings.cache_clear()
    monkeypatch.setattr(models, "FastEmbedEmbedder", build)
    app = app_module.create_app()
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        try:
            yield client
        finally:
            build.release.set()


def _spy(monkeypatch: pytest.MonkeyPatch, name: str) -> list[int]:
    """Record the thread of each call that the app makes to `name`."""
    calls: list[int] = []
    real = getattr(models, name)

    def spied() -> object:
        calls.append(threading.get_ident())
        return real()

    monkeypatch.setattr(app_module, name, spied, raising=False)
    return calls


async def _until(condition: Callable[[], object]) -> None:
    async with asyncio.timeout(_GIVE_UP_SEC):
        while not condition():
            await asyncio.sleep(0.005)


async def _until_load_ends() -> None:
    """Wait for the load task to end. A stub or spy call and the build error log come before that
    end, and a probe starts no new load until then."""
    await _until(lambda: asyncio.all_tasks() == {asyncio.current_task()})


async def _until_healthy(client: httpx.AsyncClient) -> None:
    async with asyncio.timeout(_GIVE_UP_SEC):
        while not (await client.get("/healthz")).json()["embedder"]:
            await asyncio.sleep(0.005)


async def _health(client: httpx.AsyncClient) -> tuple[str, bool, str]:
    body = (await client.get("/healthz")).json()
    assert set(body) == _HEALTH_KEYS
    return body["status"], body["embedder"], body["embedderState"]


def _embed(client: httpx.AsyncClient) -> asyncio.Task[httpx.Response]:
    return asyncio.create_task(client.post("/embed", json={"texts": ["hello"]}))


def _reranker_build(monkeypatch: pytest.MonkeyPatch) -> _Build:
    """A reranker whose first build fails, as the embedder build does in the other tests."""
    build = _Build(model=models.FakeReranker)
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "onnx")
    monkeypatch.setattr(models, "FastEmbedReranker", build)
    return build


def _loaded_embedder_build() -> _Build:
    build = _Build(failures=0)
    build.release.set()
    return build


def _rerank(client: httpx.AsyncClient) -> asyncio.Task[httpx.Response]:
    return asyncio.create_task(client.post("/rerank", json={"query": "q", "documents": ["d"]}))


def _errors() -> list[str]:
    return [entry["message"] for entry in logger.get_history() if entry["level"] == "ERROR"]


@pytest.mark.parametrize("trigger", ["/healthz", "/metrics", "/embed"])
async def test_a_slow_load_does_not_stall_the_read_routes(
    monkeypatch: pytest.MonkeyPatch, clock: list[float], trigger: str
) -> None:
    build = _Build()
    async with _service(monkeypatch, build) as client:
        clock[0] += 10
        first = _embed(client) if trigger == "/embed" else asyncio.create_task(client.get(trigger))
        await _until(lambda: len(build.threads) == 2)
        assert build.off_loop()

        config = await client.get("/config")
        health = await client.get("/healthz")
        metrics = await client.get("/metrics")

        assert (config.status_code, health.status_code, metrics.status_code) == (200, 200, 200)
        assert (health.json()["status"], health.json()["embedder"]) == ("degraded", False)
        assert 'model_ready{role="embedder"} 0' in metrics.text
        build.release.set()
        assert (await first).status_code == 200
        await _until_healthy(client)
        assert 'model_ready{role="embedder"} 1' in (await client.get("/metrics")).text


async def test_concurrent_requests_share_one_load(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _Build()
    async with _service(monkeypatch, build) as client:
        clock[0] += 10
        loads = _spy(monkeypatch, "get_embedder")
        joined = _spy(monkeypatch, "is_embedder_loaded")
        embeds = [_embed(client) for _ in range(5)]
        await _until(lambda: len(build.threads) == 2)
        assert build.off_loop()
        await _until(lambda: len(joined) == 5)
        for path in ("/healthz", "/metrics", "/healthz"):
            assert (await client.get(path)).status_code == 200

        build.release.set()

        assert [response.status_code for response in await asyncio.gather(*embeds)] == [200] * 5
        assert len(loads) == 1
        assert len(build.threads) == 2


async def test_a_probe_recovers_a_failed_load(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _Build(failures=2)
    build.release.set()
    async with _service(monkeypatch, build) as client:
        loads = _spy(monkeypatch, "get_embedder")
        logger.clear()
        for count in range(1, 4):
            assert (await client.get("/healthz")).json()["status"] == "degraded"
            await _until_load_ends()
            assert len(loads) == count
        assert len(build.threads) == 1
        assert _errors() == []

        clock[0] += 10
        assert (await client.get("/healthz")).json()["embedder"] is False
        await _until_load_ends()
        assert any("embedder unavailable" in message for message in _errors())
        assert len(build.threads) == 2

        clock[0] += 10
        assert (await client.get("/healthz")).json()["embedder"] is False
        await _until_healthy(client)
        assert len(build.threads) == 3
        assert build.off_loop()


async def test_embed_recovers_a_failed_load(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _Build(failures=2)
    build.release.set()
    async with _service(monkeypatch, build) as client:
        in_cooldown = await _embed(client)
        assert (in_cooldown.status_code, len(build.threads)) == (503, 1)
        assert in_cooldown.json() == {"detail": "embedder unavailable"}

        clock[0] += 10
        assert ((await _embed(client)).status_code, len(build.threads)) == (503, 2)

        clock[0] += 10
        assert ((await _embed(client)).status_code, len(build.threads)) == (200, 3)
        assert build.off_loop()


async def test_a_refused_request_starts_no_load(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "s3cret")
    build = _Build()
    async with _service(monkeypatch, build) as client:
        clock[0] += 10
        loads = _spy(monkeypatch, "get_embedder")
        reranks = _spy(monkeypatch, "get_reranker")
        requests = [
            ("POST", "/embed", {"texts": ["hello"]}),
            ("GET", "/metrics", None),
            ("POST", "/rerank", {"query": "q", "documents": ["d"]}),
        ]
        statuses = [
            (await client.request(method, path, json=body, headers=headers)).status_code
            for method, path, body in requests
            for headers in ({}, {"Authorization": "Bearer wrong"})
        ]

        # A load that started is still a task here, because no test code released its build.
        assert asyncio.all_tasks() == {asyncio.current_task()}
        assert (loads, reranks, len(build.threads)) == ([], [], 1)
        assert statuses == [401] * 6

        accepted = asyncio.create_task(
            client.post(
                "/embed", json={"texts": ["hello"]}, headers={"Authorization": "Bearer s3cret"}
            )
        )
        await _until(lambda: len(build.threads) == 2)
        build.release.set()
        assert (await accepted).status_code == 200
        assert len(loads) == 1


async def test_a_cancelled_waiter_leaves_the_load_running(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _Build()
    async with _service(monkeypatch, build) as client:
        clock[0] += 10
        loads = _spy(monkeypatch, "get_embedder")
        joined = _spy(monkeypatch, "is_embedder_loaded")
        cancelled = _embed(client)
        await _until(lambda: len(build.threads) == 2)
        assert build.off_loop()

        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        second = _embed(client)
        await _until(lambda: len(joined) == 2)
        build.release.set()

        assert (await second).status_code == 200
        assert len(loads) == 1


async def test_an_error_of_the_background_load_reaches_the_log(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    def _raise() -> None:
        raise RuntimeError("load exploded")

    async with _service(monkeypatch, _Build()) as client:
        monkeypatch.setattr(app_module, "get_embedder", _raise)
        logger.clear()

        assert (await client.get("/healthz")).status_code == 200

        await _until(lambda: any("load exploded" in message for message in _errors()))


async def test_a_cancelled_load_at_shutdown_reports_no_error(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _Build()
    loop = asyncio.get_running_loop()
    reported: list[dict[str, object]] = []
    async with _service(monkeypatch, build) as client:
        clock[0] += 10
        await client.get("/healthz")
        await _until(lambda: len(build.threads) == 2)
        loop.set_exception_handler(lambda _loop, context: reported.append(context))
        # What asyncio.run does to the tasks that are left when the server stops.
        left = asyncio.all_tasks() - {asyncio.current_task()}
        for task in left:
            task.cancel()
        await asyncio.gather(*left, return_exceptions=True)
        await asyncio.sleep(0)
        loop.set_exception_handler(None)

        assert left
        assert reported == []


async def test_a_load_that_ends_late_stores_no_model_for_the_next_test(
    monkeypatch: pytest.MonkeyPatch, clock: list[float], end_loads: Callable[[], None]
) -> None:
    reset, ended = threading.Event(), threading.Event()
    real_reset, real_get_embedder = models.reset_models_for_testing, models.get_embedder

    def watched_reset() -> None:
        real_reset()
        reset.set()

    monkeypatch.setattr(models, "reset_models_for_testing", watched_reset)

    def end_after_an_early_reset() -> models.FakeEmbedder:
        reset.wait(0.5)
        return models.FakeEmbedder(get_settings().memory_embedding_dim)

    build = _Build(model=end_after_an_early_reset)

    def watched_load() -> models.Embedder | None:
        try:
            return real_get_embedder()
        finally:
            ended.set()

    async with _service(monkeypatch, build) as client:
        monkeypatch.setattr(app_module, "get_embedder", watched_load)
        clock[0] += 10
        await client.get("/healthz")
        await _until(lambda: len(build.threads) == 2)
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()

    end_loads()

    assert ended.wait(_GIVE_UP_SEC)
    assert not models.is_embedder_loaded()


async def test_a_loaded_embedder_starts_no_load(monkeypatch: pytest.MonkeyPatch) -> None:
    build = _Build(failures=0)
    build.release.set()
    async with _service(monkeypatch, build) as client:
        calls = _spy(monkeypatch, "get_embedder")

        health = await client.get("/healthz")
        metrics = await client.get("/metrics")
        embed = await _embed(client)

        assert health.json()["embedder"] is True
        assert 'model_ready{role="embedder"} 1' in metrics.text
        assert embed.status_code == 200
        # Only /embed reads the singleton, on the loop thread, with no thread hop.
        assert calls == [build.loop_thread]
        assert len(build.threads) == 1


async def test_a_full_default_executor_does_not_delay_the_embedder_load(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
    build = _Build()
    build.release.set()
    release = threading.Event()
    async with _service(monkeypatch, build) as client:
        clock[0] += 10
        blockers = [loop.run_in_executor(None, release.wait, _GIVE_UP_SEC) for _ in range(2)]
        try:
            # Shorter than the hold of the blockers, so only a free thread can end the load.
            async with asyncio.timeout(_GIVE_UP_SEC / 2):
                response = await _embed(client)
            assert response.status_code == 200
            assert not any(blocker.done() for blocker in blockers)
        finally:
            release.set()
            await asyncio.gather(*blockers)


async def test_waiting_reranks_share_one_load_and_hold_no_default_thread(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    # One default thread, so its identity shows whether a load or a waiter uses it.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    build = _reranker_build(monkeypatch)
    async with _service(monkeypatch, _loaded_embedder_build()) as client:
        clock[0] += 10
        loads = _spy(monkeypatch, "get_reranker")
        joined = _spy(monkeypatch, "is_reranker_loaded")
        reranks = [_rerank(client) for _ in range(5)]
        try:
            await _until(lambda: len(build.threads) == 2 and len(joined) == 5)
            assert build.off_loop()
            default_thread = await asyncio.to_thread(threading.get_ident)
            assert build.threads[1] != default_thread
        finally:
            build.release.set()

        assert [response.status_code for response in await asyncio.gather(*reranks)] == [200] * 5
        assert (len(loads), len(build.threads)) == (1, 2)


async def test_a_disabled_reranker_answers_at_once_while_its_load_runs(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _reranker_build(monkeypatch)
    async with _service(monkeypatch, _loaded_embedder_build()) as client:
        clock[0] += 10
        first = _rerank(client)
        try:
            await _until(lambda: len(build.threads) == 2)
            runtime_overrides.set_reranker_override(False)
            loads = _spy(monkeypatch, "get_reranker")
            async with asyncio.timeout(_GIVE_UP_SEC / 2):
                refused = await _rerank(client)
        finally:
            build.release.set()
        await first

        assert (refused.status_code, loads) == (503, [])
        assert refused.json() == {"detail": "reranker unavailable"}


async def test_a_cancelled_rerank_waiter_leaves_the_load_running(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _reranker_build(monkeypatch)
    async with _service(monkeypatch, _loaded_embedder_build()) as client:
        clock[0] += 10
        loads = _spy(monkeypatch, "get_reranker")
        joined = _spy(monkeypatch, "is_reranker_loaded")
        cancelled = _rerank(client)
        try:
            await _until(lambda: len(build.threads) == 2)
            assert build.off_loop()
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            second = _rerank(client)
            await _until(lambda: len(joined) == 2)
        finally:
            build.release.set()

        assert (await second).status_code == 200
        assert (len(loads), len(build.threads)) == (1, 2)


async def test_a_log_line_of_a_load_keeps_the_request_id(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _Build()
    build.release.set()
    async with _service(monkeypatch, build) as client:
        clock[0] += 10
        logger.clear()
        response = await client.post(
            "/embed", json={"texts": ["hello"]}, headers={"X-Request-ID": "rid-load-1"}
        )

        assert response.status_code == 200
        assert build.off_loop()
        loaded = [e for e in logger.get_history() if "embedder loaded" in e["message"]]
        assert [entry.get("requestId") for entry in loaded] == ["rid-load-1"]


async def test_healthz_tells_a_failed_load_from_a_running_one(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _Build()
    async with _service(monkeypatch, build) as client:
        # In the cooldown a probe calls the factory, and the factory builds nothing.
        for _ in range(2):
            assert await _health(client) == ("degraded", False, "failed")
            await _until_load_ends()
        assert len(build.threads) == 1

        clock[0] += 10
        # This probe reads the state first and then starts the next try.
        assert await _health(client) == ("degraded", False, "failed")
        await _until(lambda: len(build.threads) == 2)
        assert await _health(client) == ("degraded", False, "loading")

        build.release.set()
        await _until_load_ends()
        assert await _health(client) == ("ok", True, "loaded")
        assert len(build.threads) == 2


async def test_healthz_reports_a_retry_that_fails_as_failed(
    monkeypatch: pytest.MonkeyPatch, clock: list[float]
) -> None:
    build = _Build(failures=2)
    build.release.set()
    async with _service(monkeypatch, build) as client:
        clock[0] += 10
        assert await _health(client) == ("degraded", False, "failed")
        await _until_load_ends()
        assert len(build.threads) == 2
        assert await _health(client) == ("degraded", False, "failed")
        await _until_load_ends()

        clock[0] += 10
        assert await _health(client) == ("degraded", False, "failed")
        await _until_load_ends()
        assert await _health(client) == ("ok", True, "loaded")
        assert len(build.threads) == 3


async def test_a_disabled_embedder_starts_no_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    get_settings.cache_clear()
    app = app_module.create_app()
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        loads = _spy(monkeypatch, "get_embedder")

        assert await _health(client) == ("degraded", False, "disabled")
        assert 'model_ready{role="embedder"} 0' in (await client.get("/metrics")).text

        assert asyncio.all_tasks() == {asyncio.current_task()}
        assert loads == []


def test_the_state_is_loading_until_a_load_ends() -> None:
    assert models.embedder_load_state() == "loading"
    models.get_embedder()
    assert models.embedder_load_state() == "loaded"
    models.reset_model_singletons()
    assert models.embedder_load_state() == "loading"
