"""The reranker push runs after the settings save, so a slow embedder never holds the save."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
import pytest
import respx

from memtrunk_memory.admin import settings as settings_admin
from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.app import create_app
from memtrunk_memory.clients import embedder_endpoints
from memtrunk_memory.clients.embedder_client import EmbedderEndpointConfig
from memtrunk_memory.shared import knob_store
from tests.embedder_push_support import FakeEmbedder, wait_until
from tests.service_support import TOKEN
from tests.settings_support import reset_settings_caches

URL = "http://embedder.test"
PUT_BOUND_SEC = 10.0


def _actor() -> MemoryActor:
    return MemoryActor(
        user_id="admin-1",
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )


async def _put(updates: dict[str, Any], reset_keys: list[str] | None = None) -> Any:
    body = {"updates": updates, "resetKeys": reset_keys or []}
    return await memory_admin_call("settings.put", _actor(), body=body)


@pytest.fixture
def embedder(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(embedder_endpoints, "effective_embedder_url", lambda: URL)
    monkeypatch.setattr(embedder_endpoints, "effective_embedder_token", lambda: "tok")
    fake = FakeEmbedder()
    with respx.mock(assert_all_called=False) as router:
        router.post(f"{URL}/config").mock(side_effect=fake)
        yield fake


async def test_a_save_returns_while_the_embedder_still_holds_the_push(
    db_engine, embedder: FakeEmbedder, drain_reranker_pushes
) -> None:
    embedder.gate = asyncio.Event()
    result = await asyncio.wait_for(_put({"memoryRerankerEnabled": True}), timeout=PUT_BOUND_SEC)
    assert result.body["memoryRerankerEnabled"] is True
    assert knob_store.knob_snapshot()["memoryRerankerEnabled"] is True
    await wait_until(lambda: len(embedder.requests) == 1)
    assert embedder.completed == 0
    assert not embedder.gate.is_set()
    embedder.gate.set()
    await drain_reranker_pushes()
    assert embedder.completed == 1
    assert embedder.bodies() == [{"rerankerEnabled": True}]
    assert embedder.requests[0].auth == "Bearer tok"


async def test_an_erroring_embedder_never_fails_the_save(
    db_engine, embedder: FakeEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder.status = 503
    result = await _put({"memoryRerankerEnabled": True})
    assert result.body["memoryRerankerEnabled"] is True
    await wait_until(lambda: embedder.completed == 1)
    assert knob_store.knob_snapshot()["memoryRerankerEnabled"] is True


async def test_an_unreachable_embedder_never_fails_the_save(
    db_engine, monkeypatch: pytest.MonkeyPatch, drain_reranker_pushes
) -> None:
    monkeypatch.setattr(embedder_endpoints, "effective_embedder_url", lambda: URL)
    with respx.mock(assert_all_called=False) as router:
        route = router.post(f"{URL}/config").mock(side_effect=httpx.ConnectError("refused"))
        result = await _put({"memoryRerankerEnabled": True})
        await drain_reranker_pushes()
    assert route.called
    assert result.body["memoryRerankerEnabled"] is True


async def test_two_rapid_saves_leave_the_embedder_on_the_last_stored_state(
    db_engine, embedder: FakeEmbedder, drain_reranker_pushes
) -> None:
    embedder.delay = 0.05
    await _put({"memoryRerankerEnabled": True})
    await _put({"memoryRerankerEnabled": False})
    await drain_reranker_pushes()
    assert embedder.bodies()[-1] == {"rerankerEnabled": False}
    assert knob_store.knob_snapshot()["memoryRerankerEnabled"] is False


async def test_a_push_sends_the_state_stored_when_it_runs_not_when_it_was_scheduled(
    db_engine, embedder: FakeEmbedder, drain_reranker_pushes
) -> None:
    async with settings_admin._reranker_push_lock:
        await _put({"memoryRerankerEnabled": True})
        await knob_store.set_knobs({"memoryRerankerEnabled": False})
    await drain_reranker_pushes()
    assert embedder.bodies() == [{"rerankerEnabled": False}]


async def test_a_reset_pushes_a_null_to_the_embedder(
    db_engine, embedder: FakeEmbedder, drain_reranker_pushes
) -> None:
    await _put({"memoryRerankerEnabled": True})
    await drain_reranker_pushes()
    await _put({"memoryRerankerEnabled": None}, ["memoryRerankerEnabled"])
    await drain_reranker_pushes()
    assert embedder.bodies() == [{"rerankerEnabled": True}, {"rerankerEnabled": None}]
    assert knob_store.knob_snapshot()["memoryRerankerEnabled"] is None


async def test_a_save_that_does_not_change_the_switch_pushes_nothing(
    db_engine, embedder: FakeEmbedder, drain_reranker_pushes
) -> None:
    await _put({"memoryRerankerEnabled": True})
    await drain_reranker_pushes()
    await _put({"memoryRerankerEnabled": True})
    await _put({"memoryRerankMaxChars": 900})
    await _put({"memoryRerankerEnabled": None}, ["memoryRerankerEnabled"])
    await drain_reranker_pushes()
    await _put({"memoryRerankerEnabled": None}, ["memoryRerankerEnabled"])
    await drain_reranker_pushes()
    assert embedder.bodies() == [{"rerankerEnabled": True}, {"rerankerEnabled": None}]


async def test_two_scheduled_pushes_never_overlap(
    db_engine, embedder: FakeEmbedder, drain_reranker_pushes
) -> None:
    embedder.gate = asyncio.Event()
    settings_admin._schedule_reranker_push()
    settings_admin._schedule_reranker_push()
    await wait_until(lambda: len(embedder.requests) == 1)
    await asyncio.sleep(0.1)
    assert len(embedder.requests) == 1
    embedder.gate.set()
    await drain_reranker_pushes()
    assert len(embedder.requests) == 2
    assert embedder.peak == 1


async def test_a_batch_size_reset_pushes_the_stored_switch_again_after_the_delete(
    db_engine, embedder: FakeEmbedder, drain_reranker_pushes
) -> None:
    await _put({"memoryRerankerEnabled": True})
    await drain_reranker_pushes()
    with respx.mock(assert_all_called=False) as router:
        router.delete(f"{URL}/config").mock(side_effect=embedder)
        router.post(f"{URL}/config").mock(side_effect=embedder)
        embedder.requests.clear()
        await _put({"memoryEmbedderOnnxBatchSize": None}, ["memoryEmbedderOnnxBatchSize"])
        await drain_reranker_pushes()
    assert [(r.method, r.body) for r in embedder.requests] == [
        ("DELETE", None),
        ("POST", {"rerankerEnabled": True}),
    ]


async def test_a_shutdown_cancels_a_pending_push_without_a_warning(
    db_engine, embedder: FakeEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    embedder.gate = asyncio.Event()
    await _put({"memoryRerankerEnabled": True})
    await wait_until(lambda: len(embedder.requests) == 1)
    (task,) = settings_admin._reranker_push_tasks
    with caplog.at_level(logging.DEBUG, logger="asyncio"):
        await settings_admin.cancel_reranker_pushes()
        await asyncio.sleep(0)
    assert task.cancelled()
    assert not settings_admin._reranker_push_tasks
    assert not [r for r in caplog.records if r.name == "asyncio" and r.levelno >= logging.WARNING]


async def test_the_service_shutdown_cancels_a_pending_push(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_ROLE", "api")
    monkeypatch.setenv("MEMORY_SERVICE_AUTH_TOKEN", TOKEN)
    reset_settings_caches()
    app = create_app()
    async with app.router.lifespan_context(app):
        task = asyncio.create_task(asyncio.Event().wait())
        settings_admin._reranker_push_tasks.add(task)
        task.add_done_callback(settings_admin._reranker_push_tasks.discard)
        await asyncio.sleep(0)
        assert not task.done()
    assert task.cancelled()


@pytest.mark.parametrize(
    ("status_a", "status_b", "expected_posts"),
    [
        (200, 503, ["a"]),
        (200, 200, ["a", "b"]),
        (503, 503, []),
    ],
    ids=["one-endpoint-accepts", "every-endpoint-accepts", "no-endpoint-accepts"],
)
async def test_a_batch_size_reset_pushes_the_stored_switch_only_to_the_endpoints_that_cleared(
    db_engine,
    monkeypatch: pytest.MonkeyPatch,
    drain_reranker_pushes,
    status_a: int,
    status_b: int,
    expected_posts: list[str],
) -> None:
    endpoints = {
        "a": EmbedderEndpointConfig("http://a.test", "a-tok", None),
        "b": EmbedderEndpointConfig("http://b.test", "b-tok", None),
    }
    monkeypatch.setattr(
        embedder_endpoints, "effective_embedder_endpoints", lambda: list(endpoints.values())
    )
    fakes = {"a": FakeEmbedder(status=status_a), "b": FakeEmbedder(status=status_b)}
    await knob_store.set_knobs({"memoryRerankerEnabled": True})
    with respx.mock(assert_all_called=False) as router:
        for name, endpoint in endpoints.items():
            router.delete(f"{endpoint.url}/config").mock(side_effect=fakes[name])
            router.post(f"{endpoint.url}/config").mock(side_effect=fakes[name])
        await _put({"memoryEmbedderOnnxBatchSize": None}, ["memoryEmbedderOnnxBatchSize"])
        await drain_reranker_pushes()
    for name, fake in fakes.items():
        token = f"Bearer {name}-tok"
        assert all(request.auth == token for request in fake.requests)
        posts = [r.body for r in fake.requests if r.method == "POST"]
        assert posts == ([{"rerankerEnabled": True}] if name in expected_posts else [])
        assert [r.method for r in fake.requests][:1] == ["DELETE"]
