"""The push of the reranker switch to the embedder: the client call and the health sampler's
reconcile.

The settings PUT side of the push lives in test_memory_admin_dispatch.py, next to the batch-size
push it mirrors.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import respx
from httpx import ConnectError, ReadTimeout, Response

from memtrunk_memory import service_workers
from memtrunk_memory.clients import embedder_client, embedder_endpoints
from memtrunk_memory.clients.embedder_client import EmbedderEndpointConfig
from memtrunk_memory.shared import knob_store

URL = "http://embedder.test"
OTHER_URL = "http://other.test"
ENDPOINT = EmbedderEndpointConfig(URL, "tok", None)
OTHER = EmbedderEndpointConfig(OTHER_URL, "other-tok", None)


@pytest.fixture
def embedder(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(embedder_endpoints, "effective_embedder_url", lambda: URL)
    monkeypatch.setattr(embedder_endpoints, "effective_embedder_token", lambda: "tok")
    return URL


@pytest.fixture
def warn(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    spy = MagicMock()
    monkeypatch.setattr(embedder_client.logger, "warn", spy)
    monkeypatch.setattr(service_workers.logger, "warn", spy)
    return spy


def _logged(warn: MagicMock) -> str:
    return " ".join(str(call.args[0]) for call in warn.call_args_list)


@respx.mock
@pytest.mark.parametrize("value", [True, False])
async def test_the_switch_is_posted_to_config_with_the_bearer_token(
    embedder: str, value: bool
) -> None:
    route = respx.post(f"{embedder}/config").mock(return_value=Response(200, json={}))
    assert await embedder_client.push_reranker_enabled(value) is True
    request = route.calls.last.request
    assert json.loads(request.content) == {"rerankerEnabled": value}
    assert request.headers["authorization"] == "Bearer tok"


@respx.mock
async def test_the_switch_push_allows_a_cold_model_load(embedder: str) -> None:
    route = respx.post(f"{embedder}/config").mock(return_value=Response(200, json={}))
    await embedder_client.push_reranker_enabled(True)
    assert route.calls.last.request.extensions["timeout"]["read"] == 30.0


@respx.mock
@pytest.mark.parametrize(
    ("outcome", "error_type"),
    [
        (ConnectError("refused http://embedder.test"), "ConnectError"),
        (ReadTimeout("slow http://embedder.test"), "ReadTimeout"),
        (Response(422, json={"detail": "bad"}), "HTTPStatusError"),
        (Response(401), "HTTPStatusError"),
        (Response(503), "HTTPStatusError"),
    ],
)
async def test_a_failed_switch_push_returns_false_and_logs_only_the_error_type(
    embedder: str, warn: MagicMock, outcome: Any, error_type: str
) -> None:
    route = respx.post(f"{embedder}/config")
    if isinstance(outcome, Exception):
        route.mock(side_effect=outcome)
    else:
        route.mock(return_value=outcome)
    assert await embedder_client.push_reranker_enabled(True) is False
    logged = _logged(warn)
    assert error_type in logged
    assert "embedder.test" not in logged and "tok" not in logged.replace("token", "")


async def test_no_embedder_url_means_no_switch_push(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embedder_endpoints, "effective_embedder_url", lambda: "")
    with respx.mock(assert_all_called=False) as router:
        # An unmatched request raises inside the client and leaves no call, so match them all.
        any_request = router.route().mock(return_value=Response(200, json={}))
        assert await embedder_client.push_reranker_enabled(True) is False
        assert not any_request.called


@pytest.mark.parametrize(
    ("stored", "expected"), [(None, None), (True, True), (False, False), ("yes", False)]
)
def test_the_stored_switch_maps_like_the_resolver(
    monkeypatch: pytest.MonkeyPatch, stored: Any, expected: bool | None
) -> None:
    monkeypatch.setattr(
        embedder_client, "server_settings", lambda: {"memoryRerankerEnabled": stored}
    )
    assert embedder_client.stored_reranker_enabled() is expected


def _endpoints(monkeypatch: pytest.MonkeyPatch, *endpoints: EmbedderEndpointConfig) -> None:
    monkeypatch.setattr(embedder_endpoints, "effective_embedder_endpoints", lambda: list(endpoints))


@respx.mock
async def test_the_switch_reaches_every_endpoint_with_its_own_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _endpoints(
        monkeypatch, ENDPOINT, OTHER, EmbedderEndpointConfig("http://third.test", None, None)
    )
    routes = {
        url: respx.post(f"{url}/config").mock(return_value=Response(200, json={}))
        for url in (URL, OTHER_URL, "http://third.test")
    }
    assert await embedder_client.push_reranker_enabled(True) is True
    auth = {
        url: route.calls.last.request.headers.get("authorization") for url, route in routes.items()
    }
    assert auth == {URL: "Bearer tok", OTHER_URL: "Bearer other-tok", "http://third.test": None}


@respx.mock
async def test_one_failing_endpoint_never_blocks_the_others_and_the_result_is_false(
    monkeypatch: pytest.MonkeyPatch, warn: MagicMock
) -> None:
    _endpoints(monkeypatch, ENDPOINT, OTHER)
    respx.post(f"{URL}/config").mock(side_effect=ConnectError("refused http://embedder.test"))
    other = respx.post(f"{OTHER_URL}/config").mock(return_value=Response(200, json={}))
    assert await embedder_client.push_reranker_enabled(True) is False
    assert other.called
    logged = _logged(warn)
    assert "ConnectError" in logged and "embedder.test" not in logged


@respx.mock
async def test_a_status_error_is_logged_with_its_code_and_never_the_url(
    monkeypatch: pytest.MonkeyPatch, warn: MagicMock
) -> None:
    _endpoints(monkeypatch, ENDPOINT)
    respx.post(f"{URL}/config").mock(return_value=Response(422, json={"detail": "bad"}))
    assert await embedder_client.push_reranker_enabled(None) is False
    assert "HTTPStatusError 422" in _logged(warn) and "embedder.test" not in _logged(warn)


@respx.mock
async def test_a_null_switch_is_posted_as_a_json_null(monkeypatch: pytest.MonkeyPatch) -> None:
    _endpoints(monkeypatch, ENDPOINT)
    route = respx.post(f"{URL}/config").mock(return_value=Response(200, json={}))
    assert await embedder_client.push_reranker_enabled(None) is True
    assert json.loads(route.calls.last.request.content) == {"rerankerEnabled": None}


@respx.mock
async def test_the_switch_goes_only_to_the_endpoints_that_are_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _endpoints(monkeypatch, ENDPOINT, OTHER)
    first = respx.post(f"{URL}/config").mock(return_value=Response(200, json={}))
    second = respx.post(f"{OTHER_URL}/config").mock(return_value=Response(200, json={}))
    assert await embedder_client.push_reranker_enabled(True, endpoints=(OTHER,)) is True
    assert second.called and not first.called


@respx.mock
async def test_the_batch_size_push_and_the_clear_reach_every_endpoint_with_its_own_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _endpoints(monkeypatch, ENDPOINT, OTHER)
    posts = {
        url: respx.post(f"{url}/config").mock(return_value=Response(200, json={}))
        for url in (URL, OTHER_URL)
    }
    deletes = {
        url: respx.delete(f"{url}/config").mock(return_value=Response(200, json={}))
        for url in (URL, OTHER_URL)
    }
    assert await embedder_client.push_onnx_batch_size(4) is True
    assert await embedder_client.clear_onnx_batch_size_override() is True
    for url, token in ((URL, "Bearer tok"), (OTHER_URL, "Bearer other-tok")):
        assert json.loads(posts[url].calls.last.request.content) == {"embedderOnnxBatchSize": 4}
        assert posts[url].calls.last.request.headers["authorization"] == token
        assert deletes[url].calls.last.request.headers["authorization"] == token
        assert deletes[url].calls.last.request.content == b""


@respx.mock
async def test_a_clear_with_one_failing_endpoint_is_false_and_still_clears_the_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _endpoints(monkeypatch, ENDPOINT, OTHER)
    respx.delete(f"{URL}/config").mock(return_value=Response(503))
    other = respx.delete(f"{OTHER_URL}/config").mock(return_value=Response(200, json={}))
    assert await embedder_client.clear_onnx_batch_size_override() is False
    assert other.called


async def test_no_endpoint_means_no_push_of_any_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    _endpoints(monkeypatch)
    with respx.mock(assert_all_called=False) as router:
        # Without a route, a push fails inside the client, which returns False and records no call.
        anything = router.route().mock(return_value=Response(200, json={}))
        assert await embedder_client.push_onnx_batch_size(4) is False
        assert await embedder_client.clear_onnx_batch_size_override() is False
        assert await embedder_client.push_reranker_enabled(None) is False
        assert not anything.called


def _health(**over: Any) -> dict[str, Any]:
    return {
        "status": "ok",
        "latencyMs": 1.0,
        "model": "m",
        "dim": 384,
        "reranker": False,
        "rerankerModel": None,
        "rerankerEnabled": False,
        "version": "1",
        "lastError": None,
    } | over


@pytest.fixture
def sampler(db_engine, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The sampler against one endpoint. Returns the push spy."""
    monkeypatch.setattr(service_workers, "effective_embedder_endpoints", lambda: [ENDPOINT])
    push = AsyncMock(return_value=True)
    monkeypatch.setattr(service_workers, "push_reranker_enabled", push)
    return push


def _healthz(monkeypatch: pytest.MonkeyPatch, **over: Any) -> AsyncMock:
    probe = AsyncMock(return_value=_health(**over))
    monkeypatch.setattr(service_workers, "probe_embedder_health", probe)
    return probe


@pytest.mark.parametrize(("stored", "reported"), [(True, False), (False, True)])
async def test_the_sampler_pushes_the_stored_switch_when_the_embedder_differs(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch, stored: bool, reported: bool
) -> None:
    await knob_store.set_knobs({"memoryRerankerEnabled": stored})
    probe = _healthz(monkeypatch, rerankerEnabled=reported)
    await service_workers._sample_embedders()
    probe.assert_awaited_once()
    sampler.assert_awaited_once_with(stored, endpoints=(ENDPOINT,))


@pytest.mark.parametrize("state", [True, False])
async def test_the_sampler_pushes_nothing_when_the_states_match(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch, state: bool
) -> None:
    await knob_store.set_knobs({"memoryRerankerEnabled": state})
    _healthz(monkeypatch, rerankerEnabled=state)
    await service_workers._sample_embedders()
    sampler.assert_not_awaited()


@pytest.mark.parametrize("reported", [True, False])
async def test_the_sampler_pushes_nothing_for_an_untouched_row(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch, reported: bool
) -> None:
    _healthz(monkeypatch, rerankerEnabled=reported)
    await service_workers._sample_embedders()
    sampler.assert_not_awaited()


@pytest.mark.parametrize("reported", [None, "yes", 1])
async def test_the_sampler_skips_a_healthz_without_a_boolean_switch(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch, reported: Any
) -> None:
    await knob_store.set_knobs({"memoryRerankerEnabled": True})
    _healthz(monkeypatch, rerankerEnabled=reported)
    await service_workers._sample_embedders()
    sampler.assert_not_awaited()


async def test_the_sampler_reconciles_every_endpoint_that_differs_with_its_own_push(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    await knob_store.set_knobs({"memoryRerankerEnabled": True})
    monkeypatch.setattr(service_workers, "effective_embedder_endpoints", lambda: [ENDPOINT, OTHER])
    reports = {URL: False, OTHER_URL: True}
    probe = AsyncMock(side_effect=lambda url, _token: _health(rerankerEnabled=reports[url]))
    monkeypatch.setattr(service_workers, "probe_embedder_health", probe)
    await service_workers._sample_embedders()
    sampler.assert_awaited_once_with(True, endpoints=(ENDPOINT,))


async def test_the_sampler_pushes_to_each_differing_endpoint(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    await knob_store.set_knobs({"memoryRerankerEnabled": False})
    monkeypatch.setattr(service_workers, "effective_embedder_endpoints", lambda: [ENDPOINT, OTHER])
    _healthz(monkeypatch, rerankerEnabled=True)
    await service_workers._sample_embedders()
    assert [call.kwargs["endpoints"] for call in sampler.await_args_list] == [(ENDPOINT,), (OTHER,)]


async def test_one_failing_endpoint_does_not_stop_the_reconcile_of_the_next(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch, warn: MagicMock
) -> None:
    await knob_store.set_knobs({"memoryRerankerEnabled": True})
    monkeypatch.setattr(service_workers, "effective_embedder_endpoints", lambda: [ENDPOINT, OTHER])
    sampler.side_effect = [RuntimeError("push exploded"), True]
    _healthz(monkeypatch, rerankerEnabled=False)
    await service_workers._sample_embedders()
    assert sampler.await_count == 2
    assert "RuntimeError" in _logged(warn)


async def test_the_sampler_survives_a_failed_push(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch, warn: MagicMock
) -> None:
    await knob_store.set_knobs({"memoryRerankerEnabled": True})
    sampler.side_effect = RuntimeError("push exploded")
    _healthz(monkeypatch, rerankerEnabled=False)
    await service_workers._sample_embedders()
    assert "RuntimeError" in _logged(warn)


async def test_the_sampler_survives_an_unreachable_embedder(
    sampler: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    await knob_store.set_knobs({"memoryRerankerEnabled": True})
    monkeypatch.setattr(
        service_workers,
        "probe_embedder_health",
        AsyncMock(return_value=_health(status="unhealthy", rerankerEnabled=None, lastError="x")),
    )
    await service_workers._sample_embedders()
    sampler.assert_not_awaited()


@respx.mock
async def test_the_probe_reports_the_switch_and_none_for_an_older_embedder(
    embedder: str,
) -> None:
    body = {"embedder": True, "model": "m", "dim": 384, "reranker": False}
    respx.get(f"{embedder}/healthz").mock(
        side_effect=[
            Response(200, json={**body, "rerankerEnabled": True}),
            Response(200, json=body),
        ]
    )
    assert (await embedder_client.probe_embedder_health())["rerankerEnabled"] is True
    assert (await embedder_client.probe_embedder_health())["rerankerEnabled"] is None
