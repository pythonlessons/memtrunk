"""Each field of the ``/healthz`` answer has one JSON type, and a wrong type reads as an absent
field. A disabled embedder has the status ``disabled``. The connection test says so, and the router
does not count that endpoint as healthy."""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import MagicMock

import pytest
import respx
from httpx import Response

from memtrunk_memory.admin import embedder as embedder_admin
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor
from memtrunk_memory.clients import (
    embedder_client,
    embedder_control,
    embedder_endpoints,
    embedder_router,
)

URL = "http://embedder.test:8080"
OTHER_URL = "http://other.test"
BODY = {
    "embedder": True,
    "embedderState": "loaded",
    "model": "m",
    "dim": 384,
    "reranker": True,
    "rerankerModel": "r",
    "rerankerEnabled": True,
    "version": "1",
}
READ = {
    "status": "ok",
    "embedderState": "loaded",
    "model": "m",
    "dim": 384,
    "reranker": True,
    "rerankerModel": "r",
    "rerankerEnabled": True,
    "version": "1",
    "lastError": None,
}
NOT_A_STRING = [7, True, ["m"], {"m": 1}]
WRONG_TYPES = [
    *(("model", value, None) for value in NOT_A_STRING),
    *(("rerankerModel", value, None) for value in NOT_A_STRING),
    *(("version", value, None) for value in NOT_A_STRING),
    *(("embedderState", value, None) for value in NOT_A_STRING),
    *(("dim", value, None) for value in ("384", 384.0, True, False, [384])),
    *(("rerankerEnabled", value, None) for value in ("false", 0, 1, [True])),
    *(("reranker", value, False) for value in ("false", "true", 1, [True], {"m": 1})),
]


@pytest.fixture(autouse=True)
def set_model(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Keep the probed model name out of the process cache, and record what the probe feeds it."""
    spy = MagicMock()
    monkeypatch.setattr(embedder_control, "_set_effective_model", spy)
    return spy


async def _probe(body: dict[str, Any]) -> dict[str, Any]:
    with respx.mock:
        respx.get(f"{URL}/healthz").mock(return_value=Response(200, json=body))
        result = await embedder_control.probe_embedder_health(URL, "tok")
    del result["latencyMs"]
    return result


@pytest.mark.parametrize(("field", "value", "absent"), WRONG_TYPES)
async def test_a_field_of_a_wrong_type_reads_as_not_sent(
    field: str, value: object, absent: object
) -> None:
    result = await _probe(BODY | {field: value})
    assert result == READ | {field: absent}
    assert type(result[field]) is type(absent)


async def test_a_false_reranker_switch_stays_false() -> None:
    result = await _probe(BODY | {"reranker": False, "rerankerEnabled": False})
    assert result["reranker"] is False
    assert result["rerankerEnabled"] is False


@pytest.mark.parametrize(("model", "fed"), [("m", [("m",)]), (7, []), (["m"], [])])
async def test_only_a_model_name_that_is_a_string_feeds_the_cache(
    set_model: MagicMock, model: object, fed: list[tuple[str]]
) -> None:
    await _probe(BODY | {"model": model})
    assert [call.args for call in set_model.call_args_list] == fed


@pytest.mark.parametrize(
    ("loaded", "state", "status"),
    [
        (True, "loaded", "ok"),
        (True, "disabled", "ok"),
        (False, "disabled", "disabled"),
        ("false", "disabled", "disabled"),
        (None, "disabled", "disabled"),
        (False, "loading", "unhealthy"),
        (False, "failed", "unhealthy"),
        (False, "loaded", "unhealthy"),
        (False, None, "unhealthy"),
        ("false", None, "unhealthy"),
        ("true", "loaded", "unhealthy"),
        (1, "loaded", "unhealthy"),
        (None, None, "unhealthy"),
    ],
)
async def test_the_status_follows_the_load_flag_and_the_load_state(
    loaded: object, state: str | None, status: str
) -> None:
    result = await _probe(BODY | {"embedder": loaded, "embedderState": state})
    assert result["status"] == status


async def _connection_test(url: str) -> dict[str, Any]:
    actor = MemoryActor(
        user_id="admin-1",
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )
    call = AdminCall(body={"url": url, "authToken": "tok"})
    return (await embedder_admin.probe_connection(actor, call)).body


@respx.mock
async def test_the_connection_test_says_that_the_embedder_is_disabled() -> None:
    body = BODY | {"embedder": False, "embedderState": "disabled"}
    respx.get(f"{URL}/healthz").mock(return_value=Response(200, json=body))
    assert await _connection_test(URL) == {
        "ok": False,
        "error": "the embedder is disabled because its embedding provider is none "
        "(embedder env MEMORY_EMBEDDING_PROVIDER)",
    }


async def test_the_connection_test_without_a_url_keeps_its_text() -> None:
    assert await _connection_test("") == {
        "ok": False,
        "error": "no embedder URL configured (in-process mode)",
    }


def _cache_health(monkeypatch: pytest.MonkeyPatch, snapshot: dict[str, str]) -> None:
    monkeypatch.setattr(embedder_router, "_health_cache", snapshot)
    monkeypatch.setattr(embedder_router, "_health_cache_at", time.monotonic())


def _endpoint(url: str) -> embedder_endpoints.EmbedderEndpointConfig:
    return embedder_endpoints.EmbedderEndpointConfig(url, "tok", None)


@pytest.mark.parametrize(
    ("snapshot", "healthy"),
    [
        ({URL: "ok"}, True),
        ({URL: "unhealthy"}, False),
        ({URL: "disabled"}, False),
        ({}, True),
    ],
)
def test_the_router_counts_only_an_ok_or_unknown_endpoint_as_healthy(
    monkeypatch: pytest.MonkeyPatch, snapshot: dict[str, str], healthy: bool
) -> None:
    _cache_health(monkeypatch, snapshot)
    assert embedder_router._endpoint_believed_healthy(URL) is healthy


def test_the_router_does_not_draw_a_disabled_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    _cache_health(monkeypatch, {URL: "disabled", OTHER_URL: "ok"})
    endpoints = [_endpoint(URL), _endpoint(OTHER_URL)]
    assert embedder_router._healthy_candidate_indices(endpoints) == [1]


@pytest.mark.parametrize(("status", "live"), [("disabled", False), ("ok", True)])
def test_dense_recall_is_not_live_with_a_disabled_remote_embedder(
    monkeypatch: pytest.MonkeyPatch, status: str, live: bool
) -> None:
    _cache_health(monkeypatch, {URL: status})
    monkeypatch.setattr(embedder_client, "effective_embedder_provider", lambda: "remote")
    monkeypatch.setattr(embedder_client, "get_embedder", object)
    monkeypatch.setattr(embedder_client, "current_embedder_model", lambda: "m")
    monkeypatch.setattr(
        embedder_endpoints, "effective_embedder_endpoints", lambda: [_endpoint(URL)]
    )
    assert embedder_client.dense_state().live is live
