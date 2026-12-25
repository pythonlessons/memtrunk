"""The load state of the embedder: the health probe passes it on, and a running model load delays
the outage alert for a bounded number of checks. An alert during a load names the load. A first
load gives no answer, so it is a plain outage. A disabled embedder raises no alert."""

# ruff: noqa: F811 -- the imported fixtures are requested by name
from __future__ import annotations

from typing import Any

import pytest
import respx
from httpx import ConnectError, Response

from memtrunk_memory.clients.embedder_client import probe_embedder_health
from memtrunk_memory.shared import knob_store
from tests.embedder_health_alert_support import (  # noqa: F401 (fixtures)
    MIN_KEY,
    URL,
    _events,
    _health,
    _row,
    _tick,
    _unhealthy,
    clock,
    probe,
)

LOAD_LIMIT = 10
BODY = {
    "embedder": True,
    "model": "m",
    "dim": 384,
    "reranker": True,
    "rerankerModel": "r",
    "rerankerEnabled": True,
    "version": "1",
}
NO_ANSWER = {
    "latencyMs": None,
    "model": None,
    "dim": None,
    "reranker": False,
    "rerankerModel": None,
    "rerankerEnabled": None,
    "version": None,
    "embedderState": None,
}


def _loading() -> dict[str, Any]:
    return _health(status="unhealthy", embedderState="loading")


def _disabled() -> dict[str, Any]:
    return _health(status="unhealthy", embedderState="disabled")


@pytest.mark.parametrize(
    ("loaded", "state"), [(True, "loaded"), (False, "loading"), (False, "failed"), (True, None)]
)
@respx.mock
async def test_the_probe_passes_the_load_state_on(loaded: bool, state: str | None) -> None:
    """``None`` stands for an older embedder, which sends no ``embedderState`` key."""
    body = BODY | {"embedder": loaded} | ({"embedderState": state} if state else {})
    respx.get(f"{URL}/healthz").mock(return_value=Response(200, json=body))
    result = await probe_embedder_health(URL, "tok")
    assert result.pop("latencyMs") >= 0
    assert result == {
        "status": "ok" if loaded else "unhealthy",
        "model": "m",
        "dim": 384,
        "reranker": True,
        "rerankerModel": "r",
        "rerankerEnabled": True,
        "version": "1",
        "lastError": None,
        "embedderState": state,
    }


@respx.mock
async def test_a_failed_request_has_no_load_state() -> None:
    respx.get(f"{URL}/healthz").mock(side_effect=ConnectError("refused"))
    assert await probe_embedder_health(URL, "tok") == NO_ANSWER | {
        "status": "unhealthy",
        "lastError": "ConnectError: refused",
    }


@pytest.mark.parametrize("answer", ['["m"]', '"ok"', "7", "true", "null"])
@respx.mock
async def test_probe_answer_that_is_not_an_object_is_unhealthy(answer: str) -> None:
    """``text`` carries the answer because ``Response(json=None)`` sends an empty body."""
    respx.get(f"{URL}/healthz").mock(return_value=Response(200, text=answer))
    assert await probe_embedder_health(URL, "tok") == NO_ANSWER | {
        "status": "unhealthy",
        "lastError": "the /healthz answer is not a JSON object",
    }


async def test_no_url_has_no_load_state() -> None:
    assert await probe_embedder_health("", "tok") == NO_ANSWER | {
        "status": "disabled",
        "lastError": None,
    }


async def test_a_running_load_alerts_only_at_the_load_limit(probe, clock) -> None:
    await _tick(probe, _loading(), times=LOAD_LIMIT - 1)
    assert await _events() == []
    assert (await _row()).lastAlertBucket is None
    await _tick(probe, _loading(), times=2)
    [event] = await _events()
    assert event.kind == "embedder_unhealthy"
    assert event.metadata["consecutiveFailures"] == LOAD_LIMIT


async def test_a_failed_load_after_a_running_load_alerts_at_the_knob_value(probe, clock) -> None:
    await _tick(probe, _loading(), times=4)
    assert await _events() == []
    await _tick(probe, _unhealthy() | {"embedderState": "failed"})
    [event] = await _events()
    assert event.metadata["consecutiveFailures"] == 5


@pytest.mark.parametrize(
    "over", [{}, {"embedderState": None}, {"embedderState": "failed"}, {"embedderState": "loaded"}]
)
async def test_every_other_state_alerts_at_the_knob_value(
    probe, clock, over: dict[str, Any]
) -> None:
    """The empty case is an older embedder."""
    await _tick(probe, _unhealthy() | over)
    assert await _events() == []
    await _tick(probe, _unhealthy() | over)
    [event] = await _events()
    assert event.metadata["consecutiveFailures"] == 2


async def test_a_knob_above_the_load_limit_wins_for_a_running_load(probe, clock) -> None:
    await knob_store.set_knobs({MIN_KEY: LOAD_LIMIT + 2})
    await _tick(probe, _loading(), times=LOAD_LIMIT + 1)
    assert await _events() == []
    await _tick(probe, _loading())
    [event] = await _events()
    assert event.metadata["consecutiveFailures"] == LOAD_LIMIT + 2


async def test_an_alert_during_a_load_says_that_the_load_runs(probe, clock) -> None:
    await _tick(probe, _unhealthy() | {"embedderState": "loading"}, times=LOAD_LIMIT)
    [event] = await _events()
    assert event.message == (
        "embedder.test:8080 has been unhealthy for 10 consecutive checks. "
        "A model load still runs. Last error: ConnectError."
    )


@pytest.mark.parametrize(
    "over",
    [
        {},
        {"embedderState": None},
        {"embedderState": "failed"},
        {"embedderState": "loaded"},
    ],
)
async def test_an_alert_outside_a_load_does_not_name_a_load(
    probe, clock, over: dict[str, Any]
) -> None:
    await _tick(probe, _unhealthy() | over, times=2)
    [event] = await _events()
    assert event.message == (
        "embedder.test:8080 has been unhealthy for 2 consecutive checks. Last error: ConnectError."
    )


@respx.mock
async def test_a_disabled_embedder_never_alerts(probe, clock) -> None:
    """The real probe reports a disabled embedder as unhealthy, so the sampler counts nothing."""
    body = BODY | {"embedder": False, "embedderState": "disabled"}
    respx.get(f"{URL}/healthz").mock(return_value=Response(200, json=body))
    disabled = await probe_embedder_health(URL, "tok")
    assert disabled["status"] == "unhealthy"
    await _tick(probe, disabled, times=LOAD_LIMIT + 1)
    assert await _events() == []
    row = await _row()
    assert (row.status, row.consecutiveFailures, row.lastAlertBucket) == ("unhealthy", 0, None)


async def test_a_failed_probe_after_disabled_samples_alerts_at_the_knob_value(probe, clock) -> None:
    await _tick(probe, _disabled(), times=5)
    await _tick(probe, _unhealthy())
    assert await _events() == []
    await _tick(probe, _unhealthy())
    [event] = await _events()
    assert event.metadata["consecutiveFailures"] == 2


@respx.mock
async def test_a_first_load_without_an_answer_alerts_at_the_knob_value_then_recovers(
    probe, clock
) -> None:
    """An embedder accepts no request during its first load, so the real probe gets no answer."""
    await knob_store.set_knobs({MIN_KEY: 3})
    route = respx.get(f"{URL}/healthz").mock(side_effect=ConnectError("refused"))
    no_answer = await probe_embedder_health(URL, "tok")
    await _tick(probe, no_answer, times=2)
    assert await _events() == []
    await _tick(probe, no_answer)
    [alert] = await _events()
    assert alert.message == (
        "embedder.test:8080 has been unhealthy for 3 consecutive checks. Last error: ConnectError."
    )
    route.side_effect = None
    route.return_value = Response(200, json=BODY | {"embedderState": "loaded"})
    await _tick(probe, await probe_embedder_health(URL, "tok"))
    assert sorted(event.kind for event in await _events()) == [
        "embedder_recovered",
        "embedder_unhealthy",
    ]


async def test_a_load_that_ends_before_the_limit_records_nothing(probe, clock) -> None:
    await _tick(probe, _loading(), times=LOAD_LIMIT - 1)
    await _tick(probe, _health(embedderState="loaded"))
    assert await _events() == []
    row = await _row()
    assert row.lastAlertedStatus is None and row.recoveries == 0 and row.lastRecoveryAt is None
