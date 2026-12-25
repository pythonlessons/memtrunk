"""The health answer and the load wait of the scale benchmark's embedder check."""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable
from typing import Any

import httpx
import pytest
import respx

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _embedder_check  # noqa: E402

_EMBEDDER = "http://embedder.test"
# Far above the reads that the load limit allows, so a broken wait fails and does not hang.
_READ_BOUND = 500


class _FakeClock:
    """Stands in for the ``time`` module of the check, so no test sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", _EMBEDDER)
    monkeypatch.delenv("MEMORY_EMBEDDER_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(_embedder_check, "time", fake := _FakeClock())
    return fake


def _health_reads(answers: Iterable[Any]) -> respx.Route:
    """Serve ``answers`` to the ``/healthz`` reads in order, up to ``_READ_BOUND`` reads."""
    bounded = itertools.islice(answers, _READ_BOUND)

    def answer(request: httpx.Request) -> httpx.Response:
        for health in bounded:
            return httpx.Response(200, text=json.dumps(health))
        raise AssertionError("the check read /healthz more often than the test allows")

    return respx.get(f"{_EMBEDDER}/healthz").mock(side_effect=answer)


@pytest.mark.parametrize("answer", [["body-text"], "body-text", 41999, None])
@respx.mock
def test_health_answer_that_is_not_an_object_gives_a_clear_error(
    clock: _FakeClock, answer: Any
) -> None:
    _health_reads([answer])
    with pytest.raises(_embedder_check.BenchmarkError) as refused:
        _embedder_check.check_embedder_service(reranker=False)
    message = str(refused.value)
    assert "/healthz" in message and "not a JSON object" in message
    assert "body-text" not in message and "41999" not in message


@respx.mock
def test_check_waits_until_the_model_loads(clock: _FakeClock) -> None:
    reads = _health_reads(
        [
            {"embedder": False, "embedderState": "failed"},
            {"embedder": False, "embedderState": "loading"},
            {"embedder": True, "embedderState": "loaded", "model": "embed-m", "version": "9.9"},
        ]
    )
    service = _embedder_check.check_embedder_service(reranker=False)
    assert service == _embedder_check.EmbedderService(_EMBEDDER, {}, "embed-m", None, "9.9")
    assert reads.call_count == 3 and clock.sleeps == [1.0, 1.0]


@respx.mock
def test_check_stops_at_the_load_limit_and_names_the_last_state(clock: _FakeClock) -> None:
    loading = {"embedder": False, "embedderState": "loading"}
    failed = {"embedder": False, "embedderState": "failed"}
    _health_reads(itertools.chain([loading], itertools.repeat(failed)))
    with pytest.raises(_embedder_check.BenchmarkError, match="in 120 s, last state: failed"):
        _embedder_check.check_embedder_service(reranker=False)
    assert clock.now == _embedder_check._LOAD_WAIT_LIMIT_SEC


@pytest.mark.parametrize("state", [{"embedderState": "disabled"}, {}])
@respx.mock
def test_check_does_not_wait_when_no_load_is_pending(
    clock: _FakeClock, state: dict[str, str]
) -> None:
    reads = _health_reads(itertools.repeat({"embedder": False, **state}))
    with pytest.raises(_embedder_check.BenchmarkError, match="no embedding model loaded"):
        _embedder_check.check_embedder_service(reranker=False)
    assert reads.call_count == 1 and clock.sleeps == []


@pytest.mark.parametrize("value", [None, "false", "", 0, 41999, [], ["body-text"], {}])
@respx.mock
def test_embedder_field_that_is_not_a_boolean_gives_a_clear_error(
    clock: _FakeClock, value: Any
) -> None:
    _health_reads(itertools.repeat({"embedder": value, "model": "embed-m"}))
    with pytest.raises(_embedder_check.BenchmarkError) as refused:
        _embedder_check.check_embedder_service(reranker=False)
    message = str(refused.value)
    assert "/healthz" in message and "embedder field that is not a boolean" in message
    assert "body-text" not in message and "41999" not in message


@pytest.mark.parametrize("state", ["loading", "failed"])
@pytest.mark.parametrize("value", [None, "false", 0])
@respx.mock
def test_embedder_field_that_is_not_a_boolean_is_refused_without_a_wait(
    clock: _FakeClock, value: Any, state: str
) -> None:
    reads = _health_reads(itertools.repeat({"embedder": value, "embedderState": state}))
    with pytest.raises(_embedder_check.BenchmarkError, match="not a boolean"):
        _embedder_check.check_embedder_service(reranker=False)
    assert reads.call_count == 1 and clock.sleeps == []


@respx.mock
def test_absent_embedder_field_still_waits_for_a_pending_load(clock: _FakeClock) -> None:
    reads = _health_reads([{"embedderState": "loading"}, {"embedderState": "disabled"}])
    with pytest.raises(_embedder_check.BenchmarkError, match="no embedding model loaded"):
        _embedder_check.check_embedder_service(reranker=False)
    assert reads.call_count == 2 and clock.sleeps == [1.0]


@pytest.mark.parametrize("reranker", [False, True])
@respx.mock
def test_malformed_url_gives_a_clear_error(
    clock: _FakeClock, monkeypatch: pytest.MonkeyPatch, reranker: bool
) -> None:
    # httpx reads the text before "#" as host and port, so its error text holds the password.
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", "http://user:hunter2#x@embedder.test")
    with pytest.raises(_embedder_check.BenchmarkError) as refused:
        _embedder_check.check_embedder_service(reranker=reranker)
    message = str(refused.value)
    assert "MEMORY_EMBEDDER_URL" in message and "not a valid URL" in message
    assert "hunter2" not in message and "embedder.test" not in message
    assert refused.value.__cause__ is None and refused.value.__suppress_context__


@pytest.mark.parametrize(
    "fields, field, reranker",
    [
        pytest.param({}, "model", False, id="missing-model"),
        pytest.param({"model": 41999}, "model", False, id="number-model"),
        pytest.param({"model": ""}, "model", False, id="empty-model"),
        pytest.param({"model": "embed-m", "version": 41999}, "version", False, id="version"),
        pytest.param(
            {"model": "embed-m", "rerankerModel": 41999}, "rerankerModel", True, id="reranker"
        ),
    ],
)
@respx.mock
def test_health_answer_with_a_bad_field_gives_a_clear_error(
    clock: _FakeClock, fields: dict[str, Any], field: str, reranker: bool
) -> None:
    respx.post(f"{_EMBEDDER}/rerank").respond(200, json={"scores": [1.0]})
    _health_reads([{"embedder": True, **fields}])
    with pytest.raises(_embedder_check.BenchmarkError) as refused:
        _embedder_check.check_embedder_service(reranker=reranker)
    message = str(refused.value)
    assert "/healthz" in message and f"{field} field" in message
    assert "41999" not in message


@pytest.mark.parametrize("optional", [{}, {"version": None, "rerankerModel": None}])
@respx.mock
def test_health_answer_without_the_optional_fields_passes(
    clock: _FakeClock, optional: dict[str, None]
) -> None:
    respx.post(f"{_EMBEDDER}/rerank").respond(200, json={"scores": [1.0]})
    _health_reads([{"embedder": True, "model": "embed-m", **optional}])
    service = _embedder_check.check_embedder_service(reranker=True)
    assert service == _embedder_check.EmbedderService(_EMBEDDER, {}, "embed-m", "unknown", None)


@respx.mock
def test_reranker_model_is_not_read_with_the_reranker_off(clock: _FakeClock) -> None:
    _health_reads([{"embedder": True, "model": "embed-m", "rerankerModel": 41999}])
    assert _embedder_check.check_embedder_service(reranker=False).reranker_model is None
