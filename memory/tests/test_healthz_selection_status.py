"""The extension ``status()`` report in the ``selection`` block of ``GET /healthz``.

These tests pin the sanitiser for the optional report. They also pin that a failed, slow, hung or
endless report does not break the probe. They pin the production time limit too.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from memtrunk_memory.injection import local_selection as ls
from memtrunk_memory.shared import extensions, selection_health
from memtrunk_memory.shared.selection import NoSelection
from memtrunk_memory.shared.selection_health import (
    MAX_STATUS_KEYS,
    sanitize_status,
    selection_block,
)
from tests.healthz_selection_support import (  # noqa: F401 (the fixture is autouse)
    _Bare,
    _block,
    _hold_seat,
    _Reporting,
    stand_in_places,
)
from tests.service_support import ServiceFactory

# Read at import, because the autouse fixture replaces the value for each test.
PRODUCTION_STATUS_TIMEOUT_S = selection_health.STATUS_TIMEOUT_S


class _Endless(dict):
    """A mapping whose ``items()`` yields invalid entries until told to stop. A hang guard of 30 s
    ends it too. ``ended`` is set when the iteration ends."""

    def __init__(self) -> None:
        super().__init__()
        self.stop, self.ended = threading.Event(), threading.Event()

    def items(self):
        end = time.monotonic() + 30
        try:
            while not self.stop.is_set() and time.monotonic() < end:
                yield "bad-key", 1
        finally:
            self.ended.set()


class _HostileMapping(dict):
    def items(self):
        raise RuntimeError("hostile mapping")


async def test_an_extension_without_status_holds_the_seat_and_adds_no_report(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hold_seat(monkeypatch, _Bare())
    client = await make_service()
    assert await _block(client) == {"source": "extension", "mode": "off", "artifact": None}


async def test_an_extension_status_rides_in_the_block(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = {"state": "ready", "count": 3, "up": True, "gap": None}
    _hold_seat(monkeypatch, _Reporting(report))
    client = await make_service()
    assert (await _block(client))["extension"] == report


async def test_the_null_provider_status_passes_the_filter_unchanged(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hold_seat(monkeypatch, NoSelection())
    client = await make_service()
    assert (await _block(client))["extension"] == {"source": "none", "ready": False}


def test_the_providers_report_data_that_the_filter_keeps() -> None:
    local = ls.LocalSelectionProvider(None)  # type: ignore[arg-type]
    for provider in (NoSelection(), local):
        assert sanitize_status(provider.status()) == provider.status()
    assert local.status() == {"source": "local", "ready": True}


@pytest.mark.parametrize(
    "result",
    [
        {"Bad": 1, "ok_name": 1, "1x": 1, "a-b": 1, "": 1, "x" * 33: 1, "abc\n": 1, "good": 1},
        {1: 2, b"a": 1, "good": 1},
        {"f": 1.5, "l": [1], "d": {"a": 1}, "t": (1,), "b": b"x", "s": "a" * 65, "good": 1},
        {"e": ValueError("x"), "n": float("nan"), "good": 1},
    ],
    ids=["keys", "key-types", "value-types", "objects"],
)
async def test_unsafe_entries_drop_and_safe_ones_stay(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, result: dict[Any, Any]
) -> None:
    _hold_seat(monkeypatch, _Reporting(result))
    client = await make_service()
    assert (await _block(client))["extension"] == {"good": 1}


def test_the_filter_edges() -> None:
    assert sanitize_status({"x" * 32: "a" * 64}) == {"x" * 32: "a" * 64}
    assert sanitize_status({"ok": True, "flag": False, "none": None, "zero": 0}) == {
        "ok": True,
        "flag": False,
        "none": None,
        "zero": 0,
    }

    class Name(str):
        pass

    class Count(int):
        pass

    assert sanitize_status({"a": Name("x"), "b": Count(1), Name("c"): 1}) == {}


def test_the_filter_keeps_the_first_entries_up_to_the_cap() -> None:
    many = {f"k{i}": i for i in range(12)}
    assert list(sanitize_status(many)) == [f"k{i}" for i in range(MAX_STATUS_KEYS)]
    bad_first = {f"bad-{i}": i for i in range(5)} | many
    assert list(sanitize_status(bad_first)) == [f"k{i}" for i in range(MAX_STATUS_KEYS)]


@pytest.mark.parametrize("result", [[("a", 1)], "abc", None, 5, 1.5])
def test_a_report_that_is_no_mapping_is_empty(result: Any) -> None:
    assert sanitize_status(result) == {}


@pytest.mark.parametrize(
    "provider",
    [
        _Reporting([("good", 1)]),
        _Reporting(None),
        _Reporting({"bad-key": 1, "f": 1.5}),
        _Reporting(error=RuntimeError("secret-detail")),
        _Reporting(_HostileMapping(good=1)),
        _Reporting({"good": 1}, held=True),
    ],
    ids=["list", "none", "all-unsafe", "raises", "hostile", "slow"],
)
async def test_a_report_that_fails_or_is_empty_leaves_the_field_out(
    make_service: ServiceFactory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    provider: _Reporting,
) -> None:
    if not provider.gate.is_set():  # only the held call hits the limit, and it must start in time
        monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 1.0)
    _hold_seat(monkeypatch, provider)
    client = await make_service()
    try:
        response = await client.get("/healthz")
    finally:
        provider.gate.set()
    assert provider.entered.is_set(), "the probe never called status()"
    body = response.json()
    assert body["selection"] == {"source": "extension", "mode": "off", "artifact": None}
    assert body["status"] == "ok"
    assert "secret-detail" not in response.text + caplog.text


async def test_the_production_time_limit_lets_a_provider_that_answers_at_once_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", PRODUCTION_STATUS_TIMEOUT_S)
    wait_for, limits = asyncio.wait_for, []

    async def recording_wait_for(awaitable: Any, timeout: float | None) -> Any:
        limits.append(timeout)
        return await wait_for(awaitable, 30.0)  # a late thread start must not fail the test

    monkeypatch.setattr(asyncio, "wait_for", recording_wait_for)
    _hold_seat(monkeypatch, _Reporting({"good": 1}))
    assert (await selection_block())["extension"] == {"good": 1}
    assert len(limits) == 1, f"the probe must wait once with a time limit, got {limits}"
    assert limits[0] is not None, "the probe waits with no time limit"
    assert 0.1 <= limits[0] <= 1.0, f"the production time limit is out of range: {limits[0]}"


async def test_a_hung_status_holds_one_thread_and_leaves_the_default_executor_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 1.0)  # the call must start in time
    provider = _Reporting({"good": 1}, held=True)
    _hold_seat(monkeypatch, provider)
    try:
        assert "extension" not in await selection_block()
        first_call = selection_health._inflight
        monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 0.02)
        for _ in range(49):
            assert "extension" not in await selection_block()
            assert selection_health._inflight is first_call, "a probe replaced the in-flight call"
        assert provider.entered.wait(30)
        assert provider.calls == 1
        assert await asyncio.wait_for(asyncio.to_thread(lambda: 42), 30.0) == 42
        prefix = selection_health._STATUS_THREAD_PREFIX
        assert len([t for t in threading.enumerate() if t.name.startswith(prefix)]) == 1
    finally:
        provider.gate.set()
    assert selection_health._inflight is not None
    selection_health._inflight.result(5)
    monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 30.0)
    assert (await selection_block())["extension"] == {"good": 1}
    assert provider.calls == 2


async def test_an_endless_report_stops_at_the_limit_and_leaves_the_loop_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(selection_health, "STATUS_TIMEOUT_S", 1.0)  # the call must start in time
    endless = _Endless()
    _hold_seat(monkeypatch, _Reporting(endless))
    try:
        assert "extension" not in await selection_block()
        assert not endless.ended.is_set(), "the probe waited for the end of the report"
        assert await asyncio.wait_for(asyncio.to_thread(lambda: 42), 30.0) == 42
    finally:
        endless.stop.set()
    assert selection_health._inflight is not None
    selection_health._inflight.result(5)


async def test_the_extension_switch_off_hides_the_extension_and_never_calls_it(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _Reporting({"good": 1})
    _hold_seat(monkeypatch, provider)
    monkeypatch.setenv(extensions.ENV_VAR, "off")
    client = await make_service()
    assert await _block(client) == {"source": "none", "mode": "off", "artifact": None}
    assert provider.calls == 0
