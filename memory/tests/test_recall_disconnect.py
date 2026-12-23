"""``memoryRecallStopOnDisconnect`` on ``/v1/recall`` and ``/v1/hop``.

The tests drive the application at the ASGI level. ``receive`` sends the body first, and it sends
``http.disconnect`` only when a test sets ``gone``.
"""

from __future__ import annotations

import asyncio
import gc
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from memtrunk_memory import routes_recall
from memtrunk_memory.app import create_app
from memtrunk_memory.injection import recall_injection as ri
from memtrunk_memory.injection.ledger import peek_ledger
from memtrunk_memory.injection.ledger import reset_for_testing as reset_ledgers
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared.memory_service_wire import HopServiceRequest, RecallServiceRequest
from tests.service_support import TOKEN
from tests.settings_support import reset_settings_caches
from tests.test_recall_limits import LEDGER, NO_WRITES, _writes
from tests.test_recall_timing_line import (
    QUERY,
    _flags,
    _only_line,
    _providers,  # noqa: F401 - an autouse fixture
    _seed,
    open_gates,  # noqa: F401 - a fixture
)

RECALL = RecallServiceRequest(
    user_id="u1", query_text=QUERY, attribution_session_id="asking", **LEDGER
).to_wire_dict()
HOP = HopServiceRequest(user_id="u1", query=QUERY).to_wire_dict()


class _Call:
    """One request with a connection that the test can close."""

    def __init__(self, app: Any, path: str, body: dict[str, Any]) -> None:
        self.gone = asyncio.Event()
        self.receives = 0
        self.fail_receive = False
        self.extra_message = False
        self.sent: list[dict[str, Any]] = []
        self._app = app
        self._body = json.dumps(body).encode()
        self._scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"authorization", f"Bearer {TOKEN}".encode())],
            "client": ("test", 1),
            "server": ("memory", 80),
        }

    async def _receive(self) -> dict[str, Any]:
        self.receives += 1
        if self.receives == 1:
            return {"type": "http.request", "body": self._body, "more_body": False}
        if self.receives == 2 and self.extra_message:
            return {"type": "http.request", "body": b"", "more_body": False}
        await self.gone.wait()
        if self.fail_receive:
            raise RuntimeError("receive broke")
        return {"type": "http.disconnect"}

    async def _send(self, message: dict[str, Any]) -> None:
        self.sent.append(message)

    def start(self) -> asyncio.Task[None]:
        return asyncio.create_task(self._app(self._scope, self._receive, self._send))

    async def finish(self) -> None:
        await asyncio.wait_for(self.start(), 20)

    @property
    def status(self) -> int:
        return self.sent[0]["status"]

    @property
    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.sent[1:])


@pytest.fixture
def switch() -> str:
    return "true"


@pytest_asyncio.fixture
async def service(
    db_engine: Any,
    open_gates: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    switch: str,
) -> AsyncIterator[Any]:
    monkeypatch.setenv("MEMORY_ROLE", "api")
    monkeypatch.setenv("MEMORY_SERVICE_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("MEMORY_RECALL_STOP_ON_DISCONNECT", switch)
    monkeypatch.setattr(ri, "memory_ledger_enabled", lambda: True)
    monkeypatch.setattr(ri, "now_iso", lambda: "2026-07-11T12:00:00.000Z")
    reset_settings_caches()
    reset_ledgers()
    await _seed()
    app = create_app()
    async with app.router.lifespan_context(app):
        yield app
        await ri.drain_pending_writes()
    reset_ledgers()


def _park(
    monkeypatch: pytest.MonkeyPatch, module: Any, name: str
) -> tuple[asyncio.Event, asyncio.Event]:
    """Replace ``module.name`` with a call that never returns. The events say that it started
    and that a cancel ended it."""
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def never(*_args: Any, **_kwargs: Any) -> Any:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(module, name, never)
    return entered, cancelled


async def _close_when_parked(call: _Call, entered: asyncio.Event) -> None:
    task = call.start()
    await asyncio.wait_for(entered.wait(), 20)
    call.gone.set()
    await asyncio.wait_for(task, 20)


def _tasks_since(before: set[asyncio.Task[Any]]) -> set[asyncio.Task[Any]]:
    return {task for task in asyncio.all_tasks() - before if not task.done()}


@pytest.mark.parametrize(
    ("module", "name"),
    [(recall_mod, "_recall_candidates"), (ri, "_select_and_render_block")],
    ids=["in-the-search", "after-the-recall"],
)
async def test_a_disconnect_cancels_the_recall_and_writes_nothing(
    service: Any,
    module: Any,
    name: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    entered, cancelled = _park(monkeypatch, module, name)
    before = asyncio.all_tasks()
    call = _Call(service, "/v1/recall", RECALL)

    await _close_when_parked(call, entered)

    assert cancelled.is_set() and call.status == 499
    assert _tasks_since(before) == set()
    assert await _writes() == NO_WRITES
    assert peek_ledger(user_id="u1", pin_key="pin") is None
    assert _flags(_only_line(caplog)[1]) == (0, 0, 1)


async def test_a_disconnect_cancels_a_hop(service: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    entered, cancelled = _park(monkeypatch, recall_mod, "_recall_candidates")
    before = asyncio.all_tasks()
    call = _Call(service, "/v1/hop", HOP)

    await _close_when_parked(call, entered)

    assert cancelled.is_set() and call.status == 499
    assert _tasks_since(before) == set()


@pytest.mark.parametrize("path", ["/v1/recall", "/v1/hop"])
async def test_a_client_that_stays_gets_its_reply(service: Any, path: str) -> None:
    before = asyncio.all_tasks()
    call = _Call(service, path, RECALL if path == "/v1/recall" else HOP)

    await call.finish()
    await ri.drain_pending_writes()

    assert call.status == 200 and b"postgres storage note" in call.body
    assert call.receives == 2
    assert _tasks_since(before) == set()


@pytest.mark.parametrize("switch", ["false"])
@pytest.mark.parametrize("path", ["/v1/recall", "/v1/hop"])
async def test_with_the_setting_off_nothing_watches_the_connection(service: Any, path: str) -> None:
    call = _Call(service, path, RECALL if path == "/v1/recall" else HOP)
    call.gone.set()

    await call.finish()

    assert call.status == 200 and b"postgres storage note" in call.body
    assert call.receives == 1


async def test_the_reply_is_the_same_with_the_setting_on_and_off(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    on = _Call(service, "/v1/hop", HOP)
    await on.finish()
    monkeypatch.setattr(routes_recall.recall_limits, "recall_stop_on_disconnect", lambda: False)
    off = _Call(service, "/v1/hop", HOP)
    await off.finish()

    assert (on.status, on.sent[0]["headers"][:-1], on.body) == (
        off.status,
        off.sent[0]["headers"][:-1],
        off.body,
    )


@pytest.mark.parametrize("switch", ["true", "false"])
async def test_an_error_of_the_work_reaches_the_caller(
    service: Any, switch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        routes_recall, "execute_service_recall", AsyncMock(side_effect=RuntimeError("boom"))
    )
    call = _Call(service, "/v1/recall", RECALL)

    await call.finish()

    assert (call.status, call.body) == (500, b'{"detail":"internal server error"}')


async def test_an_error_during_the_cancel_is_read(
    service: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    entered = asyncio.Event()

    async def fails_on_cancel(_req: Any) -> Any:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("SECRET query text") from None

    monkeypatch.setattr(routes_recall, "execute_service_recall", fails_on_cancel)
    call = _Call(service, "/v1/recall", RECALL)

    await _close_when_parked(call, entered)
    gc.collect()

    assert call.status == 499
    assert "never retrieved" not in caplog.text and "SECRET" not in caplog.text


async def test_only_a_disconnect_message_stops_the_work(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = _Call(service, "/v1/recall", RECALL)
    call.extra_message = True
    recall = routes_recall.execute_service_recall

    async def slow(req: Any) -> Any:
        while call.receives < 3:  # the watcher has read the extra message and waits again
            await asyncio.sleep(0)
        return await recall(req)

    monkeypatch.setattr(routes_recall, "execute_service_recall", slow)

    await call.finish()

    assert call.status == 200 and b"postgres storage note" in call.body


async def test_a_failed_watcher_is_not_a_disconnect(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, cancelled = _park(monkeypatch, recall_mod, "_recall_candidates")
    before = asyncio.all_tasks()
    call = _Call(service, "/v1/recall", RECALL)
    call.fail_receive = True

    await _close_when_parked(call, entered)

    assert cancelled.is_set() and call.status == 500
    assert _tasks_since(before) == set()
    assert await _writes() == NO_WRITES


async def test_a_cancelled_request_cancels_the_work_and_the_watcher(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, cancelled = _park(monkeypatch, recall_mod, "_recall_candidates")
    before = asyncio.all_tasks()
    task = _Call(service, "/v1/recall", RECALL).start()
    await asyncio.wait_for(entered.wait(), 20)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cancelled.is_set()
    assert _tasks_since(before) == set()


async def test_a_disconnect_after_the_work_keeps_the_writes(
    service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = _Call(service, "/v1/recall", RECALL)
    persist = ri._record_and_schedule_recall_persistence

    def persist_then_close(**kwargs: Any) -> Any:
        result = persist(**kwargs)
        call.gone.set()
        return result

    monkeypatch.setattr(ri, "_record_and_schedule_recall_persistence", persist_then_close)

    await call.finish()

    events, _queries, _stats, accessed = await _writes()
    assert call.status == 200 and events == 1 and accessed == 1
    assert peek_ledger(user_id="u1", pin_key="pin") is not None
