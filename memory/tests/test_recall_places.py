"""The limit of the recalls that search at the same time: ``memoryRecallMaxConcurrent`` and
``memoryRecallMaxWaitMs``.

The order tests replace the search of ``recall()`` with one that the test ends. The entry point
tests drive each entry point against a real SQLite store, so ``recall()`` itself runs.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from sqlalchemy import text

from memtrunk_memory.admin import reads
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor
from memtrunk_memory.injection import recall_injection as ri
from memtrunk_memory.injection.ledger import peek_ledger
from memtrunk_memory.injection.ledger import reset_for_testing as reset_ledgers
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared import recall_limits, recall_places, recall_timing
from memtrunk_memory.shared.memory_service_wire import RecallServiceRequest
from tests.settings_support import reset_settings_caches
from tests.test_recall_disconnect import HOP, RECALL, _Call, service, switch  # noqa: F401
from tests.test_recall_limits import (
    EMPTY_RESULTS,
    LEDGER,
    NO_WRITES,
    _store,
    _warnings,
    _writes,
)
from tests.test_recall_timing_line import (
    ENTRIES,
    ENTRY_IDS,
    QUERY,
    _block,
    _direct,
    _flags,
    _hop,
    _lines,
    _mcp,
    _only_line,
    _providers,  # noqa: F401 - an autouse fixture
    _seed,
    one_connection_pool,  # noqa: F401 - a fixture
    open_gates,  # noqa: F401 - a fixture
    store,  # noqa: F401 - a fixture
)
from tests.test_recall_timing_line import _admin as _admin_recall

WAIT_MS = 20
MAX_MS = 1000


async def _block_with_a_ledger() -> Any:
    return await _block(**LEDGER)


# The block with a ledger takes the place of the plain block, so a saved block would show.
CALLS: list[tuple[str, Callable[[], Awaitable[Any]]]] = [
    ("block", _block_with_a_ledger),
    ("block", lambda: _block(deadline_ms=60_000, **LEDGER)),
    ("hop", _hop),
    ("mcp", _mcp),
    ("admin", _admin_recall),
    ("recall", _direct),
]


@pytest.fixture(autouse=True)
def _ledger(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(ri, "memory_ledger_enabled", lambda: True)
    reset_ledgers()
    yield
    reset_ledgers()


def _limits(
    monkeypatch: pytest.MonkeyPatch, places: int, *, wait_ms: int = 0, max_ms: int = 0
) -> None:
    for name, value in (
        ("MEMORY_RECALL_MAX_CONCURRENT", places),
        ("MEMORY_RECALL_MAX_WAIT_MS", wait_ms),
        ("MEMORY_RECALL_MAX_MS", max_ms),
    ):
        monkeypatch.setenv(name, str(value))
    reset_settings_caches()


@contextlib.asynccontextmanager
async def _all_places_taken(monkeypatch: pytest.MonkeyPatch, **limits: int) -> AsyncIterator[None]:
    _limits(monkeypatch, 1, **limits)
    async with recall_places.recall_place("holder"):
        yield


def _waiting() -> list[str]:
    return [entry.owner for entry in recall_places._waiting]


def _all_free() -> bool:
    return not recall_places._running and not recall_places._waiting


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(20):
        while not condition():
            await asyncio.sleep(0.001)


class _Search:
    """The search of ``recall()``. Each query runs until the test finishes it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.started: list[str] = []
        self._ends: dict[str, asyncio.Event] = {}
        monkeypatch.setattr(recall_mod, "_recall_candidates", self)

    async def __call__(self, _sm: Any, *, query: str, **_: Any) -> list[dict[str, Any]]:
        self.started.append(query)
        await self._end(query).wait()
        return []

    def _end(self, query: str) -> asyncio.Event:
        return self._ends.setdefault(query, asyncio.Event())

    def finish(self, *queries: str) -> None:
        for query in queries:
            self._end(query).set()


def _start(owner: str | list[str], query: str) -> asyncio.Task[list[dict[str, Any]]]:
    return asyncio.create_task(recall_mod.recall(None, user_id=owner, query=query))  # type: ignore[arg-type]


# --- the default ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("label", "call"), ENTRIES, ids=ENTRY_IDS)
async def test_by_default_a_recall_takes_no_place(
    store: None,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    grant = Mock(wraps=recall_places._grant)
    monkeypatch.setattr(recall_places, "_grant", grant)

    assert await asyncio.wait_for(call(), 20)

    grant.assert_not_called()
    fields = _only_line(caplog)[1]
    assert (fields["busy"], fields["place_wait_ms"]) == (0, 0)


# --- the number and the order ---------------------------------------------------------------------


async def test_never_more_recalls_than_the_limit_search_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limits(monkeypatch, 3)
    running = 0
    seen: list[int] = []

    async def search(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        nonlocal running
        running += 1
        seen.append(running)
        for _ in range(5):
            await asyncio.sleep(0)
        running -= 1
        return []

    monkeypatch.setattr(recall_mod, "_recall_candidates", search)

    async def nested(owner: str | list[str]) -> list[dict[str, Any]]:
        return await _start(owner, "q")

    owners: list[str | list[str]] = ["a", ["b", "a"], "c", ["a", "c"]]
    calls = [_start(o, "q") for o in owners * 5] + [nested(o) for o in owners * 5]
    await asyncio.wait_for(asyncio.gather(*calls), 20)

    assert (len(seen), max(seen)) == (40, 3)
    assert _all_free()


async def test_a_person_with_fewer_running_recalls_goes_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limits(monkeypatch, 2)
    search = _Search(monkeypatch)
    tasks = [_start("a", "a1"), _start("c", "c1"), _start("a", "a2")]
    await _until(lambda: _waiting() == ["a"])
    # The first element of a pooled scope is the asking person.
    tasks.append(_start(["b", "a"], "b1"))
    await _until(lambda: _waiting() == ["a", "b"])

    search.finish("c1")
    await _until(lambda: len(search.started) == 3)
    assert search.started == ["a1", "c1", "b1"]
    assert dict(recall_places._running) == {"a": 1, "b": 1}

    search.finish("a1", "a2", "b1")
    await asyncio.wait_for(asyncio.gather(*tasks), 20)
    assert _all_free()


@pytest.mark.parametrize(
    ("queries", "order"),
    [
        (["c1", "a1", "a2", "b1"], ["c1", "a1", "b1", "a2"]),
        (["a1", "a2", "a3", "a4", "b1", "b2", "c1"], ["a1", "b1", "c1", "a2", "b2", "a3", "a4"]),
    ],
)
async def test_with_one_place_the_waiting_persons_take_turns(
    monkeypatch: pytest.MonkeyPatch, queries: list[str], order: list[str]
) -> None:
    search = _Search(monkeypatch)
    async with _all_places_taken(monkeypatch):
        tasks = []
        for number, query in enumerate(queries, start=1):
            tasks.append(_start(query[0], query))
            await _until(lambda: len(_waiting()) == number)

    for number, query in enumerate(order, start=1):
        await _until(lambda: len(search.started) == number)
        assert search.started == order[:number]
        search.finish(query)

    await asyncio.wait_for(asyncio.gather(*tasks), 20)
    assert _all_free() and recall_places._last_end == {}


# --- a cancel or an error gives the place back ----------------------------------------------------


async def test_a_cancel_during_the_wait_leaves_no_place_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search = _Search(monkeypatch)
    async with _all_places_taken(monkeypatch):
        task = _start("a", "q1")
        await _until(lambda: _waiting() == ["a"])
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert _waiting() == []

    assert _all_free()
    search.finish("q2")
    await asyncio.wait_for(_start("a", "q2"), 20)
    assert search.started == ["q2"]


async def test_a_cancel_after_the_grant_and_before_the_resume_gives_the_place_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search = _Search(monkeypatch)
    async with _all_places_taken(monkeypatch):
        task = _start("a", "q1")
        await _until(lambda: _waiting() == ["a"])
    # The holder left, so the recall has its place. It did not run since.
    assert dict(recall_places._running) == {"a": 1}

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert search.started == [] and _all_free()


async def test_a_cancel_of_a_running_recall_gives_the_place_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limits(monkeypatch, 1)
    search = _Search(monkeypatch)
    first, second = _start("a", "q1"), _start("b", "q2")
    await _until(lambda: _waiting() == ["b"])

    first.cancel()
    await _until(lambda: search.started == ["q1", "q2"])
    search.finish("q2")
    await asyncio.wait_for(second, 20)

    assert first.cancelled() and _all_free()


async def test_an_error_gives_the_place_back(monkeypatch: pytest.MonkeyPatch) -> None:
    _limits(monkeypatch, 1)
    monkeypatch.setattr(recall_mod, "_recall_candidates", Mock(side_effect=RuntimeError()))

    assert await _start("a", "q") == []
    with pytest.raises(RuntimeError):
        async with recall_places.recall_place("a"):
            raise RuntimeError

    assert _all_free()


# --- the wait limit -------------------------------------------------------------------------------


@pytest.mark.parametrize(("label", "call"), CALLS, ids=ENTRY_IDS)
async def test_a_recall_with_no_place_in_time_returns_nothing_and_writes_nothing(
    store: None,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _all_places_taken(monkeypatch, wait_ms=WAIT_MS):
        with recall_timing.collect_stages() as caller:
            result = await asyncio.wait_for(call(), 20)
        assert _waiting() == []

    assert EMPTY_RESULTS[label](result) and caller.busy
    entry, fields = _only_line(caplog)
    assert (entry, fields["recalls"], fields["busy"]) == (label, 0, 1)
    assert _flags(fields) == (0, 0, 0)
    assert fields["place_wait_ms"] >= WAIT_MS / 2
    assert _warnings(caplog) == [f"[memory] recall shed: got no place in {WAIT_MS}ms"]
    assert await _writes() == NO_WRITES
    assert peek_ledger(user_id="u1", pin_key="pin") is None
    assert _all_free()

    # The next request searches again.
    assert not EMPTY_RESULTS[label](await asyncio.wait_for(call(), 20))


async def test_the_service_reply_of_a_recall_with_no_place_says_shed(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = RecallServiceRequest(user_id="u1", query_text=QUERY, attribution_session_id="a")

    async with _all_places_taken(monkeypatch, wait_ms=WAIT_MS):
        response = await asyncio.wait_for(ri.execute_service_recall(request), 20)

    assert (response.shed, response.block, response.note_arm) == (True, None, "off")


async def test_a_recall_in_a_child_task_ends_the_whole_request(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def work() -> str:
        await _start("a", "q")
        return "the work went on"

    async with _all_places_taken(monkeypatch, wait_ms=WAIT_MS, max_ms=30_000):
        result = await recall_limits.within_recall_time(work, lambda: "the limit")

    assert result == "the limit"
    assert len(_warnings(caplog)) == 1


async def test_a_task_that_outlives_its_request_ends_its_own_recall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = asyncio.Event()
    later: list[asyncio.Task[list[dict[str, Any]]]] = []

    async def detached() -> list[dict[str, Any]]:
        await release.wait()
        return await recall_mod.recall(None, user_id="a", query="q")  # type: ignore[arg-type]

    async def work() -> None:
        later.append(asyncio.create_task(detached()))

    await recall_limits.within_recall_time(work, lambda: None)
    async with _all_places_taken(monkeypatch, wait_ms=WAIT_MS):
        release.set()
        assert await asyncio.wait_for(later[0], 20) == []


# --- the other limits of one recall ---------------------------------------------------------------


@pytest.mark.parametrize(("label", "call"), CALLS, ids=ENTRY_IDS)
async def test_the_wait_counts_against_the_maximum_time(
    store: None,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async with _all_places_taken(monkeypatch, wait_ms=60_000, max_ms=MAX_MS):
        result = await asyncio.wait_for(call(), 20)
        assert _waiting() == []

    assert EMPTY_RESULTS[label](result)
    fields = _only_line(caplog)[1]
    assert _flags(fields) == (0, 1, 0) and fields["busy"] == 0
    assert fields["place_wait_ms"] > 0
    assert _warnings(caplog) == [f"[memory] recall shed: exceeded {MAX_MS}ms deadline"]
    assert await _writes() == NO_WRITES
    assert _all_free()


async def test_the_wait_counts_against_the_deadline_of_the_caller(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    shed: list[bool] = []

    async with _all_places_taken(monkeypatch):
        call = _block(deadline_ms=MAX_MS, on_shed=lambda: shed.append(True), **LEDGER)
        assert await asyncio.wait_for(call, 20) is None

    assert shed == [True] and _only_line(caplog)[1]["place_wait_ms"] > 0
    assert await _writes() == NO_WRITES


async def test_the_line_holds_the_wait_outside_the_search_time(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = 0.0
    monkeypatch.setattr(recall_timing, "time", SimpleNamespace(perf_counter=lambda: clock))

    async with _all_places_taken(monkeypatch):
        task = asyncio.create_task(_direct())
        await _until(lambda: _waiting() == ["u1"])
        clock = 7.0

    assert await asyncio.wait_for(task, 20)
    fields = _only_line(caplog)[1]
    assert (fields["place_wait_ms"], fields["total_ms"]) == (7000, 0)
    assert (fields["request_ms"], fields["recalls"], fields["busy"]) == (7000, 1, 0)


@pytest.mark.parametrize("path", ["/v1/recall", "/v1/hop"])
async def test_a_disconnect_ends_the_wait(
    service: Any,  # noqa: F811
    path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _all_places_taken(monkeypatch):
        call = _Call(service, path, RECALL if path == "/v1/recall" else HOP)
        task = call.start()
        await _until(lambda: _waiting() == ["u1"])
        call.gone.set()
        await asyncio.wait_for(task, 20)
        assert call.status == 499 and _waiting() == []

    assert _all_free()
    assert await _writes() == NO_WRITES


# --- a change at run time -------------------------------------------------------------------------


async def test_a_new_limit_acts_at_the_next_start_or_end(monkeypatch: pytest.MonkeyPatch) -> None:
    _limits(monkeypatch, 1)
    search = _Search(monkeypatch)
    tasks = {name: _start(name, name) for name in "abc"}
    await _until(lambda: _waiting() == ["b", "c"])

    _limits(monkeypatch, 3)
    assert _waiting() == ["b", "c"]
    tasks["d"] = _start("d", "d")
    await _until(lambda: len(search.started) == 3)
    assert search.started == ["a", "b", "c"] and _waiting() == ["d"]

    # A smaller limit stops no running recall.
    _limits(monkeypatch, 1)
    for name in "ab":
        search.finish(name)
        await asyncio.wait_for(tasks[name], 20)
        assert _waiting() == ["d"] and not tasks["c"].done()
    search.finish("c", "d")

    await asyncio.wait_for(asyncio.gather(*tasks.values()), 20)
    assert search.started == ["a", "b", "c", "d"] and _all_free()


async def test_a_limit_of_zero_frees_the_waiting_recalls_at_the_next_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limits(monkeypatch, 1)
    search = _Search(monkeypatch)
    tasks = [_start(name, name) for name in "abc"]
    await _until(lambda: _waiting() == ["b", "c"])

    _limits(monkeypatch, 0)
    tasks.append(_start("d", "d"))
    await _until(lambda: sorted(search.started) == ["a", "b", "c", "d"])
    assert _waiting() == []
    search.finish("a", "b", "c", "d")

    await asyncio.wait_for(asyncio.gather(*tasks), 20)
    assert _all_free()


# --- what needs no place, holds nothing and counts for whom ---------------------------------------


async def test_a_saved_block_is_sent_again_while_all_places_are_taken(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert (await _block_with_a_ledger()).replay
    caplog.clear()
    later = [
        *LEDGER["messages"],
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
    ]

    async with _all_places_taken(monkeypatch):
        replay = await asyncio.wait_for(_block(query="next", **LEDGER | {"messages": later}), 20)
        assert _waiting() == []

    assert replay.replay and _lines(caplog) == []


async def test_an_empty_query_takes_no_place(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _all_places_taken(monkeypatch):
        assert await asyncio.wait_for(_start("a", "  "), 20) == []


@pytest.mark.parametrize(("label", "call"), ENTRIES, ids=ENTRY_IDS)
async def test_a_waiting_recall_holds_no_database_connection(
    one_connection_pool: Any,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed()

    async with _all_places_taken(monkeypatch):
        task = asyncio.create_task(call())
        await _until(lambda: _waiting() == ["u1"])
        # The pool has one connection. A waiting recall that holds it makes this checkout fail.
        async with one_connection_pool.connect() as connection:
            await connection.execute(text("SELECT 1"))

    assert await asyncio.wait_for(task, 20)
    await ri.drain_pending_writes()


@pytest.mark.parametrize("subject", ["boss", "u1"], ids=["own-rows", "rows-of-another"])
async def test_the_admin_recall_counts_for_the_person_who_asks(
    store: None,  # noqa: F811
    subject: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limits(monkeypatch, 2)
    _store(memoryAdminAccess=True)
    counted: list[dict[str, int]] = []

    async def search(*_args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        assert kwargs["user_id"] == subject
        counted.append(dict(recall_places._running))
        return []

    monkeypatch.setattr(recall_mod, "_recall_candidates", search)
    actor = MemoryActor(
        user_id="boss",
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )
    query = {"userId": subject, "query": QUERY, "k": 5, "tiers": None, "project": None}

    await reads.recall_rows(actor, AdminCall(query=query))

    assert counted == [{"boss": 1}]
