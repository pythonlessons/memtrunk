"""The one log line that each recall writes, and the waits that it counts.

The line holds numbers and a fixed entry label. These tests drive each entry point against a real
SQLite store with the fake embedder, so ``recall()`` itself runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import sqlite3
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import exc, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import Pool

from memtrunk_memory.admin import reads
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor, MemoryAdminError
from memtrunk_memory.clients.embedder_client import get_embedder, reset_models_for_testing
from memtrunk_memory.injection import loop_reading
from memtrunk_memory.injection import recall_injection as ri
from memtrunk_memory.observability import recall_metrics
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared import _recall_executor, recall_timing
from memtrunk_memory.shared.platform import engine as engine_module
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker, use_memory_engine
from memtrunk_memory.shared.selection_scoring import SelectionError
from tests.conftest import _schema_template
from tests.settings_support import reset_settings_caches

PREFIX = "[memory] recall timing "
FIELDS = [
    "request_ms",
    "scope_ms",
    "total_ms",
    "gather_wall_ms",
    "lexical_ms",
    "query_embed_ms",
    "dense_parent_ms",
    "dense_chunk_ms",
    "concept_ms",
    "fusion_ms",
    "fetch_memories_ms",
    "rerank_ms",
    "reselect_embeddings_ms",
    "finalize_ms",
    "session_vote_ms",
    "temporal_boost_ms",
    "gate_score_ms",
    "render_ms",
    "select_ms",
    "pool_wait_ms",
    "executor_wait_ms",
    "place_wait_ms",
    "recalls",
    "pool_checkouts",
    "rows",
    "dense_skip",
    "rerank_fail",
    "fail",
    "deadline",
    "cancel",
    "busy",
]
STRICT = re.compile(
    r"\[memory\] recall timing (?:block|hop|mcp|admin|recall)(?: [a-z_]+=\d+(?:\.\d{1,2})?)+"
)
QUERY = "postgres storage"


@pytest.fixture(autouse=True)
def _providers(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("MEMTRUNK_MEMORY_EXTENSIONS", "off")
    reset_settings_caches()
    reset_models_for_testing()
    recall_metrics.reset_for_testing()
    caplog.set_level(logging.INFO, logger="memtrunk_memory")
    yield
    reset_models_for_testing()
    reset_settings_caches()


@pytest.fixture
def open_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ri, "memory_injection_enabled", lambda: True)
    monkeypatch.setattr(ri, "_memory_opt_in", lambda _request: True)
    monkeypatch.setattr(reads, "memory_enrichment_enabled", lambda: True)


async def _seed(*, user: str = "u1", content: str = "postgres storage note", **row: Any) -> None:
    async with get_memory_sessionmaker()() as session:
        await insert_memories(
            session,
            [
                {
                    "sessionContentId": 1,
                    "userId": user,
                    "sessionId": "other-session",
                    "ts": "2026-07-11T00:00:00.000Z",
                    "role": "user",
                    "content": content,
                    "embedding": get_embedder().embed_documents([content])[0],
                    "importance": None,
                    "concepts": None,
                    "enrichedAt": "2026-07-11T00:00:00.000Z",
                }
                | row
            ],
        )
        await session.commit()


@pytest_asyncio.fixture
async def store(db_engine: Any, open_gates: None) -> AsyncIterator[None]:
    await _seed()
    yield
    await ri.drain_pending_writes()


async def _block(
    *, deadline_ms: int = 0, user: str = "u1", query: str = QUERY, **kwargs: Any
) -> Any:
    request = SimpleNamespace(state=SimpleNamespace(proxy_memory_enabled=True, proxy_user_id=user))
    kwargs.setdefault("attribution_session_id", "asking-session")
    return await ri.build_recalled_memory_deadlined(
        request, lambda: query, user, deadline_ms=deadline_ms, **kwargs
    )


async def _hop() -> Any:
    return await loop_reading.run_hop(
        get_memory_sessionmaker(),
        user_id="u1",
        query=QUERY,
        project=None,
        now=None,
        seen_ids=set(),
    )


async def _mcp() -> Any:
    return await ri.execute_mcp_recall(user_id="u1", query=QUERY)


async def _admin() -> Any:
    actor = MemoryActor(
        user_id="u1",
        role="member",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )
    query = {"userId": "u1", "query": QUERY, "k": 5, "tiers": None, "project": None}
    return await reads.recall_rows(actor, AdminCall(query=query))


async def _direct() -> Any:
    return await recall_mod.recall(get_memory_sessionmaker(), user_id="u1", query=QUERY)


ENTRIES: list[tuple[str, Callable[[], Awaitable[Any]]]] = [
    ("block", _block),
    ("block", lambda: _block(deadline_ms=60_000)),
    ("hop", _hop),
    ("mcp", _mcp),
    ("admin", _admin),
    ("recall", _direct),
]
ENTRY_IDS = ["block", "block-deadline", "hop", "mcp", "admin", "recall"]


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [m for r in caplog.records if (m := r.getMessage()).startswith(PREFIX)]


def _only_line(caplog: pytest.LogCaptureFixture) -> tuple[str, dict[str, float]]:
    (line,) = _lines(caplog)
    assert STRICT.fullmatch(line), line
    assert "failed" not in line and "skipped" not in line, line
    entry, *pairs = line.removeprefix(PREFIX).split(" ")
    assert [pair.split("=")[0] for pair in pairs] == FIELDS
    return entry, {name: float(value) for name, value in (pair.split("=") for pair in pairs)}


def _flags(fields: dict[str, float]) -> tuple[float, float, float]:
    return fields["fail"], fields["deadline"], fields["cancel"]


@pytest.mark.parametrize(("label", "call"), ENTRIES, ids=ENTRY_IDS)
async def test_each_entry_point_writes_one_line(
    store: None,
    label: str,
    call: Callable[[], Awaitable[Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    await call()

    entry, fields = _only_line(caplog)
    assert (entry, fields["recalls"], fields["rows"]) == (label, 1, 1)
    assert _flags(fields) == (0, 0, 0)
    assert fields["request_ms"] >= fields["total_ms"] > 0


async def test_the_block_times_the_scope_and_the_selection(
    store: None, caplog: pytest.LogCaptureFixture
) -> None:
    await _block()

    _, fields = _only_line(caplog)
    assert fields["scope_ms"] > 0 and fields["select_ms"] > 0


@pytest.mark.parametrize(("label", "call"), ENTRIES, ids=ENTRY_IDS)
async def test_a_failed_recall_writes_one_line(
    store: None,
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(recall_mod, "_recall_candidates", AsyncMock(side_effect=RuntimeError()))

    await call()

    entry, fields = _only_line(caplog)
    assert (entry, fields["recalls"], fields["rows"]) == (label, 1, 0)
    assert _flags(fields) == (1, 0, 0)


@pytest.mark.parametrize(
    ("module", "name", "call"),
    [(ri, "_select_and_render_block", _block), (loop_reading, "filter_new_rows", _hop)],
    ids=["block", "hop"],
)
async def test_a_failure_after_the_recall_sets_the_flag(
    store: None,
    module: Any,
    name: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(module, name, lambda *_a, **_k: 1 / 0)

    await call()

    assert _flags(_only_line(caplog)[1]) == (1, 0, 0)


@pytest.mark.parametrize("call", [_block, _mcp], ids=["block", "mcp"])
async def test_an_error_that_leaves_the_entry_point_writes_one_line(
    store: None,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(ri, "open_principal", AsyncMock(side_effect=RuntimeError()))

    with pytest.raises(RuntimeError):
        await call()

    _, fields = _only_line(caplog)
    assert fields["recalls"] == 0 and _flags(fields) == (1, 0, 0)


def _block_the_search(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    entered = asyncio.Event()

    async def never(*_args: Any, **_kwargs: Any) -> Any:
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(recall_mod, "_recall_candidates", never)
    return entered


async def test_a_recall_at_its_deadline_writes_one_line(
    store: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _block_the_search(monkeypatch)

    assert await _block(deadline_ms=1000) is None

    entry, fields = _only_line(caplog)
    assert (entry, fields["recalls"]) == ("block", 1)
    assert _flags(fields) == (0, 1, 0)


@pytest.mark.parametrize(("label", "call"), ENTRIES, ids=ENTRY_IDS)
async def test_a_cancelled_recall_writes_one_line_and_stays_cancelled(
    store: None,
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    entered = _block_the_search(monkeypatch)
    task = asyncio.create_task(call())
    await asyncio.wait_for(entered.wait(), 10)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    entry, fields = _only_line(caplog)
    assert (entry, fields["recalls"]) == (label, 1)
    assert _flags(fields) == (0, 0, 1)


async def test_a_replay_of_a_saved_block_writes_no_line(
    store: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ri, "memory_ledger_enabled", lambda: True)
    first = {"role": "user", "content": QUERY}
    turn = {"pin_key": "p", "session_id": "s", "messages": [first]}
    assert (await _block(**turn)).replay
    assert len(_lines(caplog)) == 1
    caplog.clear()

    later = [first, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    replay = await _block(query="next", **turn | {"messages": later})

    assert replay.replay and _lines(caplog) == []


@pytest.mark.parametrize(
    ("gate", "call"),
    [
        ("memory_injection_enabled", _block),
        ("_memory_opt_in", _block),
        ("_project_memory_enabled", _block),
        ("_project_memory_enabled", _mcp),
    ],
    ids=["switch", "opt-in", "block-project", "mcp-project"],
)
async def test_a_closed_gate_writes_no_line(
    store: None,
    gate: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    closed = AsyncMock if gate == "_project_memory_enabled" else lambda **_: lambda *_a: False
    monkeypatch.setattr(ri, gate, closed(return_value=False))

    await call()

    assert _lines(caplog) == []


async def test_a_refused_admin_recall_and_an_empty_query_write_no_line(
    store: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(reads, "memory_enrichment_enabled", lambda: False)

    with pytest.raises(MemoryAdminError):
        await _admin()
    await recall_mod.recall(get_memory_sessionmaker(), user_id="u1", query="  ")

    assert _lines(caplog) == []


async def test_the_line_holds_no_text_of_the_request(
    db_engine: Any,
    open_gates: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    user, session, project = "MARKERuser", "MARKERsession", "/MARKERproject"
    await _seed(user=user, content="MARKERcontent postgres", project=project)
    request = {"user": user, "query": "MARKERquery postgres", "project": project}
    ids = {"session_id": session, "attribution_session_id": session, "pin_key": "MARKERpin"}

    recalled = await _block(**request, **ids, messages=[{"role": "user", "content": "MARKER"}])
    assert "MARKERcontent" in recalled.block
    monkeypatch.setattr(
        recall_mod, "_recall_candidates", AsyncMock(side_effect=RuntimeError("MARKERerror"))
    )
    await recall_mod.recall(get_memory_sessionmaker(), user_id=user, query="MARKERquery")
    await ri.drain_pending_writes()

    lines = _lines(caplog)
    assert len(lines) == 2 and all(STRICT.fullmatch(line) for line in lines)
    assert not any("MARKER" in line for line in lines)


class _FailingGate:
    async def plan(self, _user_id: str, _session_id: str) -> Any:
        return SimpleNamespace(recall_overrides=lambda: {})

    async def select(self, _ctx: Any, _plan: Any) -> Any:
        raise SelectionError("deadline")


async def test_two_recalls_in_one_request_give_one_line_and_two_splits(
    store: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    search = recall_mod._recall_candidates

    async def slow(*args: Any, **kwargs: Any) -> Any:
        with recall_timing.stage("concept"):
            pass
        recall_timing._current.get().add("concept", 1000.0)
        return await search(*args, **kwargs)

    monkeypatch.setattr(recall_mod, "_recall_candidates", slow)
    monkeypatch.setattr(ri, "_mcp_local_provider", AsyncMock(return_value=_FailingGate()))

    with recall_timing.collect_stages() as caller:
        result = await _mcp()

    assert result["selection"]["reason"] == "deadline"
    entry, fields = _only_line(caplog)
    assert (entry, fields["recalls"], fields["rows"]) == ("mcp", 2, 2)
    assert 2000 <= fields["concept_ms"] < 3000
    assert 2000 <= caller.durations["concept"] < 3000
    splits = recall_metrics.recall_metrics_snapshot(user_id="u1")["recallStages"]["recent"]
    assert len(splits) == 2 and all(1000 <= split["conceptMs"] < 2000 for split in splits)


def test_a_line_inside_a_line_writes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    with recall_timing.recall_line("block"):
        with recall_timing.recall_line("hop"):
            recall_timing.mark_outcome(failed=True)
        assert _lines(caplog) == []

    assert _only_line(caplog)[0] == "block"


async def test_a_broken_log_does_not_break_the_recall(
    store: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any) -> None:
        raise RuntimeError("log exploded")

    monkeypatch.setattr(recall_timing.logger, "info", broken)

    assert await _direct()


def test_the_line_never_reaches_stdout_in_a_process_with_no_log_handler() -> None:
    """A hook writes context to stdout. The package attaches no handler there, and Python's
    last-resort handler starts at WARNING."""
    script = (
        "from memtrunk_memory.shared import recall_timing as t\n"
        "with t.recall_line('recall'):\n"
        "    t.mark_outcome(failed=True)\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=True
    )

    assert (done.stdout, done.stderr) == ("", "")


@pytest_asyncio.fixture
async def one_connection_pool(tmp_path: Any, open_gates: None) -> AsyncIterator[Any]:
    """A store file behind the timed pool class with exactly one connection."""
    database = tmp_path / "pool.db"
    with contextlib.closing(sqlite3.connect(database)) as target:
        _schema_template().backup(target)
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{database}",
        poolclass=engine_module.TimedQueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=5,
    )
    use_memory_engine(engine, async_sessionmaker(engine, expire_on_commit=False))
    yield engine
    await engine.dispose()


async def test_a_full_pool_shows_as_pool_wait(
    one_connection_pool: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    await _seed()
    held = await one_connection_pool.connect()
    clock = 0.0
    waiting = asyncio.Event()

    def connect(pool: Any) -> Any:
        waiting.set()
        return Pool.connect(pool)

    monkeypatch.setattr(engine_module.AsyncAdaptedQueuePool, "connect", connect, raising=False)
    monkeypatch.setattr(recall_timing, "time", SimpleNamespace(perf_counter=lambda: clock))
    task = asyncio.create_task(_direct())
    await asyncio.wait_for(waiting.wait(), 10)
    clock = 7.0
    await held.close()

    assert await task

    _, fields = _only_line(caplog)
    assert fields["pool_wait_ms"] >= 7000 and fields["pool_checkouts"] >= 1


async def test_a_checkout_that_gets_no_connection_is_timed_and_not_counted(tmp_path: Any) -> None:
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path}/pool.db",
        poolclass=engine_module.TimedQueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.05,
    )
    async with engine.connect() as held:
        await held.execute(text("SELECT 1"))
        with recall_timing.collect_stages() as timings:
            with pytest.raises(exc.TimeoutError):
                await engine.connect()
    await engine.dispose()

    assert timings.durations[recall_timing.POOL_WAIT] >= 40
    assert timings.pool_checkouts == 0


async def test_only_the_pooled_memory_engine_gets_the_timed_pool() -> None:
    url = "postgresql+asyncpg://memory@127.0.0.1:1/memory"
    engine = create_async_engine(url, **engine_module._memory_engine_kwargs(url))
    plain = create_async_engine(url)

    assert type(engine.pool) is engine_module.TimedQueuePool
    assert type(engine.pool.recreate()) is engine_module.TimedQueuePool
    # The pool logger keeps SQLAlchemy's name, so its messages stay out of memory's handlers.
    assert engine.pool.logger.name == plain.pool.logger.name
    assert "poolclass" not in engine_module._direct_engine_kwargs(url)
    assert "poolclass" not in engine_module._memory_engine_kwargs("sqlite+aiosqlite://")
    await engine.dispose()
    await plain.dispose()


@pytest.fixture
def one_recall_thread(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("MEMORY_RECALL_EXECUTOR_WORKERS", "1")
    reset_settings_caches()
    _recall_executor.reset_recall_executor_for_testing()
    release = threading.Event()
    yield release
    release.set()
    _recall_executor.reset_recall_executor_for_testing()


@pytest.mark.parametrize("cancel", [False, True], ids=["started", "cancelled-in-the-queue"])
async def test_the_executor_wait_is_the_time_in_the_queue(
    one_recall_thread: threading.Event, cancel: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = 0.0
    added_on: list[int] = []

    class _Watched(recall_timing.RecallStageTimings):
        def add(self, stage_name: str, duration_ms: float) -> None:
            added_on.append(threading.get_ident())
            super().add(stage_name, duration_ms)

    def work() -> None:
        nonlocal clock
        clock += 5.0

    monkeypatch.setattr(recall_timing, "RecallStageTimings", _Watched)
    monkeypatch.setattr(recall_timing, "time", SimpleNamespace(perf_counter=lambda: clock))
    busy = asyncio.create_task(_recall_executor.run_on_recall_executor(one_recall_thread.wait, 30))
    await asyncio.sleep(0)

    with recall_timing.collect_stages() as timings:
        queued = asyncio.create_task(_recall_executor.run_on_recall_executor(work))
        await asyncio.sleep(0)
        clock = 1.0
        if cancel:
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
        one_recall_thread.set()
        if not cancel:
            await queued
    await busy

    assert timings.durations == {recall_timing.EXECUTOR_WAIT: 1000.0}
    assert added_on == [threading.get_ident()]


async def test_with_no_collector_the_executor_reads_no_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_clock() -> float:
        raise AssertionError("the clock was read")

    monkeypatch.setattr(recall_timing, "time", SimpleNamespace(perf_counter=no_clock))

    assert await _recall_executor.run_on_recall_executor(int, "7") == 7
