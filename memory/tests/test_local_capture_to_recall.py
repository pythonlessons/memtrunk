"""A turn that the ``capture-turn`` hook stores is recallable from the local engine at the next prompt.

The local engine runs no enrichment worker. The hook enriches what it captured before it exits, with
a cap on batches and on time, and it never fails the user's turn. These tests drive the real hook
entry points against a new SQLite file with default settings: no embedder and no LLM key.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic import ValidationError

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from memtrunk_memory.ingestion import enrichment
from memtrunk_memory.repositories import erase_guard
from memtrunk_memory.shared._recall_executor import get_recall_executor
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from tests.capture_support import capture_turn
from tests.settings_support import reset_settings_caches

PROJECT = "/work/zorblax"
EXCHANGE = {
    "session_id": "s1",
    "cwd": PROJECT,
    "hook_event_name": "Stop",
    "prompt": "How do I tune the zorblaxian flumph allocator for the quuxfrobnicator?",
    "last_assistant_message": "Set the zorblaxian flumph arena to 48 megabytes for it.",
}
RECALL_EVENT = {
    "session_id": "s2",
    "cwd": PROJECT,
    "hook_event_name": "UserPromptSubmit",
    "prompt": "what did we decide about the zorblaxian flumph allocator?",
}


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A new SQLite file and the default settings: no embedder, no reranker, no LLM key."""
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    for name in (
        "MEMORY_DATABASE_DIRECT_URL",
        "MEMORY_SUMMARIZER_API_KEY",
        "MEMORY_SUMMARIZER_PROVIDER",
        "MEMTRUNK_MEMORY_URL",
        "MEMTRUNK_MEMORY_KEY",
        "MEMTRUNK_USER_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    reset_settings_caches()
    return file


def _run(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


def _hook(monkeypatch: pytest.MonkeyPatch, name: str, event: dict[str, Any], *extra: str) -> int:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    return _run("hook", name, *extra)


def _rows(database: Path, sql: str) -> list[tuple[Any, ...]]:
    with sqlite3.connect(database) as connection:
        return connection.execute(sql).fetchall()


def _count(database: Path, table: str) -> int:
    return _rows(database, f"SELECT count(*) FROM {table}")[0][0]


def _counted_batches(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace ``enrich_batch`` with a wrapper that records each call and returns the real result."""
    calls: list[int] = []
    real = enrichment.enrich_batch

    async def counting(sm: Any) -> int:
        calls.append(1)
        return await real(sm)

    monkeypatch.setattr(enrichment, "enrich_batch", counting)
    return calls


def test_hook_turn_is_recallable_on_defaults(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    capsys.readouterr()

    assert _hook(monkeypatch, "recall", RECALL_EVENT) == 0
    output = json.loads(capsys.readouterr().out)
    assert "48 megabytes" in output["additionalContext"]
    assert _rows(database, "SELECT role, embedding IS NULL FROM session_memory ORDER BY id") == [
        ("user", 1),
        ("assistant", 1),
    ]


def test_service_transport_does_not_drain_inline(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drains: list[int] = []
    real = hooks_cli._enrich_captured

    async def recording() -> None:
        drains.append(1)
        await real()

    monkeypatch.setattr(hooks_cli, "_enrich_captured", recording)
    batches = _counted_batches(monkeypatch)
    captured = {"jsonrpc": "2.0", "id": 1, "result": {"isError": False, "content": []}}
    with respx.mock:
        respx.post("http://memory.test/mcp").mock(return_value=httpx.Response(200, json=captured))
        assert _hook(monkeypatch, "capture-turn", EXCHANGE, "--url", "http://memory.test") == 0
    assert drains == [] and batches == []
    assert not database.exists()

    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert drains == [1] and batches


def test_the_capture_hook_stops_at_its_batch_cap(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_ENRICHMENT_BATCH_SIZE", "1")
    reset_settings_caches()
    monkeypatch.setattr(hooks_cli, "_CAPTURE_ENRICH_MAX_BATCHES", 0)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert (_count(database, "memory_capture_turn"), _count(database, "session_memory")) == (2, 0)

    monkeypatch.setattr(hooks_cli, "_CAPTURE_ENRICH_MAX_BATCHES", 1)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE | {"session_id": "s3"}) == 0
    assert (_count(database, "memory_capture_turn"), _count(database, "session_memory")) == (4, 1)


def test_the_capture_hook_does_not_enrich_while_enrichment_is_off(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hooks_cli, "memory_enrichment_enabled", lambda: False)
    calls = _counted_batches(monkeypatch)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert calls == []
    assert (_count(database, "memory_capture_turn"), _count(database, "session_memory")) == (2, 0)


def test_a_hook_stops_its_enrichment_at_the_time_limit_and_keeps_the_capture(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def never(_sm: Any) -> int:
        await asyncio.Event().wait()
        return 1

    monkeypatch.setattr(enrichment, "enrich_batch", never)
    monkeypatch.setattr(hooks_cli, "_HOOK_BUDGET_SEC", 0.2)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert _count(database, "memory_capture_turn") == 2
    assert capsys.readouterr().err.strip().splitlines() == [
        "memtrunk hook capture-turn: time limit reached"
    ]


class _FakeClock:
    """A clock that moves only when a test moves it, so no test depends on the speed of a host."""

    now = 0.0

    def monotonic(self) -> float:
        return self.now


def test_the_enrichment_loop_stops_between_batches_at_its_time_limit(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock, calls = _FakeClock(), []

    async def busy(_sm: Any) -> int:
        calls.append(1)
        clock.now += 0.3
        return 1

    monkeypatch.setattr(enrichment, "time", clock)
    monkeypatch.setattr(enrichment, "enrich_batch", busy)
    monkeypatch.setattr(hooks_cli, "_CAPTURE_ENRICH_MAX_BATCHES", 100)
    monkeypatch.setattr(hooks_cli, "_CAPTURE_ENRICH_SEC", 0.5)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert len(calls) == 2


def test_an_enrichment_error_does_not_fail_the_hook(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def failing(_sm: Any) -> int:
        raise RuntimeError("secret turn text")

    monkeypatch.setattr(enrichment, "enrich_batch", failing)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip().splitlines() == ["memtrunk hook capture-turn: RuntimeError"]
    assert _count(database, "memory_capture_turn") == 2


def _seed(count: int, *, session_id: str = "s1") -> list[Any]:
    return [
        capture_turn(
            ts=f"2026-07-01T00:00:{i:02d}.000Z",
            userId="u1",
            sessionId=session_id,
            role="user",
            content=f"Turn {i} about the zorblaxian flumph allocator in detail.",
            project=PROJECT,
        )
        for i in range(count)
    ]


async def test_enrich_until_idle_stops_at_max_batches(
    db_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_ENRICHMENT_BATCH_SIZE", "2")
    reset_settings_caches()
    sm = get_memory_sessionmaker()
    async with sm() as session, session.begin():
        session.add_all(_seed(7))

    assert await enrichment.enrich_until_idle(sm, max_batches=2) == 4
    assert await hooks_cli.unenriched_turns("u1") == 3
    assert await enrichment.enrich_until_idle(sm, max_batches=None) == 3
    assert await hooks_cli.unenriched_turns("u1") == 0
    assert await enrichment.enrich_until_idle(sm, max_batches=5) == 0


async def test_two_enrichers_at_once_write_each_turn_once(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_ENRICHMENT_BATCH_SIZE", "4")
    reset_settings_caches()
    sm = get_memory_sessionmaker()
    async with sm() as session, session.begin():
        session.add_all(_seed(24))

    await asyncio.gather(
        enrichment.enrich_until_idle(sm, max_batches=None),
        enrichment.enrich_until_idle(sm, max_batches=None),
    )
    await enrichment.enrich_until_idle(sm, max_batches=None)

    async with get_memory_engine().connect() as connection:
        rows = (
            await connection.exec_driver_sql("SELECT sessionContentId FROM session_memory")
        ).all()
    assert sorted(row[0] for row in rows) == sorted({row[0] for row in rows})
    assert len(rows) == 24


def _entity_exchange(tag: str) -> dict[str, Any]:
    return EXCHANGE | {
        "session_id": f"hook-{tag}",
        "prompt": f"Question {tag} about Quuxlarbin{tag} with Alice Johnson at Acme Corp",
        "last_assistant_message": f"Answer {tag} about Quuxlarbin{tag} with Bob Smith at Acme Corp",
    }


def _subprocess_env(database: Path, **extra: str) -> dict[str, str]:
    return os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)} | extra


def _start_hook(
    env: dict[str, str], name: str, event: dict[str, Any], tmp_path: Path
) -> subprocess.Popen[str]:
    """Start a hook process that reads *event* from a file. The child has no stdin pipe, so
    ``communicate()`` has no closed pipe to flush on any Python version."""
    event_file = tmp_path / f"{name}-{uuid.uuid4().hex}.json"
    event_file.write_text(json.dumps(event))
    with event_file.open() as stdin:
        return subprocess.Popen(
            [sys.executable, "-m", "memtrunk_memory", "hook", name],
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
        )


@pytest.mark.parametrize("hooks", [2, 6])
def test_concurrent_capture_hooks_enrich_every_turn_and_keep_every_graph_link(
    database: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hooks: int
) -> None:
    assert _hook(monkeypatch, "capture-turn", _entity_exchange("warm")) == 0
    env = _subprocess_env(database)
    for round_number in range(3):
        started = [
            _start_hook(env, "capture-turn", _entity_exchange(f"{round_number}x{index}"), tmp_path)
            for index in range(hooks)
        ]
        for process in started:
            out, err = process.communicate(timeout=120)
            assert process.returncode == 0 and out == ""
            assert "database is locked" not in err and "Traceback" not in err

    total = 2 * (1 + 3 * hooks)
    assert _count(database, "memory_capture_turn") == total
    assert _rows(database, "SELECT count(DISTINCT sessionContentId) FROM session_memory") == [
        (total,)
    ]
    assert _rows(
        database,
        "SELECT count(*) FROM session_memory m WHERE NOT EXISTS "
        "(SELECT 1 FROM memory_entity_mention x WHERE x.memoryId = m.id)",
    ) == [(0,)]


async def test_the_entity_pass_takes_the_write_lock_before_it_reads(db_file) -> None:
    async with get_memory_sessionmaker()() as session:
        await erase_guard.begin_write(session)
        raw = await (await session.connection()).get_raw_connection()
        assert raw.driver_connection.in_transaction
        await session.rollback()


@contextlib.contextmanager
def _silent_server() -> Iterator[int]:
    """A TCP server that accepts a connection and never answers, like a hung embedder."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(16)
    server.settimeout(0.2)
    held: list[socket.socket] = []
    stop = threading.Event()

    def accept() -> None:
        while not stop.is_set():
            with contextlib.suppress(OSError):
                held.append(server.accept()[0])

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    try:
        yield server.getsockname()[1]
    finally:
        stop.set()
        thread.join()
        for connection in held:
            connection.close()
        server.close()


def test_a_hook_whose_embedder_never_answers_still_ends(database: Path, tmp_path: Path) -> None:
    with _silent_server() as port:
        env = _subprocess_env(
            database,
            MEMORY_EMBEDDING_PROVIDER="remote",
            MEMORY_EMBEDDER_URL=f"http://127.0.0.1:{port}",
        )
        for name, event in (
            ("capture-turn", EXCHANGE),
            ("recall", RECALL_EVENT),
            ("consolidate", EXCHANGE),
        ):
            process = _start_hook(env, name, event, tmp_path)
            out, err = process.communicate(timeout=60)
            assert process.returncode == 0, f"{name}: {err}"


def test_recall_starts_the_recall_pool() -> None:
    get_recall_executor().submit(int).result()
    assert any(t.name.startswith("memtrunk-recall") for t in threading.enumerate())


def test_recall_executor_is_stopped_after_each_test() -> None:
    assert not [t.name for t in threading.enumerate() if t.name.startswith("memtrunk-recall")]


def test_a_turn_that_the_mcp_server_captures_is_recallable(database: Path) -> None:
    server = subprocess.Popen(
        [sys.executable, "-m", "memtrunk_memory", "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_subprocess_env(database),
        text=True,
    )
    assert server.stdin and server.stdout
    request_id = 0

    def call(method: str, params: dict[str, Any]) -> dict[str, Any]:
        nonlocal request_id
        request_id += 1
        message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        server.stdin.write(json.dumps(message) + "\n")  # type: ignore[union-attr]
        server.stdin.flush()  # type: ignore[union-attr]
        return json.loads(server.stdout.readline())  # type: ignore[union-attr]

    def tool(name: str, arguments: dict[str, Any]) -> str:
        reply = call("tools/call", {"name": name, "arguments": arguments})
        return reply["result"]["content"][0]["text"]

    try:
        call(
            "initialize",
            {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t"}},
        )
        turns = [
            {"role": "user", "content": "How do I tune the vorpalquux allocator for the service?"},
            {"role": "assistant", "content": "Set the vorpalquux arena to 48 megabytes please."},
        ]
        tool("memory_capture_turn", {"session_id": "m1", "project": PROJECT, "turns": turns})
        found = tool("memory_recall", {"query": "vorpalquux allocator", "project": PROJECT})
    finally:
        server.stdin.close()
        server.wait(timeout=30)
    assert "48 megabytes" in found
    assert _count(database, "session_memory") == 2


async def test_the_stdio_server_drains_only_after_a_capture_reply() -> None:
    drained: list[int] = []

    async def send(payload: Any) -> tuple[int, Any]:
        failed = payload["params"]["name"] == "memory_recall"
        return 200, {"jsonrpc": "2.0", "id": 1, "result": {"isError": failed, "content": []}}

    async def after_capture() -> None:
        drained.append(1)

    def line(name: str) -> str:
        params = {"name": name, "arguments": {}}
        return json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params})

    stdin = io.StringIO("\n".join(line(n) for n in ("memory_recall", "memory_capture_turn")) + "\n")
    stdout = io.StringIO()
    await hooks_cli.run_mcp_stdio(send, stdin, stdout, after_capture)
    assert drained == [1]
    assert stdout.getvalue().count("\n") == 2


async def test_enrich_until_idle_stops_at_max_seconds(
    db_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock, calls = _FakeClock(), []

    async def busy(_sm: Any) -> int:
        calls.append(1)
        clock.now += 0.2
        return 1

    monkeypatch.setattr(enrichment, "time", clock)
    monkeypatch.setattr(enrichment, "enrich_batch", busy)
    sm = get_memory_sessionmaker()
    assert await enrichment.enrich_until_idle(sm, max_batches=None, max_seconds=0.5) == 3
    assert len(calls) == 3
    assert await enrichment.enrich_until_idle(sm, max_batches=None, max_seconds=0.0) == 0
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("hook", "event"),
    [("capture-turn", EXCHANGE), ("consolidate", EXCHANGE), ("recall", RECALL_EVENT)],
)
def test_a_hook_names_each_bad_setting_and_still_exits_zero(
    database: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hook: str,
    event: dict[str, Any],
) -> None:
    monkeypatch.setenv("MEMORY_HNSW_ITERATIVE_SCAN", "sideways")
    monkeypatch.setenv("MEMORY_HTTP_CONNECT_TIMEOUT_SEC", "0")
    reset_settings_caches()
    assert _hook(monkeypatch, hook, event) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip().splitlines() == [
        f"memtrunk hook {hook}: invalid settings: "
        "MEMORY_HNSW_ITERATIVE_SCAN (Input should be 'off', 'relaxed_order' or 'strict_order'), "
        "MEMORY_HTTP_CONNECT_TIMEOUT_SEC (Input should be greater than 0)"
    ]
    assert "sideways" not in captured.err


def _settings_error(field: str, secret: str) -> ValidationError:
    return ValidationError.from_exception_data(
        "MemorySettings",
        [{"type": "literal_error", "loc": (field,), "input": secret, "ctx": {"expected": "'off'"}}],
    )


def test_a_settings_error_shows_the_message_and_never_the_input() -> None:
    line = hooks_cli._failure_detail(_settings_error("memory_hnsw_iterative_scan", "s3cretvalue"))
    assert line == "invalid settings: MEMORY_HNSW_ITERATIVE_SCAN (Input should be 'off')"


def test_a_validation_error_from_another_model_stays_a_plain_line() -> None:
    line = hooks_cli._failure_detail(_settings_error("not_a_setting", "s3cretvalue"))
    assert line == "ValidationError"


def _jsonrpc_line(method: str, params: dict[str, Any] | None = None, request_id: int = 1) -> str:
    message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
    return json.dumps(message)


def _capture_line(request_id: int) -> str:
    turns = [
        {"role": "user", "content": f"How do I tune the edge allocator arena number {request_id}?"},
        {
            "role": "assistant",
            "content": f"Set the edge arena number {request_id} to 48 megabytes.",
        },
    ]
    arguments = {"session_id": f"e{request_id}", "project": PROJECT, "turns": turns}
    return _jsonrpc_line(
        "tools/call", {"name": "memory_capture_turn", "arguments": arguments}, request_id
    )


class _SignalingStdout(io.StringIO):
    """A stdout that sets *event* once it holds *lines* lines."""

    def __init__(self, event: asyncio.Event, lines: int) -> None:
        super().__init__()
        self._event, self._lines = event, lines

    def write(self, text: str) -> int:
        written = super().write(text)
        if self.getvalue().count("\n") >= self._lines:
            self._event.set()
        return written


async def _ok(_payload: Any) -> tuple[int, Any]:
    return 200, {"jsonrpc": "2.0", "id": 1, "result": {"isError": False, "content": []}}


async def test_a_call_during_a_slow_drain_is_answered_at_once() -> None:
    answered = asyncio.Event()

    async def slow_drain() -> None:
        await asyncio.wait_for(answered.wait(), 10)

    stdin = io.StringIO(_capture_line(1) + "\n" + _jsonrpc_line("tools/list", None, 2) + "\n")
    await asyncio.wait_for(
        hooks_cli.run_mcp_stdio(_ok, stdin, _SignalingStdout(answered, 2), slow_drain), 30
    )
    assert answered.is_set()


async def test_captures_during_a_drain_make_exactly_one_more_drain_follow() -> None:
    runs: list[int] = []
    first_started, release = asyncio.Event(), asyncio.Event()

    async def drain() -> None:
        runs.append(1)
        if len(runs) == 1:
            first_started.set()
            await release.wait()

    class Stdout(io.StringIO):
        def write(self, text: str) -> int:
            written = super().write(text)
            if self.getvalue().count("\n") == 3:
                release.set()
            return written

    lines = "\n".join(_capture_line(i) for i in (1, 2, 3)) + "\n"
    await asyncio.wait_for(hooks_cli.run_mcp_stdio(_ok, io.StringIO(lines), Stdout(), drain), 30)
    assert runs == [1, 1]


async def test_closing_stdin_during_a_drain_waits_up_to_the_budget_and_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancelled: list[int] = []

    async def hung_drain() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(1)
            raise

    monkeypatch.setattr(hooks_cli, "_HOOK_BUDGET_SEC", 0.3)
    await hooks_cli.run_mcp_stdio(
        _ok, io.StringIO(_capture_line(1) + "\n"), io.StringIO(), hung_drain
    )
    assert cancelled == [1]


async def test_an_mcp_drain_error_is_one_stderr_line_and_not_an_exception(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def failing() -> None:
        raise RuntimeError("secret turn text")

    monkeypatch.setattr(hooks_cli, "_enrich_captured", failing)
    await hooks_cli._enrich_after_mcp_capture()
    assert capsys.readouterr().err.strip().splitlines() == [
        "memtrunk mcp: enrichment failed: RuntimeError"
    ]


class _McpClient:
    """A newline-delimited JSON-RPC client for a real ``memtrunk mcp`` subprocess."""

    def __init__(self, command: list[str], env: dict[str, str]) -> None:
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
        )
        assert self.process.stdin and self.process.stdout
        self._stdin, self._stdout = self.process.stdin, self.process.stdout
        self._next_id = 0
        self.call(
            "initialize",
            {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t"}},
        )

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        self._stdin.write(_jsonrpc_line(method, params, self._next_id) + "\n")
        self._stdin.flush()
        return json.loads(self._stdout.readline())

    def capture(self, number: int) -> dict[str, Any]:
        message = json.loads(_capture_line(number))
        return self.call(message["method"], message["params"])

    def close(self) -> tuple[int, str]:
        self._stdin.close()
        code = self.process.wait(timeout=60)
        return code, self.process.stderr.read()  # type: ignore[union-attr]


def test_the_mcp_server_survives_a_failed_drain(database: Path, tmp_path: Path) -> None:
    script = tmp_path / "mcp_with_failing_drain.py"
    script.write_text(
        "import sys\n"
        "import memtrunk_memory.hooks_cli as h\n"
        "async def boom():\n"
        "    raise RuntimeError('engine fault during the drain')\n"
        "h._enrich_captured = boom\n"
        "from memtrunk_memory.__main__ import main\n"
        "sys.argv = ['memtrunk', 'mcp']\n"
        "main()\n"
    )
    client = _McpClient([sys.executable, str(script)], _subprocess_env(database))
    assert client.capture(1)["result"]["isError"] is False
    assert "tools" in client.call("tools/list")["result"]
    assert client.capture(2)["result"]["isError"] is False
    code, err = client.close()
    assert code == 0
    assert "memtrunk mcp: enrichment failed: RuntimeError" in err
    assert _count(database, "memory_capture_turn") == 4


def test_two_captures_in_a_row_through_the_mcp_server_are_both_enriched(database: Path) -> None:
    client = _McpClient([sys.executable, "-m", "memtrunk_memory", "mcp"], _subprocess_env(database))
    client.capture(1)
    client.capture(2)
    code, _ = client.close()
    assert code == 0
    assert _count(database, "session_memory") == 4


def test_closing_stdin_while_the_embedder_hangs_exits_cleanly(database: Path) -> None:
    with _silent_server() as port:
        env = _subprocess_env(
            database,
            MEMORY_EMBEDDING_PROVIDER="remote",
            MEMORY_EMBEDDER_URL=f"http://127.0.0.1:{port}",
        )
        client = _McpClient([sys.executable, "-m", "memtrunk_memory", "mcp"], env)
        client.capture(1)
        assert "tools" in client.call("tools/list")["result"]
        code, _ = client.close()
    assert code == 0


def test_a_budget_that_is_already_spent_does_not_cut_the_capture(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def never(_sm: Any) -> int:
        await asyncio.Event().wait()
        return 1

    monkeypatch.setattr(enrichment, "enrich_batch", never)
    monkeypatch.setattr(hooks_cli, "_HOOK_BUDGET_SEC", 0.0)
    assert _hook(monkeypatch, "capture-turn", EXCHANGE) == 0
    assert _count(database, "memory_capture_turn") == 2
    assert capsys.readouterr().err.strip().splitlines() == [
        "memtrunk hook capture-turn: time limit reached"
    ]


async def test_a_recall_waits_for_the_running_drain_but_only_for_a_grace_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drained: list[int] = []
    recall_saw: list[list[int]] = []

    async def drain() -> None:
        for _ in range(5):
            await asyncio.sleep(0)
        drained.append(1)

    async def send(payload: Any) -> tuple[int, Any]:
        if payload["params"]["name"] == "memory_recall":
            recall_saw.append(list(drained))
        return await _ok(payload)

    recall = _jsonrpc_line(
        "tools/call", {"name": "memory_recall", "arguments": {"query": "edge"}}, 2
    )
    lines = _capture_line(1) + "\n" + recall + "\n"
    monkeypatch.setattr(hooks_cli, "_RECALL_WAIT_FOR_DRAIN_SEC", 1000.0)
    await hooks_cli.run_mcp_stdio(send, io.StringIO(lines), io.StringIO(), drain)
    assert recall_saw == [[1]]

    async def hung_drain() -> None:
        await asyncio.Event().wait()

    drained.clear()
    recall_saw.clear()
    monkeypatch.setattr(hooks_cli, "_RECALL_WAIT_FOR_DRAIN_SEC", 0.2)
    monkeypatch.setattr(hooks_cli, "_HOOK_BUDGET_SEC", 0.3)
    await hooks_cli.run_mcp_stdio(send, io.StringIO(lines), io.StringIO(), hung_drain)
    assert recall_saw == [[]]
