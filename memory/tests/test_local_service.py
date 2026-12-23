"""The warm local service as a real process: files, modes, idle timer, crash recovery, request
validation, ordering, start race and replacement. Every test starts the service with the stub
embedder, and ``data_dir`` kills what a test leaves."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import textwrap
import threading
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory import __version__, hooks_cli
from memtrunk_memory import local_service as service_module
from memtrunk_memory import local_service_client as client
from memtrunk_memory import local_service_wire as wire
from tests import local_service_support
from tests.local_service_support import (
    REPLY_WAIT_SEC,
    START_WAIT_SEC,
    STUB_ENV,
    USER,
    alive,
    absence_processes,
    attach,
    call_tool,
    capture,
    describe_service_absence,
    is_enriched,
    kill_services,
    lag_first_enrichment,
    parse_ps_time,
    patient_client,
    process_cpu_seconds,
    recall,
    service_absence_message,
    service_env,
    service_state,
    services_of,
    start_failure_message,
    start_service,
    tool_message,
    wait_for,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the service uses Unix sockets")


@pytest.fixture(autouse=True)
def _patient_client(monkeypatch: pytest.MonkeyPatch) -> None:
    patient_client(monkeypatch)


def _mode(path: str | Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.mark.parametrize(
    ("code", "cpu", "expected"),
    [
        (None, 0.5, "process still running, CPU time 0.50 s, load average 9.10 8.00 7.25: log"),
        (
            3,
            12.345,
            "process exited with code 3, CPU time 12.35 s, load average 9.10 8.00 7.25: log",
        ),
        (None, None, "process still running, CPU time gone, load average 9.10 8.00 7.25: log"),
    ],
)
def test_the_start_failure_message_names_the_process_state_the_cpu_time_and_the_load(
    code: int | None, cpu: float | None, expected: str
) -> None:
    process = SimpleNamespace(poll=lambda: code)
    message = start_failure_message(process, 60.04, cpu, (9.1, 8.0, 7.25), "log")
    assert message == f"the service did not start after 60.0 s: {expected}"


def test_the_start_wait_ends_before_the_pytest_timeout_with_room_for_the_message(
    request: pytest.FixtureRequest,
) -> None:
    assert START_WAIT_SEC > 60
    assert START_WAIT_SEC + 10 <= float(request.config.getini("timeout"))


def test_a_service_that_gives_no_hello_fails_after_the_start_wait_with_the_host_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    waits: list[float] = []
    killed: list[bool] = []

    def never_ready(_condition: Any, seconds: float) -> bool:
        waits.append(seconds)
        return False

    process = SimpleNamespace(pid=1, poll=lambda: None, kill=lambda: killed.append(True))
    monkeypatch.setattr(local_service_support.subprocess, "Popen", lambda *_a, **_k: process)
    monkeypatch.setattr(local_service_support.client, "hello", lambda _paths: None)
    monkeypatch.setattr(local_service_support, "process_cpu_seconds", lambda _pid: 0.5)
    monkeypatch.setattr(local_service_support, "wait_for", never_ready)

    with pytest.raises(AssertionError, match="process still running, CPU time 0.50 s, load"):
        start_service(tmp_path / "service")

    assert waits == [START_WAIT_SEC]
    assert killed == [True]


@pytest.mark.parametrize(
    ("cpu", "marker", "processes", "log", "expected"),
    [
        (
            0.5,
            True,
            ["7 S python -m memtrunk_memory.local_service"],
            "stopped by OperationalError",
            "failure marker present, CPU time 0.50 s, load average 9.10 8.00 7.25, processes "
            "7 S python -m memtrunk_memory.local_service, service log: stopped by OperationalError",
        ),
        (
            None,
            False,
            [],
            "",
            "failure marker absent, CPU time unknown, load average 9.10 8.00 7.25, processes "
            "none, service log: empty",
        ),
        (
            1.0,
            False,
            ["1 S a", "2 R b"],
            "log",
            "failure marker absent, CPU time 1.00 s, load average 9.10 8.00 7.25, processes "
            "1 S a | 2 R b, service log: log",
        ),
    ],
)
def test_the_absence_message_names_the_marker_the_processes_the_cpu_the_load_and_the_log(
    cpu: float | None, marker: bool, processes: list[str], log: str, expected: str
) -> None:
    message = service_absence_message(
        waited=2.04,
        state="gone",
        failed_marker=marker,
        processes=processes,
        cpu_seconds=cpu,
        load=(9.1, 8.0, 7.25),
        log_tail=log,
    )
    assert message == f"the service is gone after 2.0 s: {expected}"


def test_the_absence_text_reads_the_log_the_marker_and_the_lock_holder_of_a_data_directory(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    paths = client.ServicePaths.of(data)
    Path(paths.lock).parent.mkdir(parents=True)
    Path(paths.log).write_text("one\nstopped by OperationalError\n")
    Path(paths.failed).touch()
    Path(paths.lock).write_text(f"{os.getpid()}\n")
    text = describe_service_absence(paths, data, "gone", 1.0)
    assert text.startswith("the service is gone after 1.0 s: failure marker present, CPU time ")
    assert "CPU time unknown" not in text
    assert text.endswith("service log: one\nstopped by OperationalError\n")
    Path(paths.failed).unlink()
    Path(paths.lock).unlink()
    Path(paths.log).unlink()
    text = describe_service_absence(paths, data, "starting", 1.0)
    assert "failure marker absent, CPU time unknown" in text
    assert text.endswith("service log: empty")


def test_the_state_of_a_service_follows_its_lock_and_its_answer(data_dir: Path) -> None:
    paths = client.ServicePaths.of(data_dir)
    assert service_state(paths) == "gone"
    Path(paths.lock).parent.mkdir(parents=True, exist_ok=True)
    with open(paths.lock, "w") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        assert service_state(paths) == "starting"
    assert service_state(paths) == "gone"
    start_service(data_dir)
    assert service_state(paths) == "answering"
    assert client.stop(data_dir) == "stopped"
    assert service_state(paths) == "gone"


@pytest.mark.parametrize(
    ("shown", "seconds"),
    [("0:01.50", 1.5), ("  01:02:03\n", 3723.0), ("2-01:02:03", 176523.0)],
)
def test_a_ps_time_is_read_in_seconds(shown: str, seconds: float) -> None:
    assert parse_ps_time(shown) == seconds


def test_the_cpu_time_of_a_process_is_read_and_a_missing_process_has_none() -> None:
    assert process_cpu_seconds(os.getpid()) >= 0.0
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    assert process_cpu_seconds(finished.pid) is None


def test_a_process_that_exits_while_its_stat_is_read_has_no_cpu_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()

    def vanished(self: Path, *args: Any, **kwargs: Any) -> str:
        raise ProcessLookupError(3, "No such process")

    monkeypatch.setattr(Path, "read_text", vanished)
    assert process_cpu_seconds(finished.pid) is None


def test_the_absence_processes_list_the_matching_lines_first_and_cap_the_rest() -> None:
    other = [
        (pid, "S", "python -m memtrunk_memory.local_service --data-dir /tmp/other")
        for pid in range(1, 13)
    ]
    ours = (99, "S", "python -m memtrunk_memory.local_service --data-dir /tmp/mine")
    unrelated = (50, "S", "vim notes.txt")
    lines = absence_processes([*other, unrelated, ours], {"/tmp/mine"})
    assert len(lines) == 10
    assert lines[0] == f"99 S {ours[2]}"
    assert all("vim" not in line for line in lines)
    assert absence_processes([unrelated], {"/tmp/mine"}) == []
    assert absence_processes([ours, *other], {"/tmp/mine"}, limit=1) == [f"99 S {ours[2]}"]


def test_the_service_answers_hello_and_status_and_keeps_its_files_private(data_dir: Path) -> None:
    running = start_service(data_dir)
    hello = running.hello()
    assert hello is not None
    assert (hello["version"], hello["protocol"], hello["pid"]) == (
        __version__,
        wire.PROTOCOL,
        running.process.pid,
    )
    assert hello["fingerprint"] == running.fingerprint
    status = client.status(running.paths)
    assert status is not None
    assert status["requests"] == 0 and status["inFlight"] == 0
    assert status["idleMinutes"] == 30
    assert _mode(data_dir / "service") == 0o700
    assert _mode(running.paths.socket) == 0o600
    assert _mode(running.paths.lock) == 0o600
    assert Path(running.paths.lock).read_text().strip() == str(running.process.pid)
    assert Path(running.paths.socket).name == f"v{__version__}.sock"


def test_a_work_request_extends_the_idle_timer_and_hello_and_status_do_not(
    data_dir: Path,
) -> None:
    """The service reports the idle time that it has left, so the test compares those values and no
    wall-clock bound. A timer of 10 minutes keeps the idle exit out of the test, so a stalled host
    cannot end the service. The exit itself is the subject of the next test."""

    def idle_left() -> float:
        reply = client._call(running.paths.socket, "service/hello", timeout=REPLY_WAIT_SEC)
        assert reply is not None
        return float(reply["idleLeftSeconds"])

    running = start_service(data_dir, minutes=10)
    time.sleep(2.0)
    before_work = idle_left()
    assert capture(running, "A pelican keeps a lighthouse ledger")["result"]["isError"] is False
    after_work = idle_left()
    assert after_work > before_work
    time.sleep(2.0)
    assert running.hello() is not None and client.status(running.paths) is not None
    assert idle_left() < after_work
    assert running.process.poll() is None


def test_after_the_idle_timer_nothing_is_left_behind(data_dir: Path) -> None:
    running = start_service(data_dir, minutes=2 / 60, wait=False)
    assert wait_for(lambda: running.process.poll() is not None, 60)
    assert running.process.returncode == 0
    assert "idle for" in running.log.read_text()
    assert not Path(running.paths.socket).exists()
    assert client._lock_is_free(running.paths.lock)
    assert services_of(str(data_dir)) == []
    assert client.hello(running.paths) is None


def test_the_shutdown_method_and_sigterm_end_the_process_and_remove_the_socket(
    data_dir: Path,
) -> None:
    running = start_service(data_dir)
    assert client._call(running.paths.socket, "service/shutdown", timeout=REPLY_WAIT_SEC) == {
        "ok": True
    }
    assert wait_for(lambda: running.process.poll() is not None)
    assert not Path(running.paths.socket).exists()
    second = start_service(data_dir)
    second.process.send_signal(signal.SIGTERM)
    assert wait_for(lambda: second.process.poll() is not None)
    assert second.process.returncode == 0
    assert not Path(second.paths.socket).exists()


def test_after_kill_9_the_lock_is_free_and_the_next_start_replaces_the_stale_socket(
    data_dir: Path,
) -> None:
    first = start_service(data_dir)
    old_pid = first.process.pid
    first.process.kill()
    first.process.wait()
    assert Path(first.paths.socket).exists()
    assert client._lock_is_free(first.paths.lock)
    assert client.hello(first.paths) is None
    assert client.start_in_background(data_dir, USER, first.env) is True
    assert wait_for(lambda: client.hello(first.paths) is not None)
    assert client.hello(first.paths)["pid"] != old_pid  # type: ignore[index]


def test_a_second_service_exits_at_once_while_the_first_holds_the_lock(data_dir: Path) -> None:
    first = start_service(data_dir)
    second = start_service(data_dir, wait=False)
    assert wait_for(lambda: second.process.poll() is not None)
    assert second.process.returncode == 0
    assert first.process.poll() is None
    assert first.hello() is not None


def test_the_service_exits_when_its_data_directory_is_gone(data_dir: Path) -> None:
    running = start_service(data_dir, arguments=("--watchdog-sec", "0.2"))
    for child in data_dir.iterdir():
        if child.name != "service":
            child.unlink()
    for child in (data_dir / "service").iterdir():
        child.unlink()
    (data_dir / "service").rmdir()
    data_dir.rmdir()
    assert wait_for(lambda: running.process.poll() is not None)


def test_the_service_exits_when_its_socket_file_is_removed(data_dir: Path) -> None:
    running = start_service(data_dir, arguments=("--watchdog-sec", "0.2"))
    os.unlink(running.paths.socket)
    assert wait_for(lambda: running.process.poll() is not None)


def test_the_idle_timer_is_read_from_the_setting(data_dir: Path) -> None:
    running = start_service(data_dir, minutes="7.5")
    status = client.status(running.paths)
    assert status is not None and status["idleMinutes"] == 7.5


def test_a_service_started_with_the_value_zero_exits_at_once(data_dir: Path) -> None:
    running = start_service(data_dir, minutes=0, wait=False)
    assert wait_for(lambda: running.process.poll() is not None)
    assert running.process.returncode == 0
    assert not Path(running.paths.socket).exists()


def _raw(path: str, payload: bytes, *, timeout: float = 10.0) -> bytes:
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(timeout)
        connection.connect(path)
        reply = b""
        try:
            connection.sendall(payload)
            while not reply.endswith(b"\n"):
                chunk = connection.recv(65536)
                if not chunk:
                    break
                reply += chunk
        except (BrokenPipeError, ConnectionResetError):
            pass
        return reply


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        pytest.param(b"{not json\n", -32700, id="bad-json"),
        pytest.param(b"[1,2]\n", -32600, id="a-batch"),
        pytest.param(b"[" * 1_000_000 + b"\n", -32700, id="nested"),
        pytest.param(b'"text"\n', -32600, id="not-an-object"),
        pytest.param(b'{"jsonrpc":"1.0","id":1,"method":"service/hello"}\n', -32600, id="version"),
        pytest.param(b'{"jsonrpc":"2.0","method":"service/hello"}\n', -32600, id="no-id"),
        pytest.param(
            b'{"jsonrpc":"2.0","id":true,"method":"service/hello"}\n', -32600, id="bool-id"
        ),
        pytest.param(b'{"jsonrpc":"2.0","id":1,"method":"service/nope"}\n', -32601, id="method"),
        pytest.param(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n', -32601, id="tools-list"),
    ],
)
def test_malformed_requests_get_an_error_and_do_not_hurt_the_service(
    data_dir: Path, payload: bytes, code: int
) -> None:
    running = start_service(data_dir)
    reply = json.loads(_raw(running.paths.socket, payload))
    assert reply["error"]["code"] == code
    assert running.hello() is not None


def _envelope(running: Any, **changes: Any) -> dict[str, Any]:
    message = tool_message(running, "memory_recall", {"query": "x", "project": "/p"})
    message[wire.ENVELOPE_KEY] |= changes
    return message


def test_a_tool_outside_the_allow_list_is_refused(data_dir: Path) -> None:
    running = start_service(data_dir)
    for name in ("memory_remember", "memory_forget", "memory_status", "anything"):
        message = tool_message(running, name, {})
        reply = wire.exchange(running.paths.socket, message, timeout=REPLY_WAIT_SEC)
        assert reply["error"]["code"] == -32602, name


def test_the_envelope_must_match_the_protocol_the_data_directory_and_the_configuration(
    data_dir: Path,
) -> None:
    running = start_service(data_dir)
    path = running.paths.socket
    cases = {
        "proto": (_envelope(running, proto=99), wire.ERROR_PROTOCOL),
        "dir": (_envelope(running, dir="0" * 16), wire.ERROR_WRONG_DATA_DIR),
        "fp": (_envelope(running, fp="0" * 64), wire.ERROR_CONFIGURATION),
        "budget-zero": (_envelope(running, budget=0), -32602),
        "budget-big": (_envelope(running, budget=10_000), -32602),
        "budget-text": (_envelope(running, budget="9"), -32602),
    }
    for name, (message, code) in cases.items():
        assert wire.exchange(path, message, timeout=REPLY_WAIT_SEC)["error"]["code"] == code, name
    missing = _envelope(running)
    del missing[wire.ENVELOPE_KEY]
    assert wire.exchange(path, missing, timeout=REPLY_WAIT_SEC)["error"]["code"] == -32602
    no_arguments = _envelope(running)
    no_arguments["params"]["arguments"] = [1]
    assert wire.exchange(path, no_arguments, timeout=REPLY_WAIT_SEC)["error"]["code"] == -32602


def test_an_invalid_argument_gets_the_error_of_the_tool_and_not_a_crash(data_dir: Path) -> None:
    running = start_service(data_dir)
    reply = call_tool(running, "memory_recall", {"query": 5, "project": "/p"})
    assert "error" in reply or reply["result"]["isError"]
    assert running.hello() is not None


def test_an_oversize_request_is_refused_and_the_service_lives(data_dir: Path) -> None:
    running = start_service(data_dir)
    big = b'{"jsonrpc":"2.0","id":1,"method":"service/hello","pad":"' + b"x" * (2 << 20) + b'"}\n'
    reply = _raw(running.paths.socket, big)
    assert not reply or json.loads(reply)["error"]["code"] == -32600
    assert running.hello() is not None


def test_a_silent_client_is_dropped_after_the_read_timeout(data_dir: Path) -> None:
    running = start_service(data_dir)
    with socket.socket(socket.AF_UNIX) as silent:
        silent.connect(running.paths.socket)
        assert running.hello() is not None
        silent.settimeout(wire.READ_TIMEOUT_SEC + REPLY_WAIT_SEC)
        assert json.loads(silent.recv(4096))["error"]["code"] == -32600


@pytest.mark.parametrize(
    "lag",
    [0.0, hooks_cli._RECALL_WAIT_FOR_DRAIN_SEC + 1.0],
    ids=["enrichment-at-once", "enrichment-after-the-recall-grace-time"],
)
def test_a_capture_is_found_by_the_recall_that_follows_it(data_dir: Path, lag: float) -> None:
    """The second case lags the enrichment past the grace time of the recall. A loaded host does
    the same, and the recall then misses a turn that the service has accepted."""
    env = lag_first_enrichment(data_dir.parent / "plugin", lag) if lag else None
    running = start_service(data_dir, env=env)
    for number in range(5):
        word = f"zephyrcartography{number}"
        assert (
            capture(running, f"The quokka {word} loves lighthouses")["result"]["isError"] is False
        )
        assert wait_for(partial(is_enriched, data_dir, word), 60), number
        assert word in recall(running, f"quokka {word}"), number


async def test_a_recall_waits_for_the_enrichment_of_a_capture_that_the_service_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = asyncio.Event()
    order: list[str] = []

    async def enrich() -> None:
        await gate.wait()
        order.append("enriched")

    async def send(payload: Any) -> tuple[int, Any]:
        order.append(payload["params"]["name"])
        return 200, {"result": {"isError": False}}

    service = service_module._Service(
        real_dir="/d", version="1", fingerprint="f", idle_seconds=60, send=send
    )
    service._drain = hooks_cli._BackgroundDrain(enrich)
    monkeypatch.setattr(hooks_cli, "_RECALL_WAIT_FOR_DRAIN_SEC", 1000.0)
    await service._run("memory_capture_turn", {"params": {"name": "memory_capture_turn"}})
    recalling = asyncio.create_task(
        service._run("memory_recall", {"params": {"name": "memory_recall"}})
    )
    for _ in range(50):
        await asyncio.sleep(0)
    assert not recalling.done()
    gate.set()
    await asyncio.wait_for(recalling, REPLY_WAIT_SEC)
    await service._drain.close(REPLY_WAIT_SEC)
    assert order[:3] == ["memory_capture_turn", "enriched", "memory_recall"]


def test_the_log_is_private_and_holds_no_request_text(data_dir: Path) -> None:
    marker_text = "-".join(["ultraviolet", "marmalade", "7731"])
    env = service_env()
    assert client.start_in_background(data_dir, USER, env) is True
    paths = client.ServicePaths.of(data_dir)
    assert wait_for(lambda: client.hello(paths) is not None, 60)
    running = attach(data_dir, env)
    capture(running, f"note the {marker_text}")
    recall(running, marker_text)
    wire.exchange(
        paths.socket,
        {"jsonrpc": "2.0", "id": 1, "method": "service/shutdown"},
        timeout=REPLY_WAIT_SEC,
    )
    assert wait_for(lambda: not services_of(str(data_dir)))
    log = Path(paths.log)
    assert _mode(log) == 0o600
    text = log.read_text()
    assert "ready in" in text
    assert marker_text not in text


def test_the_spawned_service_has_no_secret_in_its_arguments_or_environment(data_dir: Path) -> None:
    env = service_env(
        MEMORY_SUMMARIZER_API_KEY="sk-test-secret-1111",
        SOME_SERVICE_TOKEN="tok-test-secret-2222",
        MEMTRUNK_MEMORY_KEY="mk-test-secret-3333",
    )
    assert client.start_in_background(data_dir, USER, env) is True
    paths = client.ServicePaths.of(data_dir)
    assert wait_for(lambda: client.hello(paths) is not None, 60)
    pid = int(client.hello(paths)["pid"])  # type: ignore[index]
    seen = ""
    with contextlib.suppress(FileNotFoundError):
        seen = subprocess.run(
            ["ps", "eww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True
        ).stdout
    proc_environ = Path(f"/proc/{pid}/environ")
    if proc_environ.exists():
        seen += proc_environ.read_bytes().decode(errors="ignore")
    assert "MEMORY_LOCAL_SERVICE_IDLE_MINUTES" in seen
    for name in ("sk-test-secret-1111", "tok-test-secret-2222", "mk-test-secret-3333"):
        assert name not in seen


def test_the_fingerprint_ignores_secrets_and_the_idle_timer_and_sees_other_settings() -> None:
    base = {"MEMORY_LOCAL_SELECTION": "off", "PATH": "/bin"}
    ref = wire.fingerprint("1", "/d", "u", base)
    with_secret = base | {"MEMORY_SUMMARIZER_API_KEY": "sk", "X_TOKEN": "t", "MEMTRUNK_SECRET": "s"}
    assert wire.fingerprint("1", "/d", "u", with_secret) == ref
    assert (
        wire.fingerprint("1", "/d", "u", base | {"MEMORY_LOCAL_SERVICE_IDLE_MINUTES": "5"}) == ref
    )
    assert (
        wire.fingerprint("1", "/d", "u", base | {"MEMTRUNK_CONFIG_DIR": "/x", "ORT_X": "1"}) == ref
    )
    assert wire.fingerprint("1", "/d", "u", base | {"MEMORY_X": ""}) == ref
    lower = {"memory_local_selection": "off", "PATH": "/bin"}
    assert wire.fingerprint("1", "/d", "u", lower) == ref
    for changed in (
        wire.fingerprint("2", "/d", "u", base),
        wire.fingerprint("1", "/e", "u", base),
        wire.fingerprint("1", "/d", "v", base),
        wire.fingerprint("1", "/d", "u", base | {"MEMORY_LOCAL_SELECTION": "on"}),
        wire.fingerprint("1", "/d", "u", base | {"HF_HUB_OFFLINE": "1"}),
    ):
        assert changed != ref


def test_a_long_data_directory_path_puts_the_socket_in_a_hashed_per_user_directory(
    tmp_path: Path,
) -> None:
    deep = tmp_path.joinpath(*(["a_long_directory_name_to_pass_the_limit"] * 3), "data")
    deep.mkdir(parents=True)
    paths = client.ServicePaths.of(deep)
    assert len(Path(paths.real_dir, "service", f"v{__version__}.sock").as_posix().encode()) > 100
    uid = os.getuid()
    expected = f"/tmp/memtrunk-{uid}/{wire.data_dir_id(paths.real_dir)}-v{__version__}.sock"
    assert paths.socket == expected
    assert len(paths.socket.encode()) <= wire.MAX_SOCKET_PATH_BYTES
    short = wire.socket_path("/tmp/x/data", __version__, uid)
    assert short == f"/tmp/x/data/service/v{__version__}.sock"
    try:
        running = start_service(deep)
        assert _mode(os.path.dirname(paths.socket)) == 0o700
        assert _mode(paths.socket) == 0o600
        assert running.hello() is not None
        assert Path(paths.lock).parent == Path(paths.real_dir, "service")
        running.stop()
        assert not Path(paths.socket).exists()
    finally:
        kill_services(str(deep))
        Path(paths.socket).unlink(missing_ok=True)


def test_two_users_cannot_share_a_socket_directory_that_is_not_private(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "open"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    assert not client._owned_private_directory(str(directory), os.getuid())
    assert not client._owned_private_directory(str(directory), os.getuid() + 1)
    directory.chmod(0o700)
    assert client._owned_private_directory(str(directory), os.getuid())
    link = tmp_path / "link"
    link.symlink_to(directory)
    assert not client._owned_private_directory(str(link), os.getuid())


def test_the_peer_user_id_is_the_user_of_this_process() -> None:
    first, second = socket.socketpair(socket.AF_UNIX)
    with first, second:
        assert wire.peer_uid(first) == os.getuid()


def test_a_connection_of_another_user_is_closed_without_an_answer(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> tuple[bytes, bytes]:
        async def send(_payload: Any) -> tuple[int, Any]:
            return 200, {}

        service = service_module._Service(
            real_dir="/d", version="1", fingerprint="f", idle_seconds=60, send=send
        )
        path = str(data_dir / "s.sock")
        server = await asyncio.start_unix_server(service.handle, path=path)
        hello = b'{"jsonrpc":"2.0","id":1,"method":"service/hello"}\n'
        async with server:
            answers = []
            for uid in (os.getuid(), os.getuid() + 1):
                monkeypatch.setattr(wire, "peer_uid", lambda _sock, uid=uid: uid)
                reader, writer = await asyncio.open_unix_connection(path)
                writer.write(hello)
                await writer.drain()
                try:
                    answers.append(await asyncio.wait_for(reader.read(), REPLY_WAIT_SEC))
                except (
                    ConnectionResetError
                ):  # Linux resets a connection that the server drops unread
                    answers.append(b"")
                writer.close()
        return answers[0], answers[1]

    own, foreign = asyncio.run(scenario())
    assert json.loads(own)["result"]["version"] == "1"
    assert foreign == b""


def test_a_service_that_cannot_load_its_model_leaves_a_marker_and_hooks_wait(
    data_dir: Path, tmp_path: Path
) -> None:
    env = service_env(
        MEMORY_EMBEDDING_PROVIDER="local",
        MEMORY_LOCAL_EMBEDDER_CACHE_DIR=str(tmp_path / "empty-cache"),
        HF_HUB_OFFLINE="1",
    )
    running = start_service(data_dir, env=env, wait=False)
    assert wait_for(lambda: running.process.poll() is not None, 60)
    assert running.process.returncode == 1
    assert Path(running.paths.failed).exists()
    assert not Path(running.paths.socket).exists()
    assert client.start_in_background(data_dir, USER, env) is False
    assert services_of(str(data_dir)) == []


def test_a_start_is_refused_for_a_missing_data_directory(tmp_path: Path) -> None:
    assert client.start_in_background(tmp_path / "missing", USER, service_env()) is False
    assert not (tmp_path / "missing").exists()


def test_a_service_of_an_older_version_is_asked_to_leave_when_a_new_one_starts(
    data_dir: Path,
) -> None:
    service_dir = data_dir / "service"
    service_dir.mkdir(mode=0o700)
    old_socket = service_dir / "v0.0.1.sock"
    script = textwrap.dedent(
        """
        import fcntl, json, os, socket, sys
        d = sys.argv[1]
        lock = os.open(d + "/v0.0.1.lock", os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        s = socket.socket(socket.AF_UNIX); s.bind(d + "/v0.0.1.sock"); s.listen(4)
        while True:
            c, _ = s.accept()
            line = c.makefile().readline()
            method = json.loads(line)["method"]
            c.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}) + "\\n").encode())
            c.close()
            if method == "service/shutdown":
                break
        """
    )
    old = subprocess.Popen([sys.executable, "-c", script, str(service_dir)], start_new_session=True)
    try:
        assert wait_for(old_socket.exists)
        env = service_env()
        assert client.start_in_background(data_dir, USER, env) is True
        assert wait_for(lambda: old.poll() is not None)
        paths = client.ServicePaths.of(data_dir)
        assert wait_for(lambda: client.hello(paths) is not None, 60)
        assert paths.socket != str(old_socket)
    finally:
        old.kill()
        old.wait()


def test_a_service_with_another_configuration_is_replaced_once_it_is_old_enough(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = start_service(data_dir)
    changed = service_env(MEMORY_MCP_DEFAULT_K="9")
    assert client.start_in_background(data_dir, USER, changed) is False
    assert first.process.poll() is None
    monkeypatch.setattr(client, "_REPLACE_MIN_UPTIME_SEC", 0.0)
    assert client.start_in_background(data_dir, USER, changed) is True
    assert wait_for(lambda: first.process.poll() is not None)
    assert wait_for(
        lambda: (hello := first.hello()) is not None and hello["pid"] != first.process.pid, 60
    )
    assert first.hello()["fingerprint"] == wire.fingerprint(  # type: ignore[index]
        __version__, first.paths.real_dir, USER, changed
    )


def test_a_service_with_the_same_configuration_is_left_alone(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = start_service(data_dir)
    monkeypatch.setattr(client, "_REPLACE_MIN_UPTIME_SEC", 0.0)
    assert client.start_in_background(data_dir, USER, first.env) is False
    assert first.process.poll() is None


_RACE_SCRIPT = textwrap.dedent(
    """
    import os, sys, time
    from memtrunk_memory import local_service_client as c
    gate, data_dir = sys.argv[1], sys.argv[2]
    open(f"{gate}.ready-{os.getpid()}", "w").close()
    deadline = time.monotonic() + 120
    while not os.path.exists(gate) and time.monotonic() < deadline:
        time.sleep(0.001)
    print(int(c.start_in_background(data_dir, "local-user")))
    """
)


@pytest.mark.parametrize("callers", [2, 8])
def test_first_calls_at_once_start_exactly_one_service(data_dir: Path, callers: int) -> None:
    gate = data_dir.parent / "gate"
    env = service_env()
    processes: list[subprocess.Popen[str]] = []
    try:
        for _ in range(callers):
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-c", _RACE_SCRIPT, str(gate), str(data_dir)],
                    stdout=subprocess.PIPE,
                    env=env,
                    text=True,
                )
            )
        assert wait_for(lambda: len(list(gate.parent.glob(f"{gate.name}.ready-*"))) == callers, 60)
        gate.touch()
        outputs = [process.communicate(timeout=60)[0].strip() for process in processes]
        assert sorted(outputs) == ["0"] * (callers - 1) + ["1"]
        paths = client.ServicePaths.of(data_dir)
        assert wait_for(lambda: client.hello(paths) is not None, 60)
        pid = client.hello(paths)["pid"]  # type: ignore[index]
        assert wait_for(lambda: services_of(str(data_dir)) == [pid])
        assert alive(pid)
    finally:
        gate.touch()
        for process in processes:
            process.kill()
            process.wait()
            process.stdout.close()  # type: ignore[union-attr]


def test_many_clients_get_answers_while_the_requests_run_one_at_a_time(data_dir: Path) -> None:
    running = start_service(data_dir)
    capture(running, "The quokka loves zephyrcartographynine")
    assert wait_for(partial(is_enriched, data_dir, "zephyrcartographynine"), 60)
    results: list[str] = []

    def one(number: int) -> None:
        results.append(recall(running, "quokka zephyrcartographynine", f"s{number}"))

    threads = [threading.Thread(target=one, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(results) == 8 and all("zephyrcartographynine" in text for text in results)
    status = client.status(running.paths)
    assert status is not None and status["requests"] >= 9 and status["inFlight"] == 0


def test_the_stub_environment_keeps_the_provider_off_the_local_model() -> None:
    assert STUB_ENV["MEMORY_EMBEDDING_PROVIDER"] == "fake"
    assert "MEMORY_LOCAL_SERVICE_IDLE_MINUTES" in service_env(1)
    assert services_of("/nonexistent-data-dir") == []


@pytest.mark.parametrize(
    "name",
    [
        "MEMORY_DATABASE_URL",
        "MEMORY_DATABASE_DIRECT_URL",
        "DATABASE_URL",
        "DATABASE_DIRECT_URL",
        "MEMTRUNK_MEMORY_URL",
        "database_url",
    ],
)
def test_a_database_variable_of_the_test_process_never_reaches_a_test_service(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "sqlite+aiosqlite:////leaked/benchmark.db")
    assert name not in service_env()
    assert service_env(**{name: "sqlite+aiosqlite:////own/memtrunk.db"})[name] == (
        "sqlite+aiosqlite:////own/memtrunk.db"
    )


_HOLDER = textwrap.dedent(
    """
    import fcntl, os, sys, time
    lock = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.write(lock, f"{os.getpid()}\\n".encode())
    time.sleep(120)
    """
)


def _hold_the_lock(data_dir: Path, *marks: str) -> subprocess.Popen[bytes]:
    """A process that holds the lock of the service of *data_dir* and opens no socket, like a
    service that is still loading its model."""
    (data_dir / "service").mkdir(mode=0o700, exist_ok=True)
    lock = client.ServicePaths.of(data_dir).lock
    holder = subprocess.Popen([sys.executable, "-c", _HOLDER, lock, *marks], start_new_session=True)
    assert wait_for(lambda: Path(lock).exists() and Path(lock).read_text().strip() != "")
    return holder


def test_status_calls_a_service_that_has_no_socket_yet_starting_and_stop_ends_it(
    data_dir: Path,
) -> None:
    holder = _hold_the_lock(data_dir, "memtrunk_memory.local_service", str(data_dir))
    try:
        assert client.describe(data_dir) == {"state": "starting"}
        assert client.start_in_background(data_dir, USER, service_env()) is False
        assert client.stop(data_dir) == "stopped"
        assert holder.wait(10) is not None
        assert client.describe(data_dir) == {"state": "not running"}
    finally:
        holder.kill()
        holder.wait()


def test_stop_never_signals_a_process_that_is_not_a_service_of_the_directory(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "_STOP_WAIT_SEC", 0.5)
    monkeypatch.setattr(client, "_LOADING_PID_WAIT_SEC", 0.5)
    holder = _hold_the_lock(data_dir)
    try:
        assert client.stop(data_dir) == "still running"
        assert holder.poll() is None
    finally:
        holder.kill()
        holder.wait()


def test_the_service_inherits_no_pipe_from_the_hook_that_starts_it(data_dir: Path) -> None:
    """A host CLI waits for the end of the pipes of a hook. A service that kept one would hold the
    hook open for as long as the service runs."""
    script = (
        "import sys\n"
        "from memtrunk_memory import local_service_client as c\n"
        f"print(int(c.start_in_background({str(data_dir)!r}, 'local-user')))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=service_env(),
        timeout=60,
        check=True,
    )
    assert done.stdout.strip() == "1"
    paths = client.ServicePaths.of(data_dir)
    assert wait_for(lambda: client.hello(paths) is not None, 60)


def test_a_planted_symlink_never_changes_the_mode_of_its_target(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir(mode=0o755)
    target.chmod(0o755)
    link = tmp_path / "link"
    link.symlink_to(target)
    paths = client.ServicePaths(
        real_dir=str(tmp_path),
        uid=os.getuid(),
        socket=str(link / "v.sock"),
        lock=str(tmp_path / "service" / "v.lock"),
        failed=str(tmp_path / "service" / "v.failed"),
        log=str(tmp_path / "service" / "service.log"),
    )
    assert client._prepare_directories(paths) is False
    assert _mode(target) == 0o755
    with pytest.raises(service_module._StartFailed):
        service_module._prepare_directory(str(link))
    assert _mode(target) == 0o755


def test_an_open_directory_of_this_user_is_tightened_to_0700(tmp_path: Path) -> None:
    directory = tmp_path / "open"
    directory.mkdir()
    directory.chmod(0o755)
    service_module._prepare_directory(str(directory))
    assert _mode(directory) == 0o700


def test_the_service_log_stops_at_its_cap_and_says_so_once() -> None:
    import io
    import logging

    stream = io.StringIO()
    handler = service_module._CappedHandler(stream, cap_bytes=300)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("capped-log-test")
    logger.propagate = False
    logger.handlers = [handler]
    for number in range(100):
        logger.warning("line %d %s", number, "x" * 20)
    lines = stream.getvalue().splitlines()
    assert len(stream.getvalue()) < 600
    assert lines[-1] == "log limit reached, later lines that do not fit are dropped"
    assert lines.count("log limit reached, later lines that do not fit are dropped") == 1


def test_info_lines_leave_half_of_the_service_log_to_warnings() -> None:
    import io
    import logging

    stream = io.StringIO()
    handler = service_module._CappedHandler(stream, cap_bytes=600)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("capped-info-log-test")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.handlers = [handler]
    for number in range(100):
        logger.info("line %02d %s", number, "x" * 22)
    logger.info("short")
    logger.warning("w" * 700)
    logger.warning("a late warning")
    lines = stream.getvalue().splitlines()
    assert lines[-1] == "a late warning"
    assert lines.count("log limit for info lines reached, later info lines are dropped") == 1
    assert "short" not in lines
    # 31 bytes for each line. The lines that fit into half of the cap are there, and no more.
    assert sum(len(line) + 1 for line in lines if line.startswith("line ")) == 300 // 31 * 31
