"""Real processes for the warm local service tests: a short data directory, a service started with
the stub embedder, and a reaper that leaves no process behind.

The stub is ``MEMORY_EMBEDDING_PROVIDER=fake``, so no test loads a model. Every service runs in a
new process. The directory fixture cleans up even if the test fails.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory import __version__
from memtrunk_memory import local_service_client as client
from memtrunk_memory import local_service_wire as wire

STUB_ENV = {
    "MEMORY_EMBEDDING_PROVIDER": "fake",
    "MEMORY_LOCAL_SELECTION": "off",
    "MEMTRUNK_MEMORY_EXTENSIONS": "off",
}
SERVICE_PLUGIN = Path(__file__).parent / "service_plugin"
DATABASE_ENV = frozenset({*wire._DATABASE_NAMES, "MEMTRUNK_MEMORY_URL"})
USER = "local-user"
START_WAIT_SEC = 100.0
REPLY_WAIT_SEC = 30.0
EVENT_WAIT_SEC = 60.0
TOOL_BUDGET_SEC = 45.0
_MODULE = "memtrunk_memory.local_service"
_DIRECTORIES: list[str] = []


def process_table() -> list[tuple[int, str, str]]:
    """Every process as (pid, state, command line). ``/proc`` serves Linux, and ``ps`` serves
    macOS."""
    proc = Path("/proc")
    if (proc / "self" / "stat").exists():
        rows = []
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                state = (entry / "stat").read_text().rsplit(")", 1)[1].split()[0]
                command = (
                    (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                )
            except (OSError, IndexError):
                continue
            rows.append((int(entry.name), state, command))
        return rows
    out = subprocess.run(
        ["ps", "-axo", "pid=,stat=,command="], capture_output=True, text=True, check=True
    ).stdout
    rows = []
    for line in out.splitlines():
        pid, _, rest = line.strip().partition(" ")
        state, _, command = rest.strip().partition(" ")
        rows.append((int(pid), state, command))
    return rows


def services_of(*directories: str) -> list[int]:
    """The pids of live service processes that serve one of *directories*."""
    marks = {d for directory in directories for d in (directory, os.path.realpath(directory))}
    return [
        pid
        for pid, state, command in process_table()
        if _MODULE in command and not state.startswith("Z") and any(m in command for m in marks)
    ]


def alive(pid: int) -> bool:
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    states = [state for p, state, _ in process_table() if p == pid]
    return bool(states) and not states[0].startswith("Z")


def wait_for(
    condition: Callable[[], bool], seconds: float = EVENT_WAIT_SEC, step: float = 0.05
) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(step)
    return condition()


def patient_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the waits of ``local_service_client`` 30 seconds, so a loaded host cannot fail a test.

    The product waits are 0.25 s for a hello, 2 s for an admin call and 5 s for a stop or a
    replacement. They suit a hook on a laptop. A test that calls the client in its own process
    gets ``None`` or ``still running`` from a host that is ten times slower.
    """
    for name in ("_HELLO_TIMEOUT_SEC", "_ADMIN_TIMEOUT_SEC", "_STOP_WAIT_SEC", "_REPLACE_WAIT_SEC"):
        monkeypatch.setattr(client, name, REPLY_WAIT_SEC)


def kill_services(*directories: str) -> None:
    for pid in services_of(*directories):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    wait_for(lambda: not services_of(*directories), 5)


@dataclass
class Running:
    """One service process that a test started itself."""

    process: subprocess.Popen[bytes] | None
    data_dir: Path
    env: dict[str, str]
    paths: client.ServicePaths
    log: Path

    @property
    def fingerprint(self) -> str:
        return wire.fingerprint(__version__, self.paths.real_dir, USER, self.env)

    def hello(self) -> dict[str, Any] | None:
        return client.hello(self.paths)

    def stop(self) -> None:
        if self.process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            self.process.send_signal(signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(10)


def attach(data_dir: Path, env: Mapping[str, str]) -> Running:
    """A handle for a service that something else started, such as ``start_in_background``."""
    return Running(None, data_dir, dict(env), client.ServicePaths.of(data_dir), data_dir / "x")


def service_env(minutes: float | str = 30, **extra: str) -> dict[str, str]:
    """The environment of a test service. ``PYTHONPATH`` holds ``service_plugin``, which gives the
    service the 30 second time limits of ``service_time_limits``.

    A database variable of the test process never reaches the service. The service lets such a
    variable win over ``--data-dir``, so a variable that an earlier test left behind would move
    the database away from ``<data_dir>/memtrunk.db``. A test that wants one passes it in *extra*.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if not wire.is_secret_name(key) and key.upper() not in DATABASE_ENV
    }
    path = os.pathsep.join(filter(None, [str(SERVICE_PLUGIN), env.get("PYTHONPATH")]))
    own = {"MEMORY_LOCAL_SERVICE_IDLE_MINUTES": str(minutes), "PYTHONPATH": path}
    return env | STUB_ENV | own | extra


def parse_ps_time(text: str) -> float:
    """Seconds of a ``ps`` time such as ``1:02.50``, ``01:02:03`` or ``2-01:02:03``."""
    days, _, clock = text.strip().rpartition("-")
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds + 86400 * int(days or 0)


def process_cpu_seconds(pid: int) -> float | None:
    """CPU seconds that process *pid* used, or None when the process is gone.

    A stalled host shows as little CPU time and a slow import shows as much CPU time.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        shown = subprocess.run(
            ["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True, check=False
        ).stdout
        return parse_ps_time(shown) if shown.strip() else None
    user, system = stat.rpartition(")")[2].split()[11:13]
    return (int(user) + int(system)) / os.sysconf("SC_CLK_TCK")


def start_failure_message(
    process: Any,
    waited: float,
    cpu_seconds: float | None,
    load: tuple[float, float, float],
    log_tail: str,
) -> str:
    """The text of the failure when a service gave no hello in time, with the host state."""
    code = process.poll()
    state = "still running" if code is None else f"exited with code {code}"
    cpu = "gone" if cpu_seconds is None else f"{cpu_seconds:.2f} s"
    return (
        f"the service did not start after {waited:.1f} s: process {state}, CPU time {cpu}, "
        f"load average {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}: {log_tail}"
    )


def service_state(paths: client.ServicePaths) -> str:
    """What the service of *paths* does, read from its own signals and not from the process table.

    ``answering`` means ``service/hello`` answers. ``starting`` means a process holds the lock file
    but gives no answer yet. ``gone`` means no process holds the lock. A service keeps the lock for
    its whole life. The process that starts it passes the lock on before it returns. So a service
    that stopped at its start shows as ``gone`` at once.
    """
    if client.hello(paths) is not None:
        return "answering"
    return "gone" if client._lock_is_free(paths.lock) else "starting"


def service_absence_message(
    *,
    waited: float,
    state: str,
    failed_marker: bool,
    processes: Sequence[str],
    cpu_seconds: float | None,
    load: tuple[float, float, float],
    log_tail: str,
) -> str:
    """The text of the failure when a hook-started service gives no answer.

    It names the state, the failure marker, the matching processes, CPU time, load and the log.
    """
    cpu = "unknown" if cpu_seconds is None else f"{cpu_seconds:.2f} s"
    marker = "present" if failed_marker else "absent"
    listed = " | ".join(processes) or "none"
    return (
        f"the service is {state} after {waited:.1f} s: failure marker {marker}, CPU time {cpu}, "
        f"load average {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}, processes {listed}, "
        f"service log: {log_tail or 'empty'}"
    )


def _lock_holder(lock_path: str) -> int | None:
    """The pid that the service wrote into its lock file, or None."""
    try:
        return int(Path(lock_path).read_text().strip())
    except (OSError, ValueError):
        return None


def absence_processes(
    table: Sequence[tuple[int, str, str]], marks: set[str], limit: int = 10
) -> list[str]:
    """Process lines for the failure text, at most *limit*. Lines that match *marks* come first,
    so other services never push the matching line out."""
    ours = [
        f"{pid} {state} {command[:160]}"
        for pid, state, command in table
        if any(m in command for m in marks)
    ]
    others = [
        f"{pid} {state} {command[:160]}"
        for pid, state, command in table
        if _MODULE in command and not any(m in command for m in marks)
    ]
    return (ours + others)[:limit]


def describe_service_absence(
    paths: client.ServicePaths, data_dir: Path, state: str, waited: float
) -> str:
    """Read the files and the process table of *data_dir* and build the failure text."""
    marks = {str(data_dir), os.path.realpath(data_dir)}
    holder = _lock_holder(paths.lock)
    log_tail = ""
    with contextlib.suppress(OSError):
        log_tail = Path(paths.log).read_text(errors="replace")[-2000:]
    return service_absence_message(
        waited=waited,
        state=state,
        failed_marker=os.path.exists(paths.failed),
        processes=absence_processes(process_table(), marks),
        cpu_seconds=None if holder is None else process_cpu_seconds(holder),
        load=os.getloadavg(),
        log_tail=log_tail,
    )


def start_service(
    data_dir: Path,
    *,
    minutes: float | str = 30,
    wait: bool = True,
    arguments: tuple[str, ...] = (),
    env: Mapping[str, str] | None = None,
) -> Running:
    """Start ``python -m memtrunk_memory.local_service`` for *data_dir* and, with *wait*, return
    when it answers ``service/hello``."""
    full_env = dict(env) if env is not None else service_env(minutes)
    log = data_dir.parent / f"{data_dir.name}.out"
    with log.open("ab") as sink:
        process = subprocess.Popen(
            [sys.executable, "-P", "-m", _MODULE, "--data-dir", str(data_dir), "--user-id", USER]
            + list(arguments),
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=sink,
            env=full_env,
            start_new_session=True,
        )
    running = Running(process, data_dir, full_env, client.ServicePaths.of(data_dir), log)
    started = time.monotonic()
    if wait and not wait_for(
        lambda: running.hello() is not None or process.poll() is not None, START_WAIT_SEC
    ):
        message = start_failure_message(
            process,
            time.monotonic() - started,
            process_cpu_seconds(process.pid),
            os.getloadavg(),
            log.read_text()[-2000:],
        )
        process.kill()
        raise AssertionError(message)
    if wait and process.poll() is not None:
        raise AssertionError(f"the service exited at start: {log.read_text()[-2000:]}")
    return running


def tool_message(
    running: Running,
    name: str,
    arguments: dict[str, Any],
    *,
    budget: float | None = TOOL_BUDGET_SEC,
) -> dict[str, Any]:
    envelope: dict[str, Any] = {
        "proto": wire.PROTOCOL,
        "fp": running.fingerprint,
        "dir": wire.data_dir_id(running.paths.real_dir),
    }
    if budget is not None:
        envelope["budget"] = budget
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
        wire.ENVELOPE_KEY: envelope,
    }


def call_tool(running: Running, name: str, arguments: dict[str, Any], **options: Any) -> Any:
    message = tool_message(running, name, arguments, **options)
    budget = message[wire.ENVELOPE_KEY].get("budget") or 30.0
    return wire.exchange(running.paths.socket, message, timeout=budget + REPLY_WAIT_SEC)


def capture(running: Running, text: str, session: str = "s-capture") -> Any:
    turn = {"role": "user", "content": text}
    arguments = {"session_id": session, "project": "/work/proj", "turns": [turn]}
    return call_tool(running, "memory_capture_turn", arguments)


def is_enriched(data_dir: Path, text: str) -> bool:
    """True when the store of *data_dir* holds an enriched turn that contains *text*.

    The service accepts a capture before the turn is searchable. A background step enriches it
    later, and a recall waits for that step only for a short grace time. A test that needs the
    capture in its recall waits on this signal first, so the speed of the host cannot decide.
    """
    uri = f"file:{data_dir / 'memtrunk.db'}?mode=ro"
    try:
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as store:
            found = store.execute(
                "SELECT 1 FROM session_memory WHERE content LIKE ? LIMIT 1", (f"%{text}%",)
            )
            return found.fetchone() is not None
    except sqlite3.OperationalError:
        return False


def lag_first_enrichment(plugin_dir: Path, seconds: float) -> dict[str, str]:
    """The environment of a service whose first background enrichment starts *seconds* late.

    A ``sitecustomize`` module in *plugin_dir* wraps the enrichment step in the service process.
    The service code stays as it is. The module comes before ``service_plugin`` on ``PYTHONPATH``
    and so it replaces the shared ``sitecustomize``. It imports ``service_time_limits`` itself, so
    the lagged service has the same 30 second limits as every other test service.
    """
    plugin_dir.mkdir()
    (plugin_dir / "sitecustomize.py").write_text(
        textwrap.dedent(
            f"""
            import asyncio

            import service_time_limits  # noqa: F401
            from memtrunk_memory import hooks_cli

            _real = hooks_cli._enrich_captured
            _late = [True]


            async def _enrich_captured():
                if _late:
                    _late.clear()
                    await asyncio.sleep({seconds})
                await _real()


            hooks_cli._enrich_captured = _enrich_captured
            """
        ).lstrip()
    )
    env = service_env()
    return env | {"PYTHONPATH": os.pathsep.join([str(plugin_dir), env["PYTHONPATH"]])}


def recall(running: Running, query: str, session: str = "s-recall") -> str:
    reply = call_tool(
        running,
        "memory_recall",
        {"query": query, "project": "/work/proj", "session_id": session},
    )
    return str((reply["result"].get("structuredContent") or {}).get("formatted") or "")


@pytest.fixture
def data_dir() -> Iterator[Path]:
    yield from _directory()


@pytest.fixture(scope="module")
def rejection_dir() -> Iterator[Path]:
    yield from _directory()


@pytest.fixture(scope="module")
def rejection_service(rejection_dir: Path) -> Iterator[Running]:
    """Only requests that cannot reach a tool can share a process."""
    # This fixture starts before the fixtures of each test, so it patches the client itself.
    with pytest.MonkeyPatch.context() as patch:
        patient_client(patch)
        running = start_service(rejection_dir)
    yield running
    running.stop()


@pytest.fixture
def rejected(rejection_service: Running) -> Iterator[Running]:
    yield rejection_service
    status = client.status(rejection_service.paths)
    assert status is not None
    assert rejection_service.process is not None
    assert status["pid"] == rejection_service.process.pid
    assert status["requests"] == status["inFlight"] == 0


def _directory() -> Iterator[Path]:
    """A data directory with a short path, so the socket lives in it. The finalizer kills every
    service of the directory and removes it."""
    directory = tempfile.mkdtemp(prefix="mt", dir="/tmp")  # noqa: S108 - a short path on purpose
    path = Path(os.path.realpath(directory)) / "data"
    path.mkdir()
    _DIRECTORIES.append(str(path))
    yield path
    kill_services(str(path))
    for leftover in Path(wire.fallback_socket_dir(os.getuid())).glob(
        f"{wire.data_dir_id(str(path))}-*"
    ):
        leftover.unlink(missing_ok=True)
    shutil.rmtree(path.parent, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def _no_service_outlives_the_session() -> Iterator[None]:
    yield
    leftovers = services_of(*_DIRECTORIES) if _DIRECTORIES else []
    for pid in leftovers:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    assert not leftovers, f"service processes outlived the session: {leftovers}"
