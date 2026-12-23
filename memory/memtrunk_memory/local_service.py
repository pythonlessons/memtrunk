"""The warm local service: one process for each user, data directory and package version that keeps
the local engine, the embedding model and the relevance gate in memory, so a hook call does not
load them again.

  python -m memtrunk_memory.local_service --data-dir D --user-id U [--lock-fd N]

Hook commands start it on demand and talk to it over a Unix socket in ``<data-dir>/service/``. The
service answers the hook tools of the local engine through the same ``mcp_server.handle_payload``
that the stdio server uses. A work request restarts the idle timer, and ``service/hello`` and
``service/status`` do not. The service exits when the timer ends, when its data directory is gone,
and on SIGTERM or ``service/shutdown``. It holds an exclusive ``flock`` on its lock file for its
whole life, and the kernel frees that lock when the process dies in any way.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import json
import logging
import os
import signal
import socket
import stat
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__, hooks_cli, mcp_server
from . import local_service_wire as wire
from .clients.embedder_client import get_embedder
from .clients.local_embedder import LocalEmbedder
from .injection.local_selection import local_selection_provider
from .shared._recall_executor import run_on_recall_executor
from .shared.selection import NoSelection
from .shared.settings import get_memory_settings

log = logging.getLogger("memtrunk_memory.local_service")

_WARM_UP_SEC = 120.0
_LOG_CAP_BYTES = 256 * 1024
_DEFAULT_WORK_SEC = 30.0
_SHUTDOWN_WAIT_SEC = 5.0
_DEFAULT_WATCHDOG_SEC = 60.0
_MAX_IDLE_CHECK_SEC = 5.0
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602


class _StartFailed(Exception):
    """The service could not become ready. The message is safe to log."""


class _ClassOnlyFormatter(logging.Formatter):
    """A log line shows the class of an exception and never its text or its traceback, because
    the text of a database error can hold the text of a request."""

    def formatException(self, ei: Any) -> str:  # noqa: N802 - the logging API name
        return ei[0].__name__


def _result(rpc_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rpc_id, "result": result}


def _resident_bytes() -> int | None:
    """The resident memory of this process, from ``/proc`` on Linux. Elsewhere the status command
    asks ``ps`` for it."""
    try:
        with open("/proc/self/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


class _Service:
    def __init__(
        self,
        *,
        real_dir: str,
        version: str,
        fingerprint: str,
        idle_seconds: float,
        send: hooks_cli.Transport,
    ) -> None:
        self.real_dir = real_dir
        self.version = version
        self.fingerprint = fingerprint
        self.data_dir_id = wire.data_dir_id(real_dir)
        self.idle_seconds = idle_seconds
        self._send = send
        self._drain = hooks_cli._BackgroundDrain(hooks_cli._enrich_after_mcp_capture)
        self._started = time.monotonic()
        self._last_activity = self._started
        self._in_flight = 0
        self._connections = 0
        self._requests = 0
        self._lock = asyncio.Lock()
        self.stop = asyncio.Event()
        self.model_loaded = False
        self.gate_loaded = False

    def _touch(self) -> None:
        self._last_activity = time.monotonic()

    def start_clock(self) -> None:
        """Count the uptime and the idle time from the moment the service is ready."""
        self._started = self._last_activity = time.monotonic()

    def idle_left(self) -> float:
        if self._in_flight:
            return self.idle_seconds
        return max(0.0, self.idle_seconds - (time.monotonic() - self._last_activity))

    def hello(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "protocol": wire.PROTOCOL,
            "pid": os.getpid(),
            "dataDirId": self.data_dir_id,
            "fingerprint": self.fingerprint,
            "uptimeSeconds": round(time.monotonic() - self._started, 3),
            "idleLeftSeconds": round(self.idle_left(), 3),
        }

    def status(self) -> dict[str, Any]:
        return self.hello() | {
            "idleMinutes": self.idle_seconds / 60,
            "requests": self._requests,
            "inFlight": self._in_flight,
            "modelLoaded": self.model_loaded,
            "gateLoaded": self.gate_loaded,
            "residentBytes": _resident_bytes(),
        }

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await self._serve_connection(reader, writer)
        except Exception as exc:  # noqa: BLE001 - one bad connection never ends the service
            log.warning("connection failed: %s", type(exc).__name__)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _serve_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        peer = wire.peer_uid(writer.get_extra_info("socket"))
        if peer is not None and peer != os.getuid():
            log.warning("a connection from another user was closed")
            return
        if self._connections >= wire.MAX_CONNECTIONS:
            reply = mcp_server.rpc_error(None, wire.ERROR_BUSY, "Too many connections")
        else:
            self._connections += 1
            try:
                reply = await self._read_and_answer(reader)
            finally:
                self._connections -= 1
        writer.write(wire.encode(reply))
        await writer.drain()

    async def _read_and_answer(self, reader: asyncio.StreamReader) -> dict[str, Any]:
        try:
            line = await asyncio.wait_for(reader.readline(), wire.READ_TIMEOUT_SEC)
        except TimeoutError:
            return mcp_server.rpc_error(None, _INVALID_REQUEST, "Read timeout")
        except (ValueError, asyncio.LimitOverrunError):
            return mcp_server.rpc_error(None, _INVALID_REQUEST, "Request too large")
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            return mcp_server.rpc_error(None, mcp_server.PARSE_ERROR, "Parse error")
        return await self._dispatch(message)

    async def _dispatch(self, message: Any) -> dict[str, Any]:
        if not (
            isinstance(message, dict)
            and message.get("jsonrpc") == "2.0"
            and isinstance(method := message.get("method"), str)
            and isinstance(rpc_id := message.get("id"), str | int)
            and not isinstance(rpc_id, bool)
        ):
            return mcp_server.rpc_error(None, _INVALID_REQUEST, "Invalid Request")
        match method:
            case "service/hello":
                return _result(rpc_id, self.hello())
            case "service/status":
                return _result(rpc_id, self.status())
            case "service/shutdown":
                self.stop.set()
                return _result(rpc_id, {"ok": True})
            case "tools/call":
                return await self._tool_call(rpc_id, message)
            case _:
                return mcp_server.rpc_error(rpc_id, _METHOD_NOT_FOUND, "Method not found")

    def _rejection(self, rpc_id: Any, message: dict[str, Any]) -> dict[str, Any] | None:
        """The error reply for a tool call that is not ours to run, or None when it may run."""
        params, envelope = message.get("params"), message.get(wire.ENVELOPE_KEY)
        if not (
            isinstance(params, dict)
            and isinstance(envelope, dict)
            and isinstance(params.get("arguments", {}), dict)
        ):
            return mcp_server.rpc_error(rpc_id, _INVALID_PARAMS, "Invalid params")
        if params.get("name") not in wire.HOOK_TOOLS:
            return mcp_server.rpc_error(rpc_id, _INVALID_PARAMS, "Tool not served here")
        if envelope.get("proto") != wire.PROTOCOL:
            return mcp_server.rpc_error(rpc_id, wire.ERROR_PROTOCOL, "Protocol mismatch")
        if envelope.get("dir") != self.data_dir_id:
            return mcp_server.rpc_error(rpc_id, wire.ERROR_WRONG_DATA_DIR, "Wrong data directory")
        if envelope.get("fp") != self.fingerprint:
            return mcp_server.rpc_error(rpc_id, wire.ERROR_CONFIGURATION, "Configuration mismatch")
        budget = envelope.get("budget")
        if budget is not None and not (
            isinstance(budget, int | float)
            and not isinstance(budget, bool)
            and 0 < budget <= wire.MAX_BUDGET_SEC
        ):
            return mcp_server.rpc_error(rpc_id, _INVALID_PARAMS, "Invalid budget")
        return None

    async def _tool_call(self, rpc_id: Any, message: dict[str, Any]) -> dict[str, Any]:
        if (rejection := self._rejection(rpc_id, message)) is not None:
            return rejection
        name = message["params"]["name"]
        budget = message[wire.ENVELOPE_KEY].get("budget") or _DEFAULT_WORK_SEC
        payload = {key: value for key, value in message.items() if key != wire.ENVELOPE_KEY}
        self._in_flight += 1
        self._touch()
        try:
            return await asyncio.wait_for(self._run(name, payload), budget)
        except TimeoutError:
            return mcp_server.rpc_error(rpc_id, mcp_server.INTERNAL_ERROR, "Time limit reached")
        finally:
            self._in_flight -= 1
            self._requests += 1
            self._touch()

    async def _run(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        """One request at a time, like the stdio server: a recall waits for the enrichment of a
        turn that an earlier capture stored, so the capture is found."""
        async with self._lock:
            if name == "memory_recall":
                await self._drain.settled(hooks_cli._RECALL_WAIT_FOR_DRAIN_SEC)
            _, reply = await self._send(payload)
            if name in hooks_cli._DRAINING_TOOLS and hooks_cli._is_accepted(reply):
                self._drain.request()
            return reply  # type: ignore[no-any-return]

    async def watch_idle(self) -> None:
        interval = min(_MAX_IDLE_CHECK_SEC, max(0.05, self.idle_seconds / 10))
        while not self.stop.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.stop.wait(), interval)
            if not self._in_flight and self.idle_left() <= 0:
                log.info("idle for %.0f s, exiting", self.idle_seconds)
                self.stop.set()

    async def watch_files(
        self, socket_file: str, bound_inode: int, lock_file: str, lock_inode: int, interval: float
    ) -> None:
        """Exit when the data directory, the socket or the lock file is gone or replaced."""
        while not self.stop.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.stop.wait(), interval)
            try:
                same_files = (
                    Path(self.real_dir).is_dir()
                    and os.stat(socket_file).st_ino == bound_inode
                    and os.stat(lock_file).st_ino == lock_inode
                )
            except OSError:
                same_files = False
            if not same_files:
                log.info("the data directory, the socket or the lock file changed, exiting")
                self.stop.set()

    async def finish(self, server: asyncio.AbstractServer) -> None:
        server.close()
        deadline = time.monotonic() + _SHUTDOWN_WAIT_SEC
        while self._connections and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await self._drain.close(hooks_cli._HOOK_BUDGET_SEC)

    async def warm(self) -> None:
        """Load the model and the relevance gate now, so the first request does not pay for them.
        A service that cannot hold a local model must not serve lexical recall for its whole
        life, so it fails instead."""
        hooks_cli._drop_uncached_model(announce=False)
        settings = get_memory_settings()
        if isinstance(embedder := get_embedder(), LocalEmbedder):
            try:
                await asyncio.wait_for(run_on_recall_executor(embedder.warm), _WARM_UP_SEC)
            except Exception as exc:  # noqa: BLE001 - any load failure means no service
                raise _StartFailed(f"the model did not load ({type(exc).__name__})") from exc
            self.model_loaded = True
        elif settings.memory_embedding_provider == "local":
            raise _StartFailed("the local model is not installed")
        if settings.memory_local_selection == "on":
            provider = await asyncio.to_thread(local_selection_provider)
            self.gate_loaded = not isinstance(provider, NoSelection)


def _take_lock(path: str, wait_seconds: float) -> int | None:
    """Open the lock file and take an exclusive lock on it without waiting. With *wait_seconds*,
    try again until then, so a service that was asked to leave can finish first. Returns the open
    descriptor, or None when another service holds the lock."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return descriptor
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(descriptor)
                return None
            time.sleep(0.05)


def _prepare_directory(path: str) -> None:
    """Create a directory for the service files with mode 0700. It must belong to this user and
    be no link, because a socket there carries the requests of this user."""
    if not wire.ensure_private_directory(path, os.getuid()):
        raise _StartFailed("the service directory is not a directory of this user")


def _bind(path: str) -> socket.socket:
    """Listen on a new socket with mode 0600. The mask makes the mode right at creation, with no
    window in which the socket is open to others."""
    with contextlib.suppress(FileNotFoundError):
        if stat.S_ISSOCK(os.lstat(path).st_mode):
            os.unlink(path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    previous = os.umask(0o177)
    try:
        listener.bind(path)
    finally:
        os.umask(previous)
    os.chmod(path, 0o600)
    listener.listen(2 * wire.MAX_CONNECTIONS)
    listener.setblocking(False)
    return listener


def _release_socket(path: str, bound_inode: int) -> None:
    """Remove the socket file, unless another service already replaced it."""
    with contextlib.suppress(OSError):
        if os.stat(path).st_ino == bound_inode:
            os.unlink(path)


async def _serve(
    *, real_dir: str, user_id: str, lock_descriptor: int, idle_seconds: float, watchdog: float
) -> None:
    uid = os.getuid()
    socket_file = wire.socket_path(real_dir, __version__, uid)
    lock_file = wire.lock_path(real_dir, __version__)
    fingerprint = wire.fingerprint(__version__, real_dir, user_id, os.environ)
    namespace = argparse.Namespace(url=None, key=None, user_id=user_id)
    async with hooks_cli._transport(namespace) as send:
        service = _Service(
            real_dir=real_dir,
            version=__version__,
            fingerprint=fingerprint,
            idle_seconds=idle_seconds,
            send=send,
        )
        started = time.monotonic()
        await service.warm()
        service.start_clock()
        _prepare_directory(os.path.dirname(socket_file))
        listener = _bind(socket_file)
        bound_inode = os.stat(socket_file).st_ino
        server = await asyncio.start_unix_server(
            service.handle, sock=listener, limit=wire.MAX_REQUEST_BYTES
        )
        loop = asyncio.get_running_loop()
        for signal_number in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signal_number, service.stop.set)
        watchers = [
            asyncio.create_task(service.watch_idle()),
            asyncio.create_task(
                service.watch_files(
                    socket_file,
                    bound_inode,
                    lock_file,
                    os.fstat(lock_descriptor).st_ino,
                    watchdog,
                )
            ),
        ]
        with contextlib.suppress(OSError):
            os.unlink(wire.failed_path(real_dir, __version__))
        log.info(
            "ready in %.1f s: version %s, model %s, gate %s, idle timeout %.0f s",
            time.monotonic() - started,
            __version__,
            "loaded" if service.model_loaded else "none",
            "loaded" if service.gate_loaded else "off",
            idle_seconds,
        )
        try:
            await service.stop.wait()
        finally:
            for watcher in watchers:
                watcher.cancel()
            _release_socket(socket_file, bound_inode)
            await service.finish(server)


class _CappedHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """A log handler that stops after *cap_bytes* of output and says so once. The spawner also
    truncates a log file that is over 1 MiB, so the file stays small in the long run.

    Records below WARNING use at most half of the cap. A line for each recall can then never push
    out a later warning."""

    def __init__(self, stream: Any, cap_bytes: int = _LOG_CAP_BYTES) -> None:
        super().__init__(stream)
        self._remaining = cap_bytes
        self._warning_reserve = cap_bytes // 2
        self._info_capped = False
        self._capped = False

    def emit(self, record: logging.LogRecord) -> None:
        size = len(self.format(record)) + 1
        info = record.levelno < logging.WARNING
        if info and (self._info_capped or self._remaining - self._warning_reserve < size):
            if not self._info_capped:
                self._info_capped = True
                self._note("log limit for info lines reached, later info lines are dropped")
        elif self._remaining >= size:
            self._remaining -= size
            super().emit(record)
        elif not self._capped:
            self._capped = True
            self._note("log limit reached, later lines that do not fit are dropped")

    def _note(self, text: str) -> None:
        self.stream.write(f"{text}\n")
        self.flush()


def _configure_logging() -> None:
    handler = _CappedHandler(sys.stderr)
    handler.setFormatter(_ClassOnlyFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    for name in ("", "memtrunk_memory"):
        logger = logging.getLogger(name)
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
    logging.getLogger("memtrunk_memory").propagate = False


def _mark_failed(real_dir: str) -> None:
    """Leave a marker so that hooks do not start a service again at once."""
    with contextlib.suppress(OSError):
        Path(wire.failed_path(real_dir, __version__)).touch(mode=0o600)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memtrunk_memory.local_service")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--user-id", required=True)
    parser.add_argument(
        "--lock-fd", type=int, help="the descriptor of a lock that the starting process holds"
    )
    parser.add_argument(
        "--wait-lock", type=float, default=0.0, help="seconds to wait for a service that leaves"
    )
    parser.add_argument("--watchdog-sec", type=float, default=_DEFAULT_WATCHDOG_SEC)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    real_dir = wire.real_data_dir(args.data_dir)
    _configure_logging()
    lock_descriptor = args.lock_fd
    if lock_descriptor is None:
        _prepare_directory(wire.service_dir(real_dir))
        lock_descriptor = _take_lock(wire.lock_path(real_dir, __version__), args.wait_lock)
    if lock_descriptor is None:
        log.info("another service holds the lock, exiting")
        return 0
    os.pwrite(lock_descriptor, f"{os.getpid()}\n".encode(), 0)
    os.ftruncate(lock_descriptor, len(str(os.getpid())) + 1)
    hooks_cli.use_data_dir(real_dir)
    try:
        idle_seconds = get_memory_settings().memory_local_service_idle_minutes * 60
        if idle_seconds <= 0:
            log.info("the idle timeout is 0, exiting")
            return 0
        asyncio.run(
            _serve(
                real_dir=real_dir,
                user_id=args.user_id,
                lock_descriptor=lock_descriptor,
                idle_seconds=idle_seconds,
                watchdog=args.watchdog_sec,
            )
        )
    except _StartFailed as exc:
        log.error("start failed: %s", exc)
        _mark_failed(real_dir)
        return 1
    except Exception as exc:  # noqa: BLE001 - the log names the class, and the exit code tells hooks
        log.error("stopped by %s", type(exc).__name__, exc_info=True)
        _mark_failed(real_dir)
        return 1
    return hooks_cli._leave(0)


if __name__ == "__main__":
    sys.exit(main())
