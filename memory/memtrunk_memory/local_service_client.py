"""The side of the warm local service that runs inside the full CLI: start the service in the
background, ask it for its status, and stop it. The thin hook launcher of the ``memtrunk`` console
script does the hot path of a hook call on its own, without this package.

Every function here is best effort. A failure never reaches the host coding CLI, and it never
leaves a hook without its in-process path.
"""

from __future__ import annotations

import contextlib
import glob
import os
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from . import __version__
from . import local_service_wire as wire

if sys.platform != "win32":
    import fcntl  # Windows has no warm service: the hooks never call the functions that lock

_SPAWN_BACKOFF_SEC: Final = 300.0
_HELLO_TIMEOUT_SEC: Final = 0.25
_ADMIN_TIMEOUT_SEC: Final = 2.0
_REPLACE_MIN_UPTIME_SEC: Final = 60.0
_REPLACE_WAIT_SEC: Final = 5.0
_STOP_WAIT_SEC: Final = 5.0
_LOADING_PID_WAIT_SEC: Final = 3.0
_LOG_LIMIT_BYTES: Final = 1 << 20


@dataclass(frozen=True, slots=True)
class ServicePaths:
    real_dir: str
    uid: int
    socket: str
    lock: str
    failed: str
    log: str

    @classmethod
    def of(cls, data_dir: str | os.PathLike[str], version: str = __version__) -> ServicePaths:
        real_dir, uid = wire.real_data_dir(data_dir), os.getuid()
        return cls(
            real_dir=real_dir,
            uid=uid,
            socket=wire.socket_path(real_dir, version, uid),
            lock=wire.lock_path(real_dir, version),
            failed=wire.failed_path(real_dir, version),
            log=wire.log_path(real_dir),
        )


def _owned_private_directory(path: str, uid: int) -> bool:
    """True for a real directory of this user that no other user can enter."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == uid and not info.st_mode & 0o077


def _trusted_socket(path: str, uid: int) -> bool:
    """True for a socket of this user in a private directory of this user."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISSOCK(info.st_mode)
        and info.st_uid == uid
        and _owned_private_directory(os.path.dirname(path), uid)
    )


def _call(path: str, method: str, *, timeout: float) -> dict[str, Any] | None:
    """The result of one ``service/*`` call to the socket at *path*, or None when no trusted service
    answers."""
    if not _trusted_socket(path, os.getuid()):
        return None
    try:
        reply = wire.exchange(path, {"jsonrpc": "2.0", "id": 1, "method": method}, timeout=timeout)
    except wire.ServiceError:
        return None
    result = reply.get("result") if isinstance(reply, dict) else None
    return result if isinstance(result, dict) else None


def hello(paths: ServicePaths) -> dict[str, Any] | None:
    return _call(paths.socket, "service/hello", timeout=_HELLO_TIMEOUT_SEC)


def status(paths: ServicePaths) -> dict[str, Any] | None:
    return _call(paths.socket, "service/status", timeout=_ADMIN_TIMEOUT_SEC)


def _older_sockets(paths: ServicePaths) -> list[str]:
    """Sockets of other package versions for the same data directory."""
    service_dir = wire.service_dir(paths.real_dir)
    own_id = wire.data_dir_id(paths.real_dir)
    found = glob.glob(os.path.join(glob.escape(service_dir), "v*.sock")) + glob.glob(
        os.path.join(glob.escape(wire.fallback_socket_dir(paths.uid)), f"{own_id}-v*.sock")
    )
    return sorted(path for path in found if path != paths.socket)


def _ask_to_leave(path: str) -> None:
    with contextlib.suppress(Exception):
        _call(path, "service/shutdown", timeout=_HELLO_TIMEOUT_SEC)


def _lock_is_free(lock_path: str) -> bool:
    """True when no process holds the lock file."""
    try:
        descriptor = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW)
    except FileNotFoundError:
        return True
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(descriptor)


def _spawn_environment(environ: Mapping[str, str], real_dir: str) -> dict[str, str]:
    """The environment of the service: that of the hook without any secret-like variable. The
    service needs no key, and a consolidation that needs one runs in the hook process."""
    return {name: value for name, value in environ.items() if not wire.is_secret_name(name)} | {
        "MEMTRUNK_CONFIG_DIR": real_dir,
        "PYTHONUNBUFFERED": "1",
    }


def _open_log(path: str) -> int:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    if os.fstat(descriptor).st_size > _LOG_LIMIT_BYTES:
        os.ftruncate(descriptor, 0)
    return descriptor


def _prepare_directories(paths: ServicePaths) -> bool:
    return all(
        wire.ensure_private_directory(directory, paths.uid)
        for directory in {os.path.dirname(paths.socket), wire.service_dir(paths.real_dir)}
    )


def _recently_failed(path: str) -> bool:
    try:
        return time.time() - os.stat(path).st_mtime < _SPAWN_BACKOFF_SEC
    except OSError:
        return False


def start_in_background(
    data_dir: str | os.PathLike[str], user_id: str, environ: Mapping[str, str] | None = None
) -> bool:
    """Start the service for *data_dir* unless one runs or starts. Returns True when this call
    started one. It never raises and it never waits for the service.

    The exclusive lock on the lock file is the start mutex: of two hooks that call this at once, one
    wins the lock and starts the service, and the service keeps the lock for its life. A service
    that runs with another configuration gets a request to leave, and a new one takes its place
    once it is more than a minute old, so two sessions with different settings cannot replace each
    other in a loop."""
    try:
        return _start(
            ServicePaths.of(data_dir), user_id, os.environ if environ is None else environ
        )
    except Exception:  # noqa: BLE001 - a start that fails leaves the hook to its in-process path
        return False


def _start(paths: ServicePaths, user_id: str, environ: Mapping[str, str]) -> bool:
    if not os.path.isdir(paths.real_dir) or _recently_failed(paths.failed):
        return False
    if not _prepare_directories(paths):
        return False
    lock = os.open(paths.lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return _replace_if_stale(paths, user_id, environ)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(paths.socket)
        for older in _older_sockets(paths):
            _ask_to_leave(older)
        _spawn(paths, user_id, environ, lock)
        return True
    finally:
        os.close(lock)


def _spawn(paths: ServicePaths, user_id: str, environ: Mapping[str, str], lock: int | None) -> None:
    """Run the service in a new session, with no inherited pipe. Its output goes to the log file."""
    command = [
        sys.executable,
        "-P",
        "-m",
        "memtrunk_memory.local_service",
        "--data-dir",
        paths.real_dir,
        "--user-id",
        user_id,
    ]
    command += (
        ["--lock-fd", str(lock)] if lock is not None else ["--wait-lock", str(_REPLACE_WAIT_SEC)]
    )
    log = _open_log(paths.log)
    try:
        subprocess.Popen(  # noqa: S603 - the command is this interpreter and fixed module arguments
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log,
            cwd=wire.service_dir(paths.real_dir),
            env=_spawn_environment(environ, paths.real_dir),
            pass_fds=(lock,) if lock is not None else (),
            start_new_session=True,
            close_fds=True,
        )
    finally:
        os.close(log)


def _replace_if_stale(paths: ServicePaths, user_id: str, environ: Mapping[str, str]) -> bool:
    """A service holds the lock. Replace it only when it runs with another configuration and has
    run for a while."""
    answer = hello(paths)
    expected = wire.fingerprint(__version__, paths.real_dir, user_id, environ)
    if (
        answer is None
        or answer.get("fingerprint") == expected
        or float(answer.get("uptimeSeconds") or 0) < _REPLACE_MIN_UPTIME_SEC
    ):
        return False
    _ask_to_leave(paths.socket)
    _spawn(paths, user_id, environ, None)
    return True


def describe(data_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """What ``memtrunk status`` shows about the service of *data_dir*. It reads and creates nothing."""
    paths = ServicePaths.of(data_dir)
    if (result := status(paths)) is None:
        return {"state": "not running" if _lock_is_free(paths.lock) else "starting"}
    resident = result.get("residentBytes")
    if resident is None and (pid := result.get("pid")):
        resident = _resident_bytes_of(int(pid))
    return {
        "state": "running",
        "pid": result.get("pid"),
        "version": result.get("version"),
        "uptimeSeconds": result.get("uptimeSeconds"),
        "idleLeftSeconds": result.get("idleLeftSeconds"),
        "residentBytes": resident,
    }


def _resident_bytes_of(pid: int) -> int | None:
    """The resident memory of a process that is not this one, read with ``ps`` (macOS has no
    ``/proc``). None when ``ps`` fails."""
    try:
        done = subprocess.run(  # noqa: S603 - fixed arguments and an integer
            ["ps", "-o", "rss=", "-p", str(pid)],  # noqa: S607 - ps is a system tool
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return int(done.stdout.strip()) * 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _command_of(pid: int) -> str:
    """The command line of a process, from ``/proc`` where it exists and from ``ps`` elsewhere."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            return handle.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        pass
    try:
        return subprocess.run(  # noqa: S603 - fixed arguments and an integer
            ["ps", "-o", "command=", "-p", str(pid)],  # noqa: S607 - ps is a system tool
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _pid_of_loading_service(paths: ServicePaths, seconds: float) -> int | None:
    """The pid of a service that holds the lock and has no socket yet, because it still loads its
    model. The pid comes from the lock file, and the command line of that pid must show a service
    of this data directory, so a pid that another process reuses is never signalled."""
    deadline = time.monotonic() + seconds
    while True:
        with contextlib.suppress(OSError, ValueError):
            with open(paths.lock, encoding="ascii") as handle:
                pid = int(handle.read().strip())
            command = _command_of(pid)
            is_ours = "memtrunk_memory.local_service" in command and paths.real_dir in command
            return pid if is_ours else None
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.05)


def stop(data_dir: str | os.PathLike[str]) -> str:
    """Ask every service of *data_dir*, of any version, to leave, and wait until the sockets are
    gone and the lock of this version is free. A service that still loads its model has no
    socket, and it gets SIGTERM. Returns ``stopped``, ``not running`` or ``still running``."""
    paths = ServicePaths.of(data_dir)
    asked = [
        path
        for path in (paths.socket, *_older_sockets(paths))
        if _call(path, "service/shutdown", timeout=_ADMIN_TIMEOUT_SEC) is not None
    ]
    if not asked and _lock_is_free(paths.lock):
        return "not running"
    if not asked and (pid := _pid_of_loading_service(paths, _LOADING_PID_WAIT_SEC)) is not None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + _STOP_WAIT_SEC
    while time.monotonic() < deadline:
        if not any(os.path.lexists(path) for path in asked) and _lock_is_free(paths.lock):
            return "stopped"
        time.sleep(0.05)
    return "still running"
