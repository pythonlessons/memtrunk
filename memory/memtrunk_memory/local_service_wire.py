"""What the warm local service and its clients agree on: file names, socket path, handshake
fingerprint, frame format and the check of the peer user.

The standard library only. The thin hook launcher of the ``memtrunk`` console script repeats the
constants and the path rules, because it must not import this package: the package ``__init__``
alone costs about 58 ms. ``tests/test_local_service_launcher.py`` compares both copies.

The service speaks one JSON object on one line in each direction, and it closes the connection after
the reply. A tool call is a JSON-RPC ``tools/call`` message plus a ``memtrunk`` envelope with the
protocol number, the configuration fingerprint, the data directory id and the time budget.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import struct
import time
from collections.abc import Mapping
from typing import Any, Final

PROTOCOL: Final = 1
SERVICE_DIR_NAME: Final = "service"
ENVELOPE_KEY: Final = "memtrunk"
MAX_REQUEST_BYTES: Final = 1 << 20
MAX_REPLY_BYTES: Final = 4 << 20
MAX_SOCKET_PATH_BYTES: Final = 100
FALLBACK_SOCKET_ROOT: Final = "/tmp"
MAX_CONNECTIONS: Final = 8
READ_TIMEOUT_SEC: Final = 5.0
MAX_BUDGET_SEC: Final = 60.0
HOOK_TOOLS: Final = ("memory_recall", "memory_capture_turn", "memory_consolidate")
SERVICE_METHODS: Final = ("service/hello", "service/status", "service/shutdown")

ERROR_PROTOCOL: Final = -32001
ERROR_CONFIGURATION: Final = -32002
ERROR_WRONG_DATA_DIR: Final = -32003
ERROR_BUSY: Final = -32004

_FINGERPRINT_PREFIXES: Final = ("MEMORY_", "MEMTRUNK_", "DATABASE_", "DB_", "HF_", "OMP_")
_FINGERPRINT_SKIPPED: Final = frozenset(
    {"MEMTRUNK_CONFIG_DIR", "MEMTRUNK_USER_ID", "MEMORY_LOCAL_SERVICE_IDLE_MINUTES"}
)
_SECRET_MARKS: Final = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
_DATABASE_NAMES: Final = (
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "DATABASE_URL",
    "DATABASE_DIRECT_URL",
)


class ServiceError(Exception):
    """A request to the service that got no usable reply. The message is safe to print."""


def is_secret_name(name: str) -> bool:
    """True for an environment variable that may hold a secret. The service never gets one."""
    upper = name.upper()
    return any(mark in upper for mark in _SECRET_MARKS)


def own_database_configured(environ: Mapping[str, str]) -> bool:
    """True when the environment names a database. The service serves the SQLite file of the
    data directory only."""
    return any(environ.get(name) or environ.get(name.lower()) for name in _DATABASE_NAMES)


def real_data_dir(data_dir: str | os.PathLike[str]) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(data_dir)))


def data_dir_id(real_dir: str) -> str:
    return hashlib.sha256(real_dir.encode()).hexdigest()[:16]


def service_dir(real_dir: str) -> str:
    return os.path.join(real_dir, SERVICE_DIR_NAME)


def fallback_socket_dir(uid: int) -> str:
    return f"{FALLBACK_SOCKET_ROOT}/memtrunk-{uid}"


def socket_path(real_dir: str, version: str, uid: int) -> str:
    """The socket of one data directory and one package version. A path over
    ``MAX_SOCKET_PATH_BYTES`` bytes would not fit in ``sockaddr_un``, so it moves to a hashed name
    in a per-user directory."""
    path = os.path.join(service_dir(real_dir), f"v{version}.sock")
    if len(path.encode()) <= MAX_SOCKET_PATH_BYTES:
        return path
    return f"{fallback_socket_dir(uid)}/{data_dir_id(real_dir)}-v{version}.sock"


def lock_path(real_dir: str, version: str) -> str:
    return os.path.join(service_dir(real_dir), f"v{version}.lock")


def failed_path(real_dir: str, version: str) -> str:
    return os.path.join(service_dir(real_dir), f"v{version}.failed")


def log_path(real_dir: str) -> str:
    return os.path.join(service_dir(real_dir), "service.log")


def fingerprint(version: str, real_dir: str, user_id: str, environ: Mapping[str, str]) -> str:
    """A SHA-256 of what decides the answers of the engine: the version, the data directory, the
    user and the settings in the environment. Secret-like names and blank values stay out, so it
    holds no secret. The idle minutes stay out too, so a changed timer never replaces a service.
    The prefixes leave out ``ORT_``, because the local embedder sets ``ORT_DISABLE_TELEMETRY`` in
    its own process when it loads."""
    pairs = sorted(
        (upper, value)
        for name, value in environ.items()
        if value
        and (upper := name.upper()).startswith(_FINGERPRINT_PREFIXES)
        and upper not in _FINGERPRINT_SKIPPED
        and not is_secret_name(upper)
    )
    return hashlib.sha256(json.dumps([version, real_dir, user_id, pairs]).encode()).hexdigest()


def encode(message: Any) -> bytes:
    return json.dumps(message, separators=(",", ":")).encode() + b"\n"


def peer_uid(connection: socket.socket) -> int | None:
    """The user id of the process at the other end of a Unix socket, or None when this platform
    gives no peer credentials. SO_PEERCRED serves Linux and LOCAL_PEERCRED serves macOS. Without
    either, the 0700 directory and the 0600 socket are the only guard."""
    try:
        if (option := getattr(socket, "SO_PEERCRED", None)) is not None:
            return struct.unpack("=iII", connection.getsockopt(socket.SOL_SOCKET, option, 12))[1]
        if (option := getattr(socket, "LOCAL_PEERCRED", None)) is not None:
            return struct.unpack_from("=II", connection.getsockopt(0, option, 76))[1]
    except (OSError, struct.error):
        return None
    return None


def ensure_private_directory(path: str, uid: int) -> bool:
    """Create *path* with mode 0700 if it is missing, and tighten an open mode. Returns False for
    anything that is no real directory of user *uid*. The directory is opened without following a
    link, and the mode changes on that open descriptor, so a link planted at *path* never changes
    the mode of its target."""
    with contextlib.suppress(FileExistsError):
        os.mkdir(path, 0o700)
    try:
        before = os.lstat(path)
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        info = os.fstat(descriptor)
        if (info.st_ino, info.st_dev) != (before.st_ino, before.st_dev) or info.st_uid != uid:
            return False
        if info.st_mode & 0o077:
            os.fchmod(descriptor, 0o700)
        return True
    finally:
        os.close(descriptor)


def exchange(path: str, message: Any, *, timeout: float) -> Any:
    """Send one request to the service socket at *path* and return the decoded reply.

    The timeout covers the connect, the send and the whole reply. Any failure raises
    ``ServiceError`` with a short reason."""
    deadline = time.monotonic() + timeout
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(timeout)
            connection.connect(path)
            connection.sendall(encode(message))
            reply = bytearray()
            while not reply.endswith(b"\n"):
                if (remaining := deadline - time.monotonic()) <= 0:
                    raise TimeoutError
                connection.settimeout(remaining)
                if not (chunk := connection.recv(1 << 16)):
                    raise ServiceError("the service closed the connection")
                reply += chunk
                if len(reply) > MAX_REPLY_BYTES:
                    raise ServiceError("the reply is too large")
    except TimeoutError as exc:
        raise ServiceError("timeout") from exc
    except OSError as exc:
        raise ServiceError(type(exc).__name__) from exc
    try:
        return json.loads(reply)
    except Exception as exc:  # ValueError, and RecursionError for a deeply nested reply
        raise ServiceError("the reply is not JSON") from exc
