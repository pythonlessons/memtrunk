"""The ``memtrunk`` console script. A hook call goes to the warm local service when one runs, and
every other call goes to the full command line of ``memtrunk_memory``.

This module imports the standard library only. ``memtrunk_memory.__main__`` takes about 450 ms to
import, and the ``memtrunk_memory`` package ``__init__`` alone takes about 58 ms, so the hook path
must reach the socket without importing the package. For that reason the module repeats the
constants, the path rules and the event parsing of ``memtrunk_memory.local_service_wire`` and
``memtrunk_memory.hooks_cli``. ``tests/test_local_service_launcher.py`` compares both copies.

A call that the service cannot answer runs in the full command line as it runs without the service.
The launcher never creates a file. Only the full command line starts the service.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import socket
import stat
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import Any, NoReturn

PROTOCOL = 1
SERVICE_DIR_NAME = "service"
ENVELOPE_KEY = "memtrunk"
MAX_REPLY_BYTES = 4 << 20
MAX_SOCKET_PATH_BYTES = 100
FALLBACK_SOCKET_ROOT = "/tmp"
DEFAULT_IDLE_MINUTES = 30.0
ERROR_INVALID_PARAMS = -32602
FINGERPRINT_PREFIXES = ("MEMORY_", "MEMTRUNK_", "DATABASE_", "DB_", "HF_", "OMP_")
FINGERPRINT_SKIPPED = frozenset(
    {"MEMTRUNK_CONFIG_DIR", "MEMTRUNK_USER_ID", "MEMORY_LOCAL_SERVICE_IDLE_MINUTES"}
)
SECRET_MARKS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
DATABASE_NAMES = (
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "DATABASE_URL",
    "DATABASE_DIRECT_URL",
)

DEFAULT_USER = "local-user"
HOOKS = ("recall", "capture-turn", "consolidate")
RECALL_BUDGET_SEC = 3.0
MAX_TURN_BYTES = 60_000
USER_KEYS = ("prompt", "user_prompt", "input-messages", "input_messages")
ASSISTANT_KEYS = (
    "response",
    "prompt_response",
    "last_assistant_message",
    "last-assistant-message",
)
SESSION_KEYS = ("session_id", "conversation_id", "thread-id", "thread_id")

# The longest wait for the service. A recall must not hold the prompt longer than its budget
# allows, and the in-process path needs the rest of that budget.
_WAIT_SEC = {"recall": 1.0, "capture-turn": 1.0, "consolidate": 1.0}
_VALUE_FLAGS = {
    "--data-dir": "data_dir",
    "--user-id": "user_id",
    "--url": "url",
    "--key": "key",
    "--session-id": "session_id",
    "--project": "project",
    "--role": "role",
    "--content": "content",
    "--query": "query",
    "--transcript-path": "transcript_path",
    "--time-limit": "time_limit",
}
_BOOLEAN_FLAGS = {"--wait": "wait", "--raw": "raw"}
_MIN_FALLBACK_SEC = 0.25


def is_secret_name(name: str) -> bool:
    upper = name.upper()
    return any(mark in upper for mark in SECRET_MARKS)


def own_database_configured(environ: Any) -> bool:
    return any(environ.get(name) or environ.get(name.lower()) for name in DATABASE_NAMES)


def real_data_dir(data_dir: str) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(data_dir)))


def data_dir_id(real_dir: str) -> str:
    return hashlib.sha256(real_dir.encode()).hexdigest()[:16]


def socket_path(real_dir: str, version: str, uid: int) -> str:
    path = os.path.join(real_dir, SERVICE_DIR_NAME, f"v{version}.sock")
    if len(path.encode()) <= MAX_SOCKET_PATH_BYTES:
        return path
    return f"{FALLBACK_SOCKET_ROOT}/memtrunk-{uid}/{data_dir_id(real_dir)}-v{version}.sock"


def fingerprint(version: str, real_dir: str, user_id: str, environ: Any) -> str:
    pairs = sorted(
        (upper, value)
        for name, value in environ.items()
        if value
        and (upper := name.upper()).startswith(FINGERPRINT_PREFIXES)
        and upper not in FINGERPRINT_SKIPPED
        and not is_secret_name(upper)
    )
    return hashlib.sha256(json.dumps([version, real_dir, user_id, pairs]).encode()).hexdigest()


def package_version() -> str | None:
    """The version of ``memtrunk_memory``, read from its ``__init__.py`` without importing it."""
    try:
        spec = importlib.util.find_spec("memtrunk_memory")
        if spec is None or not spec.origin:
            return None
        with open(spec.origin, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("__version__ = "):
                    return line.partition('"')[2].partition('"')[0] or None
    except (ImportError, OSError, ValueError):
        return None
    return None


def _text(value: Any) -> str:
    if isinstance(value, list):
        value = next((item for item in reversed(value) if isinstance(item, str) and item), "")
    return value.strip() if isinstance(value, str) else ""


def _field(data: dict[str, Any], keys: tuple[str, ...]) -> str:
    return next((text for key in keys if (text := _text(data.get(key)))), "")


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _session_id(opts: dict[str, Any], data: dict[str, Any], project: str) -> str:
    if session_id := opts.get("session_id") or _field(data, SESSION_KEYS):
        return session_id
    day = time.strftime("%Y-%m-%d", time.gmtime())
    return f"hook-{hashlib.sha256(f'{project}|{day}'.encode()).hexdigest()[:16]}"


_WORKTREE_DIR = "/.claude/worktrees/"
_WORKTREE_SIBLING_RE = re.compile(r"-wt-[^/]+$")
_WORKFLOW_RUN_RE = re.compile(r"^wf_(?=[0-9a-z-]*\d)[0-9a-z-]{6,}$", re.IGNORECASE)
_TEMP_ROOT_RE = re.compile(r"^(?:/private)?/tmp(?:/|$)|^(?:/private)?/var/folders(?:/|$)")
_IMPLAUSIBLE_CHARS_RE = re.compile(r"""[\s"'`$(){}<>|*\\]""")
_CLAUDE_INTERNAL_RE = re.compile(r"(?:^|/)\.claude/projects(?:/|$)")
_SHALLOW_ROOT_RE = re.compile(r"^~/?$|^/$|^/(?:Users|home)(?:/[^/]+)?/?$|^/root/?$")
_GIT_ID_RE = re.compile(r"^git:[a-z0-9._/-]+$")


def _plausible_workspace_path(path: str) -> bool:
    if path.startswith("git:"):
        return bool(_GIT_ID_RE.match(path)) and "/" in path[4:]
    if not (path.startswith("/") or path.startswith("~")):
        return False
    if _SHALLOW_ROOT_RE.match(path):
        return False
    if _IMPLAUSIBLE_CHARS_RE.search(path):
        return False
    return not _CLAUDE_INTERNAL_RE.search(path)


def _canonical_project(path: str | None) -> str | None:
    """The repository root of a worktree path. A copy of ``memtrunk_memory.shared.project_paths``:
    this module must not import the package, and ``tests/test_hook_project_fold.py`` compares both."""
    if not path:
        return None
    p = path
    if (wt_idx := p.find(_WORKTREE_DIR)) > 0:
        p = p[:wt_idx]
    segments = p.split("/")
    wf_idx = next((i for i, seg in enumerate(segments) if _WORKFLOW_RUN_RE.match(seg)), -1)
    if wf_idx != -1:
        root = "/".join(segments[:wf_idx])
        if not root or _TEMP_ROOT_RE.search(root):
            return None
        p = root
    if _TEMP_ROOT_RE.search(p):
        return None
    p = _WORKTREE_SIBLING_RE.sub("", p)
    return p if _plausible_workspace_path(p) else None


def _project(opts: dict[str, Any], data: dict[str, Any]) -> str:
    roots = data.get("workspace_roots")
    root = roots[0] if isinstance(roots, list) and roots and isinstance(roots[0], str) else ""
    project = opts.get("project") or _text(data.get("cwd")) or root or os.getcwd()
    return _canonical_project(project) or project


def _transcript_turn(entry: Any) -> dict[str, str] | None:
    if not isinstance(entry, dict) or entry.get("isSidechain") or entry.get("isMeta"):
        return None
    message = entry["message"] if isinstance(entry.get("message"), dict) else entry
    if (role := message.get("role") or entry.get("type")) not in ("user", "assistant"):
        return None
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    if not (text := _text(content)):
        return None
    turn = {"role": role, "content": text}
    for key, source in (("turn_id", "uuid"), ("ts", "timestamp")):
        if isinstance(value := entry.get(source), str) and value:
            turn[key] = value
    return turn


def _latest_exchange(transcript_path: str) -> list[dict[str, str]]:
    try:
        with open(os.path.expanduser(transcript_path), encoding="utf-8") as handle:
            turns = [turn for line in handle if (turn := _transcript_turn(_loads(line)))]
    except OSError:
        return []
    if (last_user := max((i for i, t in enumerate(turns) if t["role"] == "user"), default=-1)) < 0:
        return turns[-1:]
    reply = next((t for t in reversed(turns[last_user:]) if t["role"] == "assistant"), None)
    return [turns[last_user], *([reply] if reply else [])]


def _bounded(text: str) -> str:
    return text.encode()[:MAX_TURN_BYTES].decode(errors="ignore")


def _stamped(turns: list[dict[str, str]]) -> list[dict[str, str]]:
    now = datetime.now(UTC)
    return [
        {**turn, "content": _bounded(turn["content"])}
        | ({} if "ts" in turn else {"ts": (now + timedelta(milliseconds=i)).isoformat()})
        for i, turn in enumerate(turns)
    ]


def _turns(opts: dict[str, Any], data: dict[str, Any]) -> list[dict[str, str]]:
    if opts.get("content"):
        return _stamped([{"role": opts.get("role", "user"), "content": opts["content"]}])
    user, assistant = _field(data, USER_KEYS), _field(data, ASSISTANT_KEYS)
    turn_id = _field(data, ("turn-id", "turn_id"))
    found: list[dict[str, str]] = []
    if user:
        found.append(
            {"role": "user", "content": user} | ({"turn_id": f"{turn_id}:u"} if turn_id else {})
        )
    elif path := opts.get("transcript_path") or _field(data, ("transcript_path",)):
        found = _latest_exchange(path)
    if assistant and not any(turn["role"] == "assistant" for turn in found):
        found.append(
            {"role": "assistant", "content": assistant}
            | ({"turn_id": f"{turn_id}:a"} if turn_id else {})
        )
    return _stamped(found)


def _context_output(data: dict[str, Any], context: str) -> str:
    event = _text(data.get("hook_event_name")) or "UserPromptSubmit"
    return json.dumps(
        {
            "hookSpecificOutput": {"hookEventName": event, "additionalContext": context},
            "additionalContext": context,
        }
    )


def _parse(argv: list[str]) -> dict[str, Any] | None:
    """The options of a hook call, or None for any token that this parser does not know. The full
    command line then parses it, so every error message stays the one that users know."""
    if len(argv) < 2 or argv[0] != "hook" or argv[1] not in HOOKS:
        return None
    opts: dict[str, Any] = {"hook": argv[1]}
    tokens, index = argv[2:], 0
    while index < len(tokens):
        name, equals, inline = tokens[index].partition("=")
        if tokens[index].startswith("--") and name in _VALUE_FLAGS:
            if equals:
                value = inline
            elif index + 1 < len(tokens):
                index += 1
                value = tokens[index]
            else:
                return None
            if value.startswith("-") and value != "-":
                return None
            opts[_VALUE_FLAGS[name]] = value
        elif tokens[index] in _BOOLEAN_FLAGS:
            opts[_BOOLEAN_FLAGS[tokens[index]]] = True
        elif tokens[index].startswith("-") or "payload" in opts:
            return None
        else:
            opts["payload"] = tokens[index]
        index += 1
    if opts.get("role", "user") not in ("user", "assistant"):
        return None
    if "time_limit" in opts:
        try:
            opts["time_limit"] = float(opts["time_limit"])
        except ValueError:
            return None
        if not opts["time_limit"] > 0:
            return None
    return opts


def _env(name: str) -> str:
    return os.environ.get(name) or os.environ.get(name.lower()) or ""


def _enabled(opts: dict[str, Any]) -> bool:
    """False for every call that must run in process: another platform, a switch that is off, a
    remote service, a database that is no local SQLite file, and a consolidation that needs a key
    (the service holds none)."""
    if sys.platform == "win32" or opts.get("url") or _env("MEMTRUNK_MEMORY_URL"):
        return False
    if own_database_configured(os.environ):
        return False
    try:
        if not (float(_env("MEMORY_LOCAL_SERVICE_IDLE_MINUTES") or DEFAULT_IDLE_MINUTES)) > 0:
            return False
    except ValueError:
        return False
    if opts["hook"] == "consolidate":
        return not (
            opts.get("wait")
            or "time_limit" in opts
            or any(
                value and name.upper().startswith("MEMORY_SUMMARIZER_")
                for name, value in os.environ.items()
            )
        )
    return True


def _trusted(path: str, uid: int) -> bool:
    """True for a socket of this user in a private directory of this user."""
    try:
        info = os.lstat(path)
        directory = os.lstat(os.path.dirname(path))
    except OSError:
        return False
    return (
        stat.S_ISSOCK(info.st_mode)
        and info.st_uid == uid
        and stat.S_ISDIR(directory.st_mode)
        and directory.st_uid == uid
        and not directory.st_mode & 0o077
    )


class _Unanswered(Exception):
    """The service gave no usable answer. *reason* is None when the service is simply not there."""

    def __init__(self, reason: str | None) -> None:
        super().__init__(reason)
        self.reason = reason


def _exchange(path: str, message: dict[str, Any], timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(timeout)
            connection.connect(path)
            connection.sendall(json.dumps(message, separators=(",", ":")).encode() + b"\n")
            reply = bytearray()
            while not reply.endswith(b"\n"):
                if (remaining := deadline - time.monotonic()) <= 0:
                    raise TimeoutError
                connection.settimeout(remaining)
                if not (chunk := connection.recv(1 << 16)):
                    raise _Unanswered("the service closed the connection")
                reply += chunk
                if len(reply) > MAX_REPLY_BYTES:
                    raise _Unanswered("the reply is too large")
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        raise _Unanswered(None) from exc
    except TimeoutError as exc:
        raise _Unanswered("timeout") from exc
    except OSError as exc:
        raise _Unanswered(type(exc).__name__) from exc
    try:
        parsed = json.loads(reply)
    except Exception as exc:  # ValueError, and RecursionError for a deeply nested reply
        raise _Unanswered("the reply is not JSON") from exc
    if not isinstance(parsed, dict):
        raise _Unanswered("the reply is not an object")
    return parsed


def _call(opts: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The tool name and arguments of the hook call, or None when there is nothing to send."""
    project = _project(opts, data)
    session_id = _session_id(opts, data, project)
    match opts["hook"]:
        case "recall":
            if not (query := opts.get("query") or _field(data, USER_KEYS)):
                return None
            return "memory_recall", {"query": query, "project": project, "session_id": session_id}
        case "capture-turn":
            if not (turns := _turns(opts, data)):
                return None
            return "memory_capture_turn", {
                "session_id": session_id,
                "project": project,
                "turns": turns,
            }
        case _:
            return "memory_consolidate", {
                "session_id": session_id,
                "project": project,
                "wait": False,
            }


def _budget(opts: dict[str, Any]) -> float | None:
    """The time that the in-process hook has: the same rule as ``_run_hook_within_budget``."""
    if "time_limit" in opts:
        return float(opts["time_limit"])
    if opts.get("wait") or opts["hook"] != "recall":
        return None
    return RECALL_BUDGET_SEC


def _note(hook: str, reason: str) -> None:
    print(
        f"memtrunk hook {hook}: the warm service did not answer ({reason}), running without it",
        file=sys.stderr,
    )


def serve_hook(argv: list[str]) -> int | None:
    """Answer a hook call from the warm service. Returns the exit code, or None when the call must
    run in the full command line. In that case *argv* may now carry a shorter ``--time-limit``,
    and ``sys.stdin`` holds the event again."""
    started = time.monotonic()
    if (opts := _parse(argv)) is None or not _enabled(opts):
        return None
    if not (version := package_version()):
        return None
    if not (data_dir := opts.get("data_dir") or _env("MEMTRUNK_CONFIG_DIR")):
        data_dir = os.path.join(os.getcwd(), "data")
    real_dir, uid = real_data_dir(data_dir), os.getuid()
    path = socket_path(real_dir, version, uid)
    if not _trusted(path, uid):
        return None
    hook = opts["hook"]
    try:
        text = opts.get("payload") or ("" if sys.stdin.isatty() else sys.stdin.read())
    except Exception as exc:  # noqa: BLE001 - the same one line as the in-process path
        print(f"memtrunk hook {opts['hook']}: {type(exc).__name__}", file=sys.stderr)
        return 0
    if not opts.get("payload"):
        sys.stdin = io.StringIO(text)
    data = parsed if isinstance(parsed := _loads(text), dict) else {}
    if (call := _call(opts, data)) is None:
        return 0
    budget = _budget(opts)
    wait = _WAIT_SEC[hook] if budget is None else min(_WAIT_SEC[hook], budget)
    user_id = opts.get("user_id") or _env("MEMTRUNK_USER_ID") or DEFAULT_USER
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": call[0], "arguments": call[1]},
        ENVELOPE_KEY: {
            "proto": PROTOCOL,
            "fp": fingerprint(version, real_dir, user_id, os.environ),
            "dir": data_dir_id(real_dir),
            "budget": wait,
        },
    }
    try:
        reply = _exchange(path, message, wait)
        if isinstance(error := reply.get("error"), dict):
            if error.get("code") == ERROR_INVALID_PARAMS:
                print(
                    f"memtrunk hook {hook}: _HookFailure: {error.get('message', '')}",
                    file=sys.stderr,
                )
                return 0
            raise _Unanswered(str(error.get("message", "an error")))
        if not isinstance(result := reply.get("result"), dict):
            raise _Unanswered("the reply has no result")
        if result.get("isError"):
            print(f"memtrunk hook: {result['content'][0]['text']}", file=sys.stderr)
        elif hook == "recall" and (
            context := (result.get("structuredContent") or {}).get("formatted")
        ):
            print(context if opts.get("raw") else _context_output(data, context))
    except _Unanswered as exc:
        if exc.reason is None:
            return None
        _note(hook, exc.reason)
        return _prepare_fallback(argv, hook, budget, started)
    except (KeyError, IndexError, TypeError, AttributeError):
        _note(hook, "the reply has an unknown shape")
        return _prepare_fallback(argv, hook, budget, started)
    return 0


def _prepare_fallback(
    argv: list[str], hook: str, budget: float | None, started: float
) -> int | None:
    """Give the in-process hook what is left of its budget, so the service never makes the hook
    slower than the hook alone. Returns an exit code when nothing is left."""
    if budget is None:
        return None
    remaining = budget - (time.monotonic() - started)
    if remaining < _MIN_FALLBACK_SEC:
        print(f"memtrunk hook {hook}: time limit reached", file=sys.stderr)
        return 0
    argv += ["--time-limit", f"{remaining:.3f}"]
    return None


def _exit_now(code: object) -> NoReturn:
    """End the process at once with the exit code of ``sys.exit(code)``, after both streams are
    flushed. Python spends about 170 ms on the interpreter finalization of a hook, and a hook has
    nothing left to finalize: the command has closed the database engine before it returns."""
    if isinstance(code, str):
        print(code, file=sys.stderr)
        code = 1
    status = 0 if code is None else code if isinstance(code, int) else 1
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(status)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if (code := serve_hook(argv)) is not None:
        sys.exit(code)
    # The full command line costs about 450 ms to import, so only a call that needs it imports it.
    from memtrunk_memory.__main__ import main as full_main  # noqa: PLC0415

    if argv[:1] != ["hook"]:
        full_main(argv)
        return
    try:
        full_main(argv)
    except SystemExit as raised:
        _exit_now(raised.code)
    _exit_now(0)
