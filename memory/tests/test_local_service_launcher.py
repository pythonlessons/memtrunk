"""The thin hook launcher of the ``memtrunk`` console script: it must match the package where it
repeats the package, answer a hook call from the service, and fall back to the in-process path on
every failure. The launcher lives beside ``memory/``, so the file skips itself when ``memory/``
is lifted out alone."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

launcher = pytest.importorskip(
    "memtrunk_launcher", reason="the launcher ships beside memory/, not in it"
)

from memtrunk_memory import __main__ as cli  # noqa: E402
from memtrunk_memory import __version__, hooks_cli  # noqa: E402
from memtrunk_memory import local_service_wire as wire  # noqa: E402
from tests.local_service_support import (  # noqa: E402
    STUB_ENV,
    start_service,
)
from tests.settings_support import reset_settings_caches  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the service uses Unix sockets")
SETTING = "MEMORY_LOCAL_SERVICE_IDLE_MINUTES"


@pytest.fixture
def stub_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The environment of the hook and of the test service: the stub embedder, the service on."""
    for name, value in STUB_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(SETTING, "30")
    for name in ("MEMORY_DATABASE_URL", "MEMORY_DATABASE_DIRECT_URL", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for name in ("MEMTRUNK_MEMORY_URL", "MEMTRUNK_MEMORY_KEY", "MEMTRUNK_USER_ID"):
        monkeypatch.delenv(name, raising=False)
    reset_settings_caches()


def _event(monkeypatch: pytest.MonkeyPatch, **fields: Any) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(fields)))


PATIENT_SEC = 60.0
SILENCE_SEC = 0.05


def _set_waits(monkeypatch: pytest.MonkeyPatch, wait: float, budget: float = PATIENT_SEC) -> None:
    monkeypatch.setattr(launcher, "_WAIT_SEC", dict.fromkeys(launcher.HOOKS, wait))
    monkeypatch.setattr(launcher, "RECALL_BUDGET_SEC", budget)


@pytest.fixture
def patient_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hook waits for a healthy service as long as a loaded host needs. The product wait is one
    second. A test of the answer must not race that budget. The service reads the same value as
    its own time limit. 60 s is the largest budget that the service accepts."""
    _set_waits(monkeypatch, PATIENT_SEC)


# ─── the launcher repeats the package: both copies must agree ───────────────


def test_the_constants_match_the_wire_module() -> None:
    for name in (
        "PROTOCOL",
        "SERVICE_DIR_NAME",
        "ENVELOPE_KEY",
        "MAX_REPLY_BYTES",
        "MAX_SOCKET_PATH_BYTES",
        "FALLBACK_SOCKET_ROOT",
        "FINGERPRINT_PREFIXES",
        "FINGERPRINT_SKIPPED",
        "SECRET_MARKS",
        "DATABASE_NAMES",
    ):
        wire_name = {"FINGERPRINT_PREFIXES": "_FINGERPRINT_PREFIXES"}.get(name, name)
        wire_name = {
            "FINGERPRINT_SKIPPED": "_FINGERPRINT_SKIPPED",
            "SECRET_MARKS": "_SECRET_MARKS",
            "DATABASE_NAMES": "_DATABASE_NAMES",
        }.get(name, wire_name)
        assert getattr(launcher, name) == getattr(wire, wire_name), name
    assert launcher.ERROR_INVALID_PARAMS == -32602
    assert set(launcher._WAIT_SEC) == set(launcher.HOOKS)
    assert launcher.DEFAULT_IDLE_MINUTES == 30.0


def test_the_hook_constants_match_the_hooks_module() -> None:
    assert launcher.DEFAULT_USER == hooks_cli.DEFAULT_USER
    assert launcher.RECALL_BUDGET_SEC == hooks_cli._RECALL_BUDGET_SEC
    assert launcher.MAX_TURN_BYTES == hooks_cli.MAX_TURN_BYTES
    assert launcher.USER_KEYS == hooks_cli._USER_KEYS
    assert launcher.ASSISTANT_KEYS == hooks_cli._ASSISTANT_KEYS
    assert launcher.SESSION_KEYS == hooks_cli._SESSION_KEYS


def test_the_version_read_from_the_file_is_the_package_version() -> None:
    assert launcher.package_version() == __version__


def test_every_service_tool_name_of_the_launcher_is_in_the_allow_list() -> None:
    names = {
        "memory_recall",
        "memory_capture_turn",
        "memory_consolidate",
    }
    assert names == set(wire.HOOK_TOOLS)


@pytest.mark.parametrize("real_dir", ["/tmp/x/data", "/srv/home/.memtrunk", "/" + "d" * 120])
def test_the_socket_path_and_the_ids_match(real_dir: str) -> None:
    uid = os.getuid()
    assert launcher.socket_path(real_dir, "1.2.3", uid) == wire.socket_path(real_dir, "1.2.3", uid)
    assert launcher.data_dir_id(real_dir) == wire.data_dir_id(real_dir)
    assert launcher.real_data_dir("~/x/../y") == wire.real_data_dir("~/x/../y")


def test_the_fingerprint_and_the_secret_and_database_rules_match() -> None:
    environments = [
        {},
        {"MEMORY_LOCAL_SELECTION": "off", "PATH": "/bin"},
        {
            "MEMORY_SUMMARIZER_API_KEY": "sk",
            "HF_TOKEN": "t",
            "MEMTRUNK_X": "1",
            "OMP_NUM_THREADS": "2",
        },
        {"memory_local_selection": "on", "DB_POOL": "3", "ORT_X": "1", "MEMORY_Y": ""},
        {"MEMTRUNK_CONFIG_DIR": "/c", "MEMTRUNK_USER_ID": "u", SETTING: "5"},
    ]
    for environ in environments:
        assert launcher.fingerprint("v", "/d", "u", environ) == wire.fingerprint(
            "v", "/d", "u", environ
        )
        assert launcher.own_database_configured(environ) == wire.own_database_configured(environ)
    for name in ("MEMORY_SUMMARIZER_API_KEY", "x_token", "MY_SECRET", "PASSWORD", "HOME", "PATH"):
        assert launcher.is_secret_name(name) == wire.is_secret_name(name), name
    for url in ("MEMORY_DATABASE_URL", "database_url", "DATABASE_DIRECT_URL"):
        assert launcher.own_database_configured({url: "x"}) is True


def test_the_flags_of_the_launcher_are_the_flags_of_every_hook_command() -> None:
    hook = cli._parser()._subparsers._group_actions[0].choices["hook"]  # type: ignore[union-attr]
    commands = hook._subparsers._group_actions[0].choices
    assert set(commands) == set(launcher.HOOKS)
    ours = set(launcher._VALUE_FLAGS) | set(launcher._BOOLEAN_FLAGS)
    for name, parser in commands.items():
        real = {flag for flag in parser._option_string_actions if flag.startswith("--")}
        assert real - {"--help"} == ours, name


EVENTS: list[dict[str, Any]] = [
    {"session_id": "s1", "cwd": "/work/p", "prompt": "Add a health check"},
    {"conversation_id": "c9", "workspace_roots": ["/work/q"], "prompt": "hello"},
    {"thread-id": "t3", "input-messages": ["a", "latest message"], "cwd": " /work/r "},
    {"prompt": "  padded  ", "response": "an answer", "turn-id": "T7"},
    {"user_prompt": "x", "last_assistant_message": "y", "hook_event_name": "BeforeAgent"},
    {"prompt": "no project, no session"},
    {"cwd": 5, "workspace_roots": [3], "prompt": ["", "tail"]},
    {},
]


@pytest.mark.parametrize("data", EVENTS)
@pytest.mark.parametrize("project", [None, "/flag/project"])
def test_the_event_parsing_matches_the_hooks_module(
    data: dict[str, Any], project: str | None
) -> None:
    opts: dict[str, Any] = {"project": project} if project else {}
    namespace = cli._parser().parse_args(
        ["hook", "recall", *(["--project", project] if project else [])]
    )
    assert launcher._project(opts, data) == hooks_cli._project(namespace, data)
    resolved = hooks_cli._project(namespace, data)
    assert launcher._session_id(opts, data, resolved) == hooks_cli._session_id(
        namespace, data, resolved
    )
    assert launcher._field(data, launcher.USER_KEYS) == hooks_cli._field(data, hooks_cli._USER_KEYS)
    assert launcher._context_output(data, "ctx") == hooks_cli._context_output(data, "ctx")

    def untimed(turns: list[dict[str, str]]) -> list[dict[str, str]]:
        return [{key: value for key, value in turn.items() if key != "ts"} for turn in turns]

    assert untimed(launcher._turns(opts, data)) == untimed(hooks_cli._turns(namespace, data))


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_the_explicit_content_flags_and_the_size_bound_match(role: str) -> None:
    namespace = cli._parser().parse_args(
        ["hook", "capture-turn", "--content", "é" * 70_000, "--role", role]
    )
    opts = {"content": namespace.content, "role": role}
    ours, theirs = launcher._turns(opts, {}), hooks_cli._turns(namespace, {})
    assert [t["content"] for t in ours] == [t["content"] for t in theirs]
    assert [t["role"] for t in ours] == [t["role"] for t in theirs] == [role]
    assert all("ts" in turn for turn in ours + theirs)


def test_the_transcript_reading_matches_the_hooks_module(tmp_path: Path) -> None:
    def entry(role: str, content: Any, uuid: str, **extra: Any) -> str:
        return json.dumps(
            {"type": role, "uuid": uuid, "message": {"role": role, "content": content}} | extra
        )

    transcript = tmp_path / "t.jsonl"
    transcript.write_text(
        "\n".join(
            [
                entry("user", "first", "u1", timestamp="2026-01-01T00:00:00Z"),
                entry("assistant", [{"type": "text", "text": "one"}], "a1"),
                entry("user", [{"type": "text", "text": "second"}], "u2"),
                entry("assistant", [{"type": "tool_use", "name": "Read"}], "a2"),
                entry("assistant", [{"type": "text", "text": "side"}], "a3", isSidechain=True),
                entry("assistant", [{"type": "text", "text": "done"}], "a4", isMeta=False),
                "not json",
            ]
        )
        + "\n"
    )
    for path in (str(transcript), str(tmp_path / "missing.jsonl")):
        assert launcher._latest_exchange(path) == hooks_cli._latest_exchange(path)
    opts = {"transcript_path": str(transcript)}
    namespace = cli._parser().parse_args(
        ["hook", "capture-turn", "--transcript-path", str(transcript)]
    )
    ours = launcher._turns(opts, {})
    assert [t["content"] for t in ours] == ["second", "done"]
    assert [(t["role"], t["content"]) for t in ours] == [
        (t["role"], t["content"]) for t in hooks_cli._turns(namespace, {})
    ]


def test_the_launcher_parses_the_flags_of_a_hook_command_and_refuses_the_rest() -> None:
    parsed = launcher._parse(
        [
            "hook",
            "recall",
            "--data-dir",
            "/d",
            "--raw",
            "--time-limit=1.5",
            "--query",
            "q",
            '{"a":1}',
        ]
    )
    assert parsed == {
        "hook": "recall",
        "data_dir": "/d",
        "raw": True,
        "time_limit": 1.5,
        "query": "q",
        "payload": '{"a":1}',
    }
    for refused in (
        ["status"],
        ["hook"],
        ["hook", "install"],
        ["hook", "recall", "--sess", "x"],
        ["hook", "recall", "-h"],
        ["hook", "recall", "--query"],
        ["hook", "recall", "--query", "--raw"],
        ["hook", "recall", "--role", "robot"],
        ["hook", "recall", "--time-limit", "0"],
        ["hook", "recall", "--time-limit", "soon"],
        ["hook", "recall", "one", "two"],
        ["hook", "recall", "--wait=1"],
        ["hook", "recall", "--unknown"],
    ):
        assert launcher._parse(refused) is None, refused


def test_the_launcher_imports_only_the_standard_library_until_it_falls_back() -> None:
    tree = ast.parse(Path(launcher.__file__).read_text(encoding="utf-8"))
    top_level = {
        alias.name.split(".")[0]
        if isinstance(node, ast.Import)
        else (node.module or "").split(".")[0]
        for node in tree.body
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    assert top_level <= set(sys.stdlib_module_names)
    code = (
        "import sys, memtrunk_launcher\n"
        "bad = [m for m in ('memtrunk_memory', 'pydantic', 'sqlalchemy', 'httpx') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


# ─── the kill switch and the cases that never use the service ───────────────


class _Untouchable(io.StringIO):
    def read(self, *_args: Any) -> str:
        raise AssertionError("the launcher read stdin")

    def isatty(self) -> bool:
        raise AssertionError("the launcher looked at stdin")


def _no_socket(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(launcher.socket, "socket", lambda *a, **k: seen.append("socket"))
    monkeypatch.setattr(launcher.os, "lstat", lambda *a, **k: seen.append("lstat"))
    monkeypatch.setattr(launcher, "package_version", lambda: seen.append("version") or None)
    return seen


@pytest.mark.parametrize("hook", ["recall", "capture-turn", "consolidate"])
def test_with_the_value_zero_the_launcher_does_nothing(
    monkeypatch: pytest.MonkeyPatch, stub_env: None, hook: str
) -> None:
    monkeypatch.setenv(SETTING, "0")
    seen = _no_socket(monkeypatch)
    monkeypatch.setattr("sys.stdin", _Untouchable())
    argv = ["hook", hook, "--data-dir", "/nonexistent"]
    assert launcher.serve_hook(argv) is None
    assert argv == ["hook", hook, "--data-dir", "/nonexistent"]
    assert seen == []


@pytest.mark.parametrize(
    "case",
    [
        "url-flag",
        "url-env",
        "database",
        "windows",
        "bad-value",
        "negative",
        "wait-consolidate",
        "limit-consolidate",
        "summarizer",
        "other-command",
    ],
)
def test_a_call_that_cannot_use_the_service_never_looks_for_it(
    monkeypatch: pytest.MonkeyPatch, stub_env: None, case: str
) -> None:
    argv = ["hook", "recall"]
    match case:
        case "url-flag":
            argv += ["--url", "http://x"]
        case "url-env":
            monkeypatch.setenv("MEMTRUNK_MEMORY_URL", "http://x")
        case "database":
            monkeypatch.setenv("MEMORY_DATABASE_URL", "sqlite+aiosqlite:///x.db")
        case "windows":
            monkeypatch.setattr(sys, "platform", "win32")
        case "bad-value":
            monkeypatch.setenv(SETTING, "soon")
        case "negative":
            monkeypatch.setenv(SETTING, "-1")
        case "wait-consolidate":
            argv = ["hook", "consolidate", "--wait"]
        case "limit-consolidate":
            argv = ["hook", "consolidate", "--time-limit", "9"]
        case "summarizer":
            argv = ["hook", "consolidate"]
            monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", "sk-test")
        case "other-command":
            argv = ["status"]
    seen = _no_socket(monkeypatch)
    monkeypatch.setattr("sys.stdin", _Untouchable())
    assert launcher.serve_hook(argv) is None
    assert seen == []


def test_a_blank_value_counts_as_unset_and_the_service_stays_on(
    monkeypatch: pytest.MonkeyPatch, stub_env: None
) -> None:
    monkeypatch.setenv(SETTING, "")
    assert launcher._enabled({"hook": "recall"}) is True
    monkeypatch.delenv(SETTING)
    assert launcher._enabled({"hook": "recall"}) is True


def test_without_a_socket_the_launcher_leaves_the_call_untouched_and_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_env: None
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    before = sorted(data.parent.rglob("*"))
    monkeypatch.setattr("sys.stdin", _Untouchable())
    argv = ["hook", "recall", "--data-dir", str(data)]
    assert launcher.serve_hook(argv) is None
    assert argv == ["hook", "recall", "--data-dir", str(data)]
    assert sorted(data.parent.rglob("*")) == before


# ─── a running service ──────────────────────────────────────────────────────


def _hook(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    **event: Any,
) -> tuple[int | None, str, str]:
    _event(monkeypatch, **event)
    code = launcher.serve_hook(argv)
    out, err = capsys.readouterr()
    return code, out, err


def test_the_launcher_serves_the_three_hooks_from_the_service(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    patient_hooks: None,
) -> None:
    start_service(data_dir)
    base = ["--data-dir", str(data_dir)]
    code, out, err = _hook(
        monkeypatch,
        capsys,
        ["hook", "capture-turn", *base],
        session_id="s1",
        cwd="/work/proj",
        prompt="The quokka loves zephyrcartographyseven",
        response="Noted the quokka.",
    )
    assert (code, out, err) == (0, "", "")
    code, out, err = _hook(
        monkeypatch,
        capsys,
        ["hook", "recall", *base],
        session_id="s2",
        cwd="/work/proj",
        prompt="quokka zephyrcartographyseven",
        hook_event_name="UserPromptSubmit",
    )
    assert code == 0 and err == ""
    payload = json.loads(out)
    assert payload["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "zephyrcartographyseven" in payload["additionalContext"]
    code, out, err = _hook(
        monkeypatch,
        capsys,
        ["hook", "recall", *base, "--raw"],
        session_id="s3",
        cwd="/work/proj",
        prompt="quokka zephyrcartographyseven",
    )
    assert code == 0 and out.startswith("<recalled_memory>") and err == ""
    code, out, err = _hook(
        monkeypatch, capsys, ["hook", "consolidate", *base], session_id="s1", cwd="/work/proj"
    )
    assert (code, out) == (0, "")


def test_a_capture_through_the_launcher_is_found_by_the_next_recall_through_the_launcher(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    patient_hooks: None,
) -> None:
    start_service(data_dir)
    for number in range(5):
        word = f"quasarlantern{number}"
        base = ["--data-dir", str(data_dir)]
        _hook(
            monkeypatch,
            capsys,
            ["hook", "capture-turn", *base],
            session_id="o",
            cwd="/p",
            prompt=f"We use {word} here",
        )
        code, out, _ = _hook(
            monkeypatch, capsys, ["hook", "recall", *base], session_id="o2", cwd="/p", prompt=word
        )
        assert code == 0 and word in out, number


def test_the_event_from_the_trailing_argument_and_the_query_flag_are_served(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    patient_hooks: None,
) -> None:
    start_service(data_dir)
    base = ["--data-dir", str(data_dir)]
    event = json.dumps({"session_id": "n1", "cwd": "/p", "prompt": "The heron guards orangebridge"})
    monkeypatch.setattr("sys.stdin", _Untouchable())
    assert launcher.serve_hook(["hook", "capture-turn", *base, event]) == 0
    capsys.readouterr()
    _event(monkeypatch)
    code = launcher.serve_hook(
        ["hook", "recall", *base, "--project", "/p", "--query", "heron orangebridge", "--raw"]
    )
    assert code == 0 and "orangebridge" in capsys.readouterr().out


def test_a_service_started_for_another_user_or_configuration_is_not_used(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    patient_hooks: None,
) -> None:
    start_service(data_dir)
    argv = ["hook", "recall", "--data-dir", str(data_dir), "--user-id", "someone-else"]
    code, out, err = _hook(monkeypatch, capsys, argv, session_id="s", cwd="/p", prompt="anything")
    assert code is None and out == ""
    assert "the warm service did not answer (Configuration mismatch)" in err
    assert argv[-2] == "--time-limit" and 0.25 <= float(argv[-1]) <= launcher.RECALL_BUDGET_SEC
    assert sys.stdin.read() == json.dumps({"session_id": "s", "cwd": "/p", "prompt": "anything"})
    monkeypatch.setenv("MEMORY_MCP_DEFAULT_K", "11")
    argv = ["hook", "capture-turn", "--data-dir", str(data_dir)]
    code, _, err = _hook(monkeypatch, capsys, argv, session_id="s", cwd="/p", prompt="anything")
    assert code is None and "Configuration mismatch" in err
    assert "--time-limit" not in argv


def test_a_hook_that_the_service_cannot_parse_gets_the_tool_error_without_a_fallback(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    patient_hooks: None,
) -> None:
    start_service(data_dir)
    argv = ["hook", "recall", "--data-dir", str(data_dir), "--query", "x" * 300_000]
    code, out, err = _hook(monkeypatch, capsys, argv, session_id="s", cwd="/p")
    assert code in (0, None)
    assert out == ""
    assert code == 0 or "did not answer" in err


def test_the_launcher_runs_in_a_new_process_without_importing_the_package(
    data_dir: Path, stub_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    start_service(data_dir)
    code = (
        "import io, sys, memtrunk_launcher\n"
        f"memtrunk_launcher._WAIT_SEC['capture-turn'] = {PATIENT_SEC}\n"
        'sys.stdin = io.StringIO(\'{"session_id": "s", "cwd": "/p", "prompt": "hi"}\')\n'
        f"result = memtrunk_launcher.serve_hook(['hook', 'capture-turn', '--data-dir', {str(data_dir)!r}])\n"
        "print(result, 'memtrunk_memory' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )
    assert done.stdout.split() == ["0", "False"]


# ─── a service that fails: every case ends in today's path ──────────────────


class FakeService:
    """A server on the socket path of a data directory, with one bad behaviour."""

    def __init__(self, data_dir: Path, behaviour: str) -> None:
        directory = data_dir / "service"
        directory.mkdir(mode=0o700, exist_ok=True)
        self.path = wire.socket_path(wire.real_data_dir(data_dir), __version__, os.getuid())
        self.behaviour = behaviour
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(self.path)
        self.listener.listen(8)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        if behaviour != "stale":
            self.thread.start()
        else:
            self.listener.close()

    def _loop(self) -> None:
        self.listener.settimeout(0.2)
        while not self.done.is_set():
            try:
                connection, _ = self.listener.accept()
            except OSError:
                continue
            with contextlib.suppress(OSError):
                self._answer(connection)

    def _answer(self, connection: socket.socket) -> None:
        with connection:
            connection.settimeout(5)
            connection.makefile("rb").readline()
            match self.behaviour:
                case "garbage":
                    connection.sendall(b"this is not json\n")
                case "array":
                    connection.sendall(b"[1, 2]\n")
                case "closed":
                    pass
                case "slow":
                    self.done.wait()
                    connection.sendall(b'{"jsonrpc":"2.0","id":1,"result":{}}\n')
                case "internal":
                    reply = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32603, "message": "x"}}
                    connection.sendall(json.dumps(reply).encode() + b"\n")
                case "no-result":
                    connection.sendall(b'{"jsonrpc":"2.0","id":1}\n')
                case "bad-shape":
                    reply = {"jsonrpc": "2.0", "id": 1, "result": {"isError": True, "content": []}}
                    connection.sendall(json.dumps(reply).encode() + b"\n")
                case "huge":
                    connection.sendall(b"x" * (wire.MAX_REPLY_BYTES + 1000))
                case "nested":
                    connection.sendall(b"[" * 3_000_000 + b"\n")

    def close(self) -> None:
        self.done.set()
        with contextlib.suppress(OSError):
            self.listener.close()
        self.thread.join(5) if self.thread.is_alive() else None


FAILURES = [
    "stale",
    "garbage",
    "array",
    "closed",
    "slow",
    "internal",
    "no-result",
    "bad-shape",
    "huge",
    "nested",
]
QUIET = {"stale"}


@pytest.fixture
def fake_service(data_dir: Path):  # type: ignore[no-untyped-def]
    made: list[FakeService] = []

    def make(behaviour: str) -> FakeService:
        made.append(FakeService(data_dir, behaviour))
        return made[-1]

    yield make
    for service in made:
        service.close()


@pytest.mark.parametrize("behaviour", FAILURES)
def test_each_failure_hands_the_call_to_the_in_process_path_with_the_event_intact(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    fake_service: Any,
    behaviour: str,
) -> None:
    _set_waits(monkeypatch, SILENCE_SEC if behaviour == "slow" else PATIENT_SEC)
    fake_service(behaviour)
    event = {"session_id": "s", "cwd": "/p", "prompt": "anything at all"}
    argv = ["hook", "recall", "--data-dir", str(data_dir)]
    code, out, err = _hook(monkeypatch, capsys, argv, **event)
    assert code is None and out == ""
    assert sys.stdin.read() == json.dumps(event)
    if behaviour in QUIET:
        assert err == "" and argv == ["hook", "recall", "--data-dir", str(data_dir)]
    else:
        assert "memtrunk hook recall: the warm service did not answer (" in err
        assert "), running without it" in err
        assert argv[-2] == "--time-limit"
        assert 0.25 <= float(argv[-1]) <= launcher.RECALL_BUDGET_SEC


@pytest.fixture
def exit_as_system_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hook ends the process with ``os._exit``. A test must live on, so the call raises."""

    def leave(code: int) -> None:
        raise SystemExit(code)

    monkeypatch.setattr(launcher.os, "_exit", leave)


@pytest.mark.parametrize("behaviour", FAILURES)
@pytest.mark.parametrize("hook", ["recall", "capture-turn"])
def test_each_failure_ends_in_the_result_and_the_exit_code_of_the_in_process_path(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    fake_service: Any,
    exit_as_system_exit: None,
    behaviour: str,
    hook: str,
) -> None:
    _set_waits(monkeypatch, SILENCE_SEC if behaviour == "slow" else PATIENT_SEC)
    base = ["--data-dir", str(data_dir)]
    _event(monkeypatch, session_id="s", cwd="/p", prompt="We keep the marmalade ledger")
    with pytest.raises(SystemExit) as stored:
        cli.main(["hook", "capture-turn", *base])
    assert stored.value.code in (0, None)
    capsys.readouterr()
    fake_service(behaviour)
    event = {"session_id": "s2", "cwd": "/p", "prompt": "marmalade ledger"}
    _event(monkeypatch, **event)
    with pytest.raises(SystemExit) as raised:
        launcher.main(["hook", hook, *base])
    assert raised.value.code in (0, None)
    out = capsys.readouterr().out
    if hook == "recall":
        assert "marmalade ledger" in json.loads(out)["additionalContext"]
    else:
        assert out == ""


def test_a_recall_whose_budget_is_spent_waiting_says_so_and_exits_zero(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    fake_service: Any,
) -> None:
    fake_service("slow")
    argv = ["hook", "recall", "--data-dir", str(data_dir), "--time-limit", "0.3"]
    code, out, err = _hook(monkeypatch, capsys, argv, session_id="s", cwd="/p", prompt="q")
    assert code == 0 and out == ""
    assert "memtrunk hook recall: time limit reached" in err


@pytest.fixture
def unanswered(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, stub_env: None, fake_service: Any
) -> list[float]:
    """The socket of the data directory is trusted, and every exchange with it times out on a
    virtual clock. The list holds the wait that each exchange was given."""
    fake_service("stale")
    now = [1000.0]
    waits: list[float] = []

    def exchange(path: str, message: dict[str, Any], timeout: float) -> dict[str, Any]:
        waits.append(timeout)
        now[0] += timeout
        raise launcher._Unanswered("timeout")

    monkeypatch.setattr(launcher, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(launcher, "_exchange", exchange)
    return waits


def test_a_recall_that_waits_for_the_service_keeps_only_the_rest_of_its_budget(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unanswered: list[float],
) -> None:
    argv = ["hook", "recall", "--data-dir", str(data_dir)]
    _hook(monkeypatch, capsys, argv, session_id="s", cwd="/p", prompt="q")
    waited = launcher._WAIT_SEC["recall"]
    assert unanswered == [waited]
    assert argv[-2:] == ["--time-limit", f"{launcher.RECALL_BUDGET_SEC - waited:.3f}"]


def test_a_capture_that_times_out_still_runs_in_process_without_a_new_budget(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unanswered: list[float],
) -> None:
    argv = ["hook", "capture-turn", "--data-dir", str(data_dir)]
    code, _, err = _hook(monkeypatch, capsys, argv, session_id="s", cwd="/p", prompt="note this")
    assert code is None and "(timeout)" in err
    assert unanswered == [launcher._WAIT_SEC["capture-turn"]]
    assert "--time-limit" not in argv


def test_a_socket_of_another_user_or_in_an_open_directory_is_not_trusted(data_dir: Path) -> None:
    uid, directory = os.getuid(), data_dir / "open"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    path = str(directory / "s.sock")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(path)
        assert launcher._trusted(path, uid) is False
        directory.chmod(0o700)
        assert launcher._trusted(path, uid) is True
        assert launcher._trusted(path, uid + 1) is False
    assert launcher._trusted(str(data_dir / "missing"), uid) is False


def test_a_call_that_is_not_a_hook_goes_straight_to_the_full_command_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda argv=None: seen.append(list(argv)))
    launcher.main(["status", "--json"])
    assert seen == [["status", "--json"]]


def test_a_served_hook_exits_without_the_full_command_line(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, stub_env: None, patient_hooks: None
) -> None:
    start_service(data_dir)
    seen: list[Any] = []
    monkeypatch.setattr(cli, "main", lambda argv=None: seen.append(argv))
    _event(monkeypatch, session_id="s", cwd="/p", prompt="a note")
    with pytest.raises(SystemExit) as raised:
        launcher.main(["hook", "capture-turn", "--data-dir", str(data_dir)])
    assert raised.value.code == 0
    assert seen == []


def test_the_wire_client_turns_a_deeply_nested_reply_into_a_service_error(
    data_dir: Path, fake_service: Any
) -> None:
    fake_service("nested")
    paths = wire.socket_path(wire.real_data_dir(data_dir), __version__, os.getuid())
    with pytest.raises(wire.ServiceError):
        wire.exchange(paths, {"jsonrpc": "2.0", "id": 1, "method": "service/hello"}, timeout=10)


def test_every_hook_waits_at_most_one_second_for_the_service() -> None:
    assert launcher._WAIT_SEC == {"recall": 1.0, "capture-turn": 1.0, "consolidate": 1.0}


@pytest.mark.parametrize("hook", ["capture-turn", "consolidate"])
def test_a_slow_service_holds_a_hook_without_a_budget_for_one_second_at_most(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unanswered: list[float],
    hook: str,
) -> None:
    argv = ["hook", hook, "--data-dir", str(data_dir)]
    code, _, err = _hook(monkeypatch, capsys, argv, session_id="s", cwd="/p", prompt="note this")
    assert code is None and "(timeout)" in err
    assert unanswered == [1.0]


def _bytes_stdin(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8"))


BAD_UTF8 = b'{"session_id": "s", "prompt": "caf\xe9 \xff\xfe"}'


@pytest.mark.parametrize("hook", ["recall", "capture-turn", "consolidate"])
def test_invalid_utf8_on_stdin_gives_the_line_and_the_exit_code_of_the_in_process_path(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    exit_as_system_exit: None,
    hook: str,
) -> None:
    argv = ["hook", hook, "--data-dir", str(data_dir)]
    _bytes_stdin(monkeypatch, BAD_UTF8)
    with pytest.raises(SystemExit) as alone:
        cli.main(list(argv))
    expected = capsys.readouterr()
    assert expected.err == f"memtrunk hook {hook}: UnicodeDecodeError\n"
    assert alone.value.code in (0, None)
    start_service(data_dir)
    _bytes_stdin(monkeypatch, BAD_UTF8)
    assert launcher.serve_hook(list(argv)) == 0
    served = capsys.readouterr()
    assert (served.out, served.err) == (expected.out, expected.err)
    _bytes_stdin(monkeypatch, BAD_UTF8)
    with pytest.raises(SystemExit) as through:
        launcher.main(list(argv))
    assert through.value.code in (0, None)
    assert capsys.readouterr().err == expected.err


def test_invalid_utf8_with_no_service_goes_to_the_in_process_path(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_env: None,
    exit_as_system_exit: None,
) -> None:
    _bytes_stdin(monkeypatch, BAD_UTF8)
    with pytest.raises(SystemExit) as raised:
        launcher.main(["hook", "recall", "--data-dir", str(data_dir)])
    assert raised.value.code in (0, None)
    assert capsys.readouterr().err == "memtrunk hook recall: UnicodeDecodeError\n"
