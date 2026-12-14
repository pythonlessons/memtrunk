"""A hook in a Claude Code worktree sends the repository root, so memory is not split per worktree.

``FOLD_CASES`` is the table of the fold rule. The hosted gateway applies the same rule, and the
launcher holds a copy of it, so each side can check itself against this table.
"""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory import hooks_cli
from memtrunk_memory.shared.project_paths import canonical_project
from tests.settings_support import reset_settings_caches

launcher = pytest.importorskip(
    "memtrunk_launcher", reason="the launcher ships beside memory/, not in it"
)

_USERS_ME = "/".join(["", "Users", "me"])
_HOME_ME = "/".join(["", "home", "me"])

FOLD_CASES: list[tuple[str | None, str | None]] = [
    ("/srv/me/repo", "/srv/me/repo"),
    ("/srv/me/repo/", "/srv/me/repo/"),
    ("/srv/me/repo/.claude/worktrees/feat-x", "/srv/me/repo"),
    ("/srv/me/repo/.claude/worktrees/feat-x/", "/srv/me/repo"),
    ("/srv/me/repo/.claude/worktrees/feat-x/backend/src", "/srv/me/repo"),
    (f"{_HOME_ME}/repo/.claude/worktrees/a/b", f"{_HOME_ME}/repo"),
    ("/.claude/worktrees/x", "/.claude/worktrees/x"),
    ("/srv/me/blogify-wt-batchg", "/srv/me/blogify"),
    ("/srv/me/blogify-wt-batchg/backend", "/srv/me/blogify-wt-batchg/backend"),
    ("/srv/me/repo/backend", "/srv/me/repo/backend"),
    ("/srv/me/repo/.claude/worktrees", "/srv/me/repo/.claude/worktrees"),
    ("/srv/me/repo/.claude/worktrees-old/x", "/srv/me/repo/.claude/worktrees-old/x"),
    ("/srv/me/x/wf_abc123/repo", "/srv/me/x"),
    ("/wf_abc123/repo", None),
    ("/tmp/wf_abc123/repo", None),
    ("/tmp/x", None),
    ("/private/tmp/x", None),
    ("/private/var/folders/a/b", None),
    ("/", None),
    (_USERS_ME, None),
    (f"{_USERS_ME}/", None),
    ("/home", None),
    ("/root", None),
    ("~", None),
    ("~/", None),
    ("~/repo", "~/repo"),
    ("C:\\Users\\me\\repo", None),
    ("repo/x", None),
    ("./repo", None),
    ("git:github.com/org/repo", "git:github.com/org/repo"),
    ("git:repo", None),
    ("git:Github.com/Org/Repo", None),
    ("/srv/me/my repo", None),
    ("/srv/me/repo\n", None),
    ("/srv/me/$HOME", None),
    ("/srv/me/`x`", None),
    ("/srv/me/a|b", None),
    ("/srv/me/.claude/projects/x", None),
    ("", None),
    (None, None),
]

ROOT = "/srv/me/repo"
WORKTREE = f"{ROOT}/.claude/worktrees/feat-x"
NESTED = f"{WORKTREE}/backend"
KEY = "test-key-123"


@pytest.mark.parametrize(("raw", "expected"), FOLD_CASES)
def test_the_fold_gives_the_gateway_result(raw: str | None, expected: str | None) -> None:
    assert canonical_project(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), FOLD_CASES)
def test_the_fold_is_idempotent(raw: str | None, expected: str | None) -> None:
    assert canonical_project(expected) == expected


@pytest.mark.parametrize(("raw", "expected"), FOLD_CASES)
def test_the_launcher_copy_agrees_with_the_package(raw: str | None, expected: str | None) -> None:
    assert launcher._canonical_project(raw) == expected


def _namespace(*extra: str) -> Any:
    return cli._parser().parse_args(["hook", "recall", *extra])


@pytest.mark.parametrize("raw", [raw for raw, _ in FOLD_CASES if raw])
@pytest.mark.parametrize("source", ["project", "cwd", "workspace_roots"])
def test_the_launcher_and_the_hooks_module_resolve_the_same_project(raw: str, source: str) -> None:
    args = ["--project", raw] if source == "project" else []
    opts: dict[str, Any] = {"project": raw} if source == "project" else {}
    data: dict[str, Any] = {"cwd": raw} if source == "cwd" else {}
    data |= {"workspace_roots": [raw]} if source == "workspace_roots" else {}
    assert launcher._project(opts, data) == hooks_cli._project(_namespace(*args), data)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"cwd": WORKTREE}, ROOT),
        ({"cwd": f" {WORKTREE} "}, ROOT),
        ({"workspace_roots": [NESTED]}, ROOT),
        ({"cwd": "/tmp/x"}, "/tmp/x"),
        ({"cwd": "/tmp/x/.claude/worktrees/a"}, "/tmp/x/.claude/worktrees/a"),
        ({"cwd": "relative/dir"}, "relative/dir"),
    ],
)
def test_a_rejected_path_keeps_its_raw_value(data: dict[str, Any], expected: str) -> None:
    assert hooks_cli._project(_namespace(), data) == expected


def test_an_explicit_project_flag_is_folded_too() -> None:
    assert hooks_cli._project(_namespace("--project", WORKTREE), {"cwd": "/other"}) == ROOT


def test_the_session_id_fallback_hashes_the_folded_project() -> None:
    first = hooks_cli._session_id(
        _namespace(), {}, hooks_cli._project(_namespace(), {"cwd": WORKTREE})
    )
    again = hooks_cli._session_id(
        _namespace(), {}, hooks_cli._project(_namespace(), {"cwd": NESTED})
    )
    assert first == again


class _Stub:
    """A loopback memory service: it records each request and answers every tool call."""

    def __init__(self) -> None:
        self.arguments: list[dict[str, Any]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.arguments.append(body.get("params", {}).get("arguments", {}))
                result = {"content": [{"type": "text", "text": "ok"}], "structuredContent": {}}
                payload = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload.encode())

            def log_message(self, *_args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[_Stub]:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MEMTRUNK_MEMORY_KEY", KEY)
    reset_settings_caches()
    service = _Stub()
    service.thread.start()
    yield service
    service.server.shutdown()
    service.server.server_close()


def _run(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


def _stdin(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(text))


EXCHANGE = {"prompt": "Add a health check", "last_assistant_message": "Added /healthz."}


@pytest.mark.parametrize("hook", ["recall", "capture-turn", "consolidate"])
@pytest.mark.parametrize(
    ("cwd", "sent"), [(WORKTREE, ROOT), (NESTED, ROOT), (ROOT, ROOT), ("/tmp/x", "/tmp/x")]
)
def test_each_remote_hook_sends_the_repository_root(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch, hook: str, cwd: str, sent: str
) -> None:
    _stdin(monkeypatch, json.dumps({"session_id": "s1", "cwd": cwd} | EXCHANGE))
    assert _run("hook", hook, "--url", stub.url) == 0
    assert [arguments["project"] for arguments in stub.arguments] == [sent]


def test_the_codex_notify_payload_sends_the_repository_root(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stdin(monkeypatch, "")
    notify = json.dumps(
        {
            "type": "agent-turn-complete",
            "thread-id": "th-1",
            "cwd": WORKTREE,
            "input-messages": ["run the linter"],
            "last-assistant-message": "Linter is clean.",
        }
    )
    assert _run("hook", "capture-turn", "--url", stub.url, notify) == 0
    assert [arguments["project"] for arguments in stub.arguments] == [ROOT]


def test_a_project_flag_with_a_worktree_path_is_folded_before_it_is_sent(
    stub: _Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stdin(monkeypatch, json.dumps({"session_id": "s1", "cwd": "/other/dir"} | EXCHANGE))
    assert _run("hook", "recall", "--url", stub.url, "--project", WORKTREE) == 0
    assert [arguments["project"] for arguments in stub.arguments] == [ROOT]


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    for name in (
        "MEMORY_DATABASE_DIRECT_URL",
        "MEMTRUNK_MEMORY_URL",
        "MEMTRUNK_MEMORY_KEY",
        "MEMTRUNK_USER_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    reset_settings_caches()
    return file


def _projects(database: Path) -> list[str | None]:
    with sqlite3.connect(database) as connection:
        rows = connection.execute("SELECT project FROM memory_capture_turn ORDER BY id").fetchall()
    return [row[0] for row in rows]


def _capture(monkeypatch: pytest.MonkeyPatch, cwd: str, prompt: str) -> None:
    _stdin(monkeypatch, json.dumps({"session_id": "s1", "cwd": cwd, "prompt": prompt}))
    assert _run("hook", "capture-turn") == 0


def test_the_local_engine_stores_the_root_and_leaves_an_older_row_as_it_is(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch, ROOT, "first")
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE memory_capture_turn SET project = ?", (WORKTREE,))
    _capture(monkeypatch, WORKTREE, "second")
    _capture(monkeypatch, NESTED, "third")
    assert _projects(database) == [WORKTREE, ROOT, ROOT]


def test_the_local_engine_stores_a_rejected_path_raw(
    database: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _capture(monkeypatch, "/tmp/x", "first")
    assert _projects(database) == ["/tmp/x"]
