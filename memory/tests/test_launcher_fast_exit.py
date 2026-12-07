"""A hook ends with ``os._exit`` after both streams are flushed. These tests run the launcher in a
new process, because the call ends the process that makes it."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("memtrunk_launcher", reason="the launcher ships beside memory/, not in it")

from tests.local_service_support import STUB_ENV  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX exit codes")


def _run(
    code: str, *, stdin: str = "", env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[bytes]:
    base = {k: v for k, v in os.environ.items() if not k.startswith("MEMORY_DATABASE")}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        input=stdin.encode(),
        capture_output=True,
        timeout=120,
        env=base | (env or {}),
    )


def _stub_full_command_line(body: str) -> str:
    """A process that replaces the full command line with *body* and runs the launcher."""
    return (
        "import atexit, sys, memtrunk_launcher, memtrunk_memory.__main__ as full\n"
        "atexit.register(lambda: sys.stderr.write('atexit ran\\n'))\n"
        f"def fake(argv):\n{textwrap.indent(textwrap.dedent(body), '    ')}\n"
        "full.main = fake\n"
        "memtrunk_launcher.main(sys.argv[1:])\n"
    )


def _launch(body: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    code = _stub_full_command_line(body) + "\n"
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, timeout=120)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("sys.exit(0)", 0),
        ("sys.exit(7)", 7),
        ("sys.exit(None)", 0),
        ("return None", 0),
        ("sys.exit(2)", 2),
    ],
)
def test_the_exit_code_of_a_hook_is_kept(body: str, expected: int) -> None:
    done = _launch(body, "hook", "recall")
    assert done.returncode == expected


def test_a_text_exit_prints_the_text_and_exits_with_one() -> None:
    done = _launch("sys.exit('boom')", "hook", "recall")
    assert done.returncode == 1
    assert b"boom" in done.stderr


def test_a_hook_flushes_its_output_before_it_ends_the_process() -> None:
    body = """
        sys.stdout.write('o' * 3_000_000)
        sys.stderr.write('e' * 100_000)
        sys.exit(0)
    """
    done = _launch(body, "hook", "recall")
    assert done.returncode == 0
    assert done.stdout == b"o" * 3_000_000
    assert done.stderr == b"e" * 100_000


def test_a_hook_skips_the_exit_handlers_and_every_other_command_still_runs_them() -> None:
    hook = _launch("sys.exit(0)", "hook", "recall")
    other = _launch("sys.exit(0)", "status")
    assert b"atexit ran" not in hook.stderr
    assert b"atexit ran" in other.stderr
    assert other.returncode == 0


def test_a_failure_that_is_no_exit_still_shows_its_traceback() -> None:
    done = _launch("raise RuntimeError('bug')", "hook", "recall")
    assert done.returncode == 1
    assert b"RuntimeError: bug" in done.stderr


def _env(data: Path) -> dict[str, str]:
    return STUB_ENV | {"MEMORY_LOCAL_SERVICE_IDLE_MINUTES": "0", "MEMTRUNK_CONFIG_DIR": str(data)}


def test_a_capture_is_whole_in_the_database_after_the_fast_exit(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for number in range(3):
        event = {"session_id": "s", "cwd": "/p", "prompt": f"We keep ledger number {number}"}
        done = _run(
            "import memtrunk_launcher; memtrunk_launcher.main(['hook', 'capture-turn'])",
            stdin=json.dumps(event),
            env=_env(data),
        )
        assert done.returncode == 0, done.stderr
    database = sqlite3.connect(f"file:{data / 'memtrunk.db'}?mode=ro", uri=True)
    try:
        assert database.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        rows = database.execute(
            "SELECT content FROM memory_capture_turn ORDER BY content"
        ).fetchall()
    finally:
        database.close()
    assert [row[0] for row in rows] == [f"We keep ledger number {n}" for n in range(3)]
    wal = data / "memtrunk.db-wal"
    assert not wal.exists() or wal.stat().st_size == 0
    done = _run(
        "import memtrunk_launcher; memtrunk_launcher.main(['hook', 'recall', '--raw'])",
        stdin=json.dumps({"session_id": "r", "cwd": "/p", "prompt": "ledger number 2"}),
        env=_env(data),
    )
    assert done.returncode == 0 and b"ledger number 2" in done.stdout


def test_a_bad_option_still_prints_the_usage_and_exits_with_two() -> None:
    done = _run(
        "import memtrunk_launcher; memtrunk_launcher.main(['hook', 'recall', '--sess'])",
        env={"MEMORY_LOCAL_SERVICE_IDLE_MINUTES": "0"},
    )
    assert done.returncode == 2
    assert b"usage:" in done.stderr
