"""The helpers that hold a launcher test until the processes of its folder end."""

from __future__ import annotations

import inspect
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests import launcher_process_support as processes

# The hang guard waits of this module are 120 s, so the limit of a test must be longer.
pytestmark = pytest.mark.timeout(300)


@contextmanager
def sleeper(
    argument: str, seconds: float = 60, *, new_session: bool = True
) -> Iterator[subprocess.Popen[bytes]]:
    """A process that only sleeps and holds ``argument``. The exit of the block ends it."""
    process = subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep({seconds})", argument],
        start_new_session=new_session,
    )
    try:
        yield process
    finally:
        process.kill()
        process.wait()


def test_end_processes_ends_the_processes_of_its_folder_only(tmp_path: Path) -> None:
    # The name of the other folder starts with the name of this folder.
    with sleeper(f"{tmp_path}/x") as mine, sleeper(f"{tmp_path}0/x") as other:
        assert processes.launcher_processes(tmp_path) == [mine.pid]
        assert processes.end_processes(tmp_path, 0.2) == [mine.pid]
        assert mine.wait(timeout=120) == -signal.SIGKILL
        assert other.poll() is None
        assert processes.launcher_processes(tmp_path) == []


def test_end_processes_waits_for_a_process_that_ends_by_itself(tmp_path: Path) -> None:
    with sleeper(f"{tmp_path}/x", 1) as mine:
        assert processes.end_processes(tmp_path) == []
        assert mine.wait(timeout=120) == 0


def test_end_processes_kills_only_the_process_when_it_shares_the_group_of_pytest(
    tmp_path: Path,
) -> None:
    with sleeper(f"{tmp_path}/x", new_session=False) as mine:
        assert processes.end_processes(tmp_path, 0.2) == [mine.pid]
        assert mine.wait(timeout=120) == -signal.SIGKILL


def test_end_processes_accepts_a_process_that_ended_before_the_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    monkeypatch.setattr(processes, "launcher_processes", lambda folder: [gone.pid])
    assert processes.end_processes(tmp_path, 0) == [gone.pid]


def test_the_fixture_fails_a_test_that_leaves_a_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(processes, "end_processes", lambda folder: [4242])
    held = inspect.unwrap(processes.supervisors_end)(tmp_path)
    next(held)
    with pytest.raises(pytest.fail.Exception, match="4242"):
        next(held)
