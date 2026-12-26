"""The detached processes that the shard launcher starts in the folder of a test.

The launcher returns before its supervisors end. A test that returns at once lets pytest remove its
folder under a live supervisor, which then sleeps before each retry.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest


def launcher_processes(folder: Path) -> list[int]:
    """The ids of the processes that name a path under ``folder`` in their arguments."""
    listed = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,args="],
        capture_output=True, text=True, errors="replace", timeout=120, check=True,
    ).stdout  # fmt: skip
    rows = (line.strip().partition(" ") for line in listed.split("\n"))
    return [int(pid) for pid, _, arguments in rows if f"{folder}/" in arguments]


def end_processes(folder: Path, seconds: float = 120) -> list[int]:
    """Wait for the processes of ``folder`` to end, then kill the ones that stay.

    Each kill takes the whole process group, so it also ends a ``sleep`` child. A process in the
    group of pytest is killed alone. Returns the ids that stayed.
    """
    deadline = time.monotonic() + seconds
    while (stayed := launcher_processes(folder)) and time.monotonic() < deadline:
        time.sleep(0.1)
    for pid in stayed:
        try:
            if (group := os.getpgid(pid)) == os.getpgrp():
                os.kill(pid, signal.SIGKILL)
            else:
                os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return stayed


@pytest.fixture
def supervisors_end(tmp_path: Path) -> Iterator[None]:
    """Keep ``tmp_path`` until no process names it. A process that stays fails the test."""
    yield
    if stayed := end_processes(tmp_path):
        pytest.fail(f"processes of this test did not end by themselves: {stayed}")


def late_supervisors(tmp_path: Path, behaviour: str, only: str = "") -> dict[str, str]:
    """An environment whose ``bash`` delays or drops a supervisor start, like a loaded host.

    ``only`` is the shard index and a space, for example ``"1 "``. It limits the shim to that shard.
    """
    real_bash = shutil.which("bash")
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "bash").write_text(
        f'#!/bin/sh\ncase " $* " in *" --supervise {only}"*) {behaviour} ;; esac\nexec {real_bash} "$@"\n'
    )
    (shim / "bash").chmod(0o755)
    return {**os.environ, "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"}
