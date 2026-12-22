"""Two processes that create the same fresh SQLite store must not collide.

A hook starts the warm service and then opens the store itself, so both run ``create_all`` on a
store with no file. ``checkfirst`` is not atomic: the slower process can try to create a table that
the faster one just made. ``_create_sqlite_schema`` serializes the creation with an ``flock`` on a
lock file next to the database.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from memtrunk_memory import hooks_cli
from memtrunk_memory.shared.models import MemoryBase
from memtrunk_memory.shared.platform import migrations

CHILD = Path(__file__).with_name("sqlite_create_race_child.py")
PROCESSES = 6
WINDOW_SEC = 0.2
CHILD_LOCK_WAIT_SEC = 60.0
DEADLINE_SEC = 60.0
RELEASE_WAIT_SEC = 20.0


def _lock_path(database: Path) -> Path:
    return database.with_name(f"{database.name}.create.lock")


def _create_in_children(data_dir: Path, count: int = PROCESSES) -> list[dict[str, Any]]:
    """Start *count* real processes, release them together, and return their reports."""
    children = [
        subprocess.Popen(
            [
                sys.executable,
                "-P",
                str(CHILD),
                str(data_dir),
                str(WINDOW_SEC),
                str(CHILD_LOCK_WAIT_SEC),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=data_dir,
        )
        for _ in range(count)
    ]
    try:
        for child in children:
            assert child.stdout is not None
            assert child.stdout.readline().strip() == "ready"
        for child in children:
            assert child.stdin is not None
            child.stdin.write("go\n")
            child.stdin.flush()
        reports = []
        for child in children:
            out, err = child.communicate(timeout=DEADLINE_SEC)
            assert child.returncode == 0, err
            reports.append(json.loads(out.strip().splitlines()[-1]))
        return reports
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate()


def test_processes_that_create_one_fresh_store_never_collide(tmp_path: Path) -> None:
    reports = _create_in_children(tmp_path)

    assert [report["failures"] for report in reports] == [[]] * PROCESSES
    assert [report["escaped"] for report in reports] == [None] * PROCESSES
    assert [report["attempts"] for report in reports] == [1] * PROCESSES
    with sqlite3.connect(tmp_path / "memtrunk.db") as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
    assert set(MemoryBase.metadata.tables) <= tables


def test_the_lock_file_stays_next_to_the_database(tmp_path: Path) -> None:
    _create_in_children(tmp_path, count=2)

    lock = _lock_path(tmp_path / "memtrunk.db")
    assert lock.is_file()
    assert lock.parent == tmp_path
    assert (lock.stat().st_mode & 0o777) == 0o600


def _hold_in_thread(
    database: Path, *, wait_sec: float, entered: threading.Event, release: threading.Event
) -> threading.Thread:
    def run() -> None:
        with migrations._sqlite_create_lock(database, wait_sec=wait_sec):
            entered.set()
            release.wait(DEADLINE_SEC)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


class _PollSignal:
    """Stands in for the ``time`` module of ``migrations`` and tells when a waiter keeps polling.

    ``polled`` is set from poll number ``POLLS_BEFORE_SIGNAL`` on. A lock that gives up after
    fewer polls never sets it, so the test that waits for it fails.
    """

    POLLS_BEFORE_SIGNAL = 5
    monotonic = staticmethod(time.monotonic)

    def __init__(self) -> None:
        self.polled = threading.Event()
        self.polls = 0

    def sleep(self, seconds: float) -> None:
        self.polls += 1
        if self.polls >= self.POLLS_BEFORE_SIGNAL:
            self.polled.set()
        time.sleep(seconds)


class _FakeClock:
    """Stands in for the ``time`` module of ``migrations``. Only ``sleep`` moves the clock."""

    def __init__(self, poll_limit: int) -> None:
        self.now, self.polls, self.poll_limit = 0.0, 0, poll_limit

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.polls += 1
        assert self.polls <= self.poll_limit, "the wait never ends"
        self.now += seconds


def test_a_second_holder_waits_until_the_first_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "store" / "memtrunk.db"
    database.parent.mkdir()
    first_in, first_release = threading.Event(), threading.Event()
    second_in, second_release = threading.Event(), threading.Event()
    first = _hold_in_thread(database, wait_sec=30, entered=first_in, release=first_release)
    assert first_in.wait(DEADLINE_SEC)

    signal = _PollSignal()
    monkeypatch.setattr(migrations, "time", signal)
    second = _hold_in_thread(
        database, wait_sec=RELEASE_WAIT_SEC, entered=second_in, release=second_release
    )
    assert signal.polled.wait(DEADLINE_SEC)
    assert not second_in.is_set()

    first_release.set()
    assert second_in.wait(DEADLINE_SEC)
    second_release.set()
    first.join(DEADLINE_SEC)
    second.join(DEADLINE_SEC)
    assert _lock_path(database).is_file()


def test_a_holder_that_dies_releases_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "memtrunk.db"
    holder_code = (
        "import sys, pathlib\n"
        "from memtrunk_memory.shared.platform import migrations\n"
        "with migrations._sqlite_create_lock(pathlib.Path(sys.argv[1])):\n"
        "    print('held', flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-P", "-c", holder_code, str(database)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=tmp_path,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        entered, release = threading.Event(), threading.Event()
        signal = _PollSignal()
        monkeypatch.setattr(migrations, "time", signal)
        waiter = _hold_in_thread(database, wait_sec=30, entered=entered, release=release)
        assert signal.polled.wait(DEADLINE_SEC)
        assert not entered.is_set()
        holder.kill()
        assert entered.wait(DEADLINE_SEC)
    finally:
        holder.kill()
        holder.communicate()
        release.set()
        waiter.join(DEADLINE_SEC)


def test_a_stuck_holder_ends_the_wait_after_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "memtrunk.db"
    held, release = threading.Event(), threading.Event()
    holder = _hold_in_thread(database, wait_sec=30, entered=held, release=release)
    assert held.wait(DEADLINE_SEC)

    clock = _FakeClock(poll_limit=1_000)
    monkeypatch.setattr(migrations, "time", clock)
    ran = False
    with migrations._sqlite_create_lock(database, wait_sec=0.2):
        ran = True

    assert ran
    assert clock.now >= 0.2
    assert clock.polls <= 0.2 / migrations._SQLITE_CREATE_LOCK_POLL_SEC + 1
    release.set()
    holder.join(DEADLINE_SEC)


def test_the_bound_is_shorter_than_the_hook_budget() -> None:
    assert migrations._SQLITE_CREATE_LOCK_WAIT_SEC < hooks_cli._HOOK_BUDGET_SEC


@pytest.fixture
def flock_spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    monkeypatch.setattr(migrations.fcntl, "flock", lambda fd, op: calls.append(op))
    return calls


@pytest.mark.parametrize("url", ["sqlite://", "sqlite:///:memory:", "sqlite+aiosqlite:///:memory:"])
def test_a_store_with_no_file_takes_no_lock(
    url: str, flock_spy: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    migrations._create_sqlite_schema(url)

    assert flock_spy == []
    assert list(tmp_path.iterdir()) == []


def test_a_file_store_takes_the_lock_next_to_the_database(
    flock_spy: list[int], tmp_path: Path
) -> None:
    database = tmp_path / "store" / "store.db"

    migrations._create_sqlite_schema(f"sqlite+aiosqlite:///{database}")

    assert len(flock_spy) >= 1
    assert sorted(path.name for path in database.parent.iterdir()) == [
        "store.db",
        "store.db.create.lock",
    ]
    assert (database.stat().st_mode & 0o777) == 0o600


def test_windows_runs_the_creation_unlocked(
    flock_spy: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(migrations, "sys", types.SimpleNamespace(platform="win32"))
    database = tmp_path / "memtrunk.db"

    migrations._create_sqlite_schema(f"sqlite:///{database}")

    assert flock_spy == []
    assert [path.name for path in tmp_path.iterdir()] == ["memtrunk.db"]


def test_a_lock_file_that_cannot_open_runs_the_creation_unlocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = os.open

    def refuse_the_lock(path: Any, *args: Any, **kwargs: Any) -> int:
        if str(path).endswith(".create.lock"):
            raise PermissionError(13, "read-only directory")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", refuse_the_lock)
    database = tmp_path / "memtrunk.db"

    migrations._create_sqlite_schema(f"sqlite:///{database}")

    assert database.is_file()


@pytest.mark.parametrize("code", [errno.ENOLCK, errno.ENOTSUP, errno.EINVAL])
def test_a_filesystem_without_flock_runs_the_creation_unlocked(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_flock = migrations.fcntl.flock

    def refuse_the_lock(fd: int, op: int) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(migrations.fcntl, "flock", refuse_the_lock)
    database = tmp_path / "store.db"

    migrations._create_sqlite_schema(f"sqlite:///{database}")

    with sqlite3.connect(database) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
    assert set(MemoryBase.metadata.tables) <= tables
    with os.fdopen(os.open(_lock_path(database), os.O_RDWR)) as lock:
        real_flock(lock.fileno(), migrations.fcntl.LOCK_EX | migrations.fcntl.LOCK_NB)


def test_a_lock_file_that_is_a_symlink_is_never_followed(
    flock_spy: list[int], tmp_path: Path
) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    database = tmp_path / "store.db"
    _lock_path(database).symlink_to(victim)

    migrations._create_sqlite_schema(f"sqlite:///{database}")

    assert database.is_file()
    assert flock_spy == []
    assert victim.read_text() == "keep me"
    assert _lock_path(database).is_symlink()


@pytest.mark.parametrize(
    "error", [OSError(errno.EIO, "disk"), OperationalError("s", {}, Exception("x"))]
)
def test_a_failed_creation_propagates_and_releases_the_lock(
    error: Exception, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        migrations.MemoryBase.metadata, "create_all", lambda engine: (_ for _ in ()).throw(error)
    )
    database = tmp_path / "store.db"

    with pytest.raises(type(error)):
        migrations._create_sqlite_schema(f"sqlite:///{database}")

    with os.fdopen(os.open(_lock_path(database), os.O_RDWR)) as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
