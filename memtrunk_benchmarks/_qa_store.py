"""The run directory of the QA runner: JSONL rows for each stage, atomic JSON files and resume.

Each stage appends one JSON row for each unit of work. A row ends with a newline and holds a string
``id``. The runner reads every row back on ``--resume``. A row that does not parse, a last line
with no newline and a repeated ``id`` stop the run with an error that names the file and the line.
The runner never drops or repairs a row.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Final

try:
    import fcntl
except ImportError:  # no POSIX file locks on this platform: the lock is skipped
    fcntl = None  # type: ignore[assignment]

STAGES: Final = ("ingest", "recall", "read", "judge", "report")
LOCK_NAME: Final = ".lock"


class StoreError(Exception):
    """The run directory cannot be used. The message is safe to print."""


def load_rows(path: Path) -> dict[str, dict[str, Any]]:
    """Every row of *path* by its ``id``. Raise StoreError at the first damaged row."""
    if not path.exists():
        return {}
    lines = path.read_bytes().split(b"\n")
    if lines[-1]:
        raise StoreError(
            f"{path.name} line {len(lines)}: the last line has no newline (a cut write)"
        )
    rows: dict[str, dict[str, Any]] = {}
    for number, raw in enumerate(lines[:-1], 1):
        try:
            row = json.loads(raw)
        except ValueError:
            raise StoreError(f"{path.name} line {number}: the line is not valid JSON") from None
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise StoreError(f"{path.name} line {number}: a row must be an object with a string id")
        if row["id"] in rows:
            raise StoreError(f"{path.name} line {number}: the id appears twice")
        rows[row["id"]] = row
    return rows


class RunDir:
    """A run directory. Opening it takes an exclusive lock, so two runs cannot share one."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._writers: dict[str, IO[str]] = {}
        self._lock: IO[bytes] | None = None

    def __enter__(self) -> RunDir:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self._lock = open(self.root / LOCK_NAME, "ab")
        except OSError as exc:
            raise StoreError(f"the run directory cannot be used: {exc.strerror}") from None
        if fcntl is not None:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._lock.close()
                raise StoreError("another run holds this run directory") from None
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        for writer in self._writers.values():
            writer.close()
        if self._lock is not None:
            self._lock.close()

    def path(self, name: str) -> Path:
        return self.root / name

    def rows(self, stage: str) -> dict[str, dict[str, Any]]:
        return load_rows(self.path(f"{stage}.jsonl"))

    def has_rows(self) -> bool:
        return any(self.path(f"{stage}.jsonl").exists() for stage in STAGES)

    def append(self, stage: str, row: dict[str, Any]) -> None:
        """Add one row: a single write call, then flush and fsync, so a kill loses no finished row."""
        if (writer := self._writers.get(stage)) is None:
            writer = self._writers[stage] = open(self.path(f"{stage}.jsonl"), "a", encoding="utf-8")
        writer.write(
            json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        writer.flush()
        os.fsync(writer.fileno())

    def discard(self, stage: str, drop: Callable[[dict[str, Any]], bool]) -> int:
        """Remove the rows of *stage* for which ``drop`` is true. Return how many rows went.

        The new file replaces the old one in one step, so a kill leaves one of the two intact."""
        path = self.path(f"{stage}.jsonl")
        if not path.is_file():
            return 0
        rows = load_rows(path)
        kept = [row for row in rows.values() if not drop(row)]
        if len(kept) == len(rows):
            return 0
        if (writer := self._writers.pop(stage, None)) is not None:
            writer.close()
        temporary = path.with_name(f".{path.name}.tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(
                    json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        return len(rows) - len(kept)

    def write_json(self, name: str, value: Any) -> None:
        """Replace *name* in one step: write a temporary file, fsync it, then rename it."""
        target = self.path(name)
        temporary = target.with_name(f"{name}.tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)

    def read_json(self, name: str) -> Any | None:
        path = self.path(name)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            raise StoreError(f"{path.name}: the file is not valid JSON") from None
