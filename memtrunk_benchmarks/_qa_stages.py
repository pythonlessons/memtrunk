"""The stages file of a run: the wall time of each stage and the load of the host around it.

``stages.json`` holds the environment of the last launch and, for each stage, one entry for each
launch that ran it. A resume adds entries and never replaces them. Every probe is read-only and
never raises. A value that a host cannot give is ``None`` and carries a reason in ``nullReason``.
The probes read no command line, no path and no secret into the file.

A stage entry that ends, or stops, holds ``embeddingCache``: the hits, misses, errors and stored
rows that the embedding cache counted in this process during the stage. Every stage has the key,
and a stage that embeds no text reads zeros. An entry that is still open has no key. A nested
stage has no key, because its counts belong to the stage that holds it.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

if sys.platform != "win32":
    import resource

from memtrunk_memory.hooks_cli import embedding_cache_stats

from . import _qa_embedding_cache, _qa_store

NAME: Final = "stages.json"
SCHEMA: Final = 1
_CPUINFO: Final = Path("/proc/cpuinfo")
_PROBE_TIMEOUT_SEC: Final = 5
_RUNNER_MARKS: Final = ("memtrunk_benchmarks.qa_bench", "qa_bench.py")
_PACKAGES: Final = ("memtrunk", "memtrunk-memory", "httpx")


def scalar(value: Any, reason: str | None = None) -> dict[str, Any]:
    """A probe result: the value, or ``None`` with the reason that the host gave no value."""
    return {"value": value, "nullReason": None if value is not None else reason}


def peak_rss_bytes() -> dict[str, Any]:
    """The peak resident memory of this process in bytes. macOS counts bytes, Linux counts KiB."""
    if sys.platform == "win32":
        return scalar(None, "the platform has no resource module")
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (OSError, ValueError) as exc:
        return scalar(None, type(exc).__name__)
    return scalar(peak if sys.platform == "darwin" else peak * 1024)


def load_average() -> dict[str, Any]:
    """The load of the host over 1, 5 and 15 minutes."""
    try:
        return scalar(list(os.getloadavg()))
    except (OSError, AttributeError) as exc:
        return scalar(None, type(exc).__name__)


def cpu_model() -> dict[str, Any]:
    """The marketing name of the processor. ``platform.processor()`` is not a model name."""
    try:
        if sys.platform == "darwin":
            done = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=_PROBE_TIMEOUT_SEC,
                check=True,
            )
            return scalar(done.stdout.strip() or None, "sysctl printed no model")
        if sys.platform.startswith("linux"):
            for line in _CPUINFO.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    return scalar(line.partition(":")[2].strip() or None, "the model name is empty")
            return scalar(None, "the processor table has no model name line")
        return scalar(None, f"no probe for the platform {sys.platform}")
    except (OSError, subprocess.SubprocessError) as exc:
        return scalar(None, type(exc).__name__)


def concurrent_runners() -> dict[str, Any]:
    """How many other QA runner processes run on this host now. The count is all that it keeps."""
    try:
        done = subprocess.run(
            ["ps", "-axo", "pid=,args="],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return scalar(None, type(exc).__name__)
    own = str(os.getpid())
    count = sum(
        1
        for line in done.stdout.splitlines()
        if (parts := line.split(None, 1))
        and parts[0] != own
        and any(mark in parts[-1] for mark in _RUNNER_MARKS)
    )
    return scalar(count)


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment() -> dict[str, Any]:
    return {
        "cpuCount": scalar(os.cpu_count(), "the host gives no count"),
        "cpuModel": cpu_model(),
        "os": f"{platform.system()} {platform.release()}",
        "python": ".".join(map(str, sys.version_info[:3])),
        "packages": {name: _version(name) for name in _PACKAGES},
    }


def _utc() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Recorder:
    """Writes ``stages.json`` into the run directory. A disabled recorder does nothing."""

    def __init__(self, run: _qa_store.RunDir, *, enabled: bool) -> None:
        self._run, self._enabled = run, enabled
        self._stages: dict[str, Any] = {}
        if enabled:
            with contextlib.suppress(_qa_store.StoreError):
                if isinstance(stored := run.read_json(NAME), dict):
                    self._stages = dict(stored.get("stages", {}))

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if not self._enabled:
            yield
            return
        started, begun = _utc(), time.perf_counter()
        cache_before = embedding_cache_stats()
        entry = {
            "startUtc": started,
            "loadAverageStart": load_average(),
            "concurrentRunners": concurrent_runners(),
        }
        # Write the entry before the work starts. A SIGTERM or a SIGKILL skips every ``finally``,
        # so only an entry that exists at the start can show that this run did not finish.
        self._begin(name, entry)
        completed = False
        try:
            yield
            completed = True
        finally:
            self._finish(
                name,
                entry
                | {
                    "endUtc": _utc(),
                    "wallSeconds": round(time.perf_counter() - begun, 3),
                    "loadAverageEnd": load_average(),
                    "peakRssBytes": peak_rss_bytes(),
                    "completed": completed,
                    "embeddingCache": _qa_embedding_cache.since(cache_before),
                },
            )

    def nested(self, name: str, seconds: float, *, within: str) -> None:
        """Record a stage that runs inside another one, with its time and no start or end."""
        if self._enabled:
            self._add(
                name,
                {
                    "startUtc": None,
                    "endUtc": None,
                    "wallSeconds": round(seconds, 3),
                    "nestedIn": within,
                    "completed": True,
                },
            )

    def _add(self, name: str, entry: dict[str, Any]) -> None:
        self._store(name, [*self._stages.get(name, {}).get("runs", []), entry])

    def _begin(self, name: str, entry: dict[str, Any]) -> None:
        """Append the entry of a run that has started. It reads as not completed until it ends."""
        self._add(name, entry | {"wallSeconds": 0.0, "completed": False})

    def _finish(self, name: str, entry: dict[str, Any]) -> None:
        """Replace the open entry of this run with its result. Earlier runs stay as they are."""
        self._store(name, [*self._stages[name]["runs"][:-1], entry])

    def _store(self, name: str, runs: list[dict[str, Any]]) -> None:
        self._stages[name] = {
            "wallSeconds": round(sum(r["wallSeconds"] for r in runs), 3),
            "runs": runs,
        }
        # A disk error here must not replace the error of the stage that is ending.
        with contextlib.suppress(OSError):
            self._run.write_json(
                NAME, {"schema": SCHEMA, "environment": environment(), "stages": self._stages}
            )
