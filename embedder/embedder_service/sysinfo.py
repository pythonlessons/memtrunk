"""Container-local resource readers — stdlib /proc + cgroup v2, no psutil.

psutil is deliberately not a dependency here. Its memory view reports the
*host* namespace rather than this container's cgroup, which is the wrong
answer to the only question the operator asks of a sidecar ("how close is it
to its mem_limit before Docker OOM-kills it"), and it would add a C extension
to the very process whose memory ceiling is being measured. The reranker spike
already OOM-kills this container.

Every reader is individually guarded and yields None for just the value it
could not read, mirroring the gateway's system-metrics gauge collection.
A non-Linux dev box (no /proc, no /sys/fs/cgroup) therefore degrades to an
all-null snapshot instead of erroring.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_PROC_STATUS = Path("/proc/self/status")
_PROC_STAT = Path("/proc/self/stat")
_CGROUP = Path("/sys/fs/cgroup")

try:
    _CLOCK_TICKS = os.sysconf("SC_CLK_TCK") or 100
except (AttributeError, OSError, ValueError):
    _CLOCK_TICKS = 100


def _read_int(path: Path) -> int | None:
    """Single-integer cgroup file; None when absent or non-numeric (e.g. "max")."""
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_keyed(path: Path, key: str) -> int | None:
    """Value of a `<key> <int>` line in a flat-keyed cgroup file."""
    try:
        for line in path.read_text().splitlines():
            if line.startswith(f"{key} "):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def read_process() -> dict[str, Any]:
    """Cumulative per-process RSS and CPU time from /proc/self."""
    out: dict[str, Any] = {"rssBytes": None, "cpuUserSec": None, "cpuSystemSec": None}
    try:
        for line in _PROC_STATUS.read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rssBytes"] = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    try:
        # Field 2 (comm) is parenthesised and may itself contain spaces and ")",
        # so the numeric fields start after the *last* ")" — field 3 at index 0.
        fields = _PROC_STAT.read_text().rpartition(")")[2].split()
        out["cpuUserSec"] = int(fields[11]) / _CLOCK_TICKS
        out["cpuSystemSec"] = int(fields[12]) / _CLOCK_TICKS
    except (OSError, ValueError, IndexError):
        pass
    return out


def read_cgroup() -> dict[str, Any]:
    """Cumulative cgroup v2 memory and CPU counters plus the CPU quota.

    ``memMaxBytes`` is None when the controller reports the literal "max"
    (no limit set), and ``cpuQuota`` — a core count, so 1.5 means "1.5 cores"
    — is None on the equivalent unlimited "max <period>".
    """
    out: dict[str, Any] = {
        "memCurrentBytes": _read_int(_CGROUP / "memory.current"),
        "memMaxBytes": _read_int(_CGROUP / "memory.max"),
        "memPeakBytes": _read_int(_CGROUP / "memory.peak"),
        "cpuUsageSec": None,
        "cpuQuota": None,
    }
    if (usage_usec := _read_keyed(_CGROUP / "cpu.stat", "usage_usec")) is not None:
        out["cpuUsageSec"] = usage_usec / 1_000_000
    try:
        quota, period = (_CGROUP / "cpu.max").read_text().split()
        out["cpuQuota"] = int(quota) / int(period)
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return out
