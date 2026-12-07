"""Which halves of the service a process runs: the HTTP API, the background workers, or both."""

from __future__ import annotations

from .shared.settings import MemoryRole


def serves_api(role: MemoryRole) -> bool:
    return role in ("api", "all")


def runs_workers(role: MemoryRole) -> bool:
    return role in ("worker", "all")


__all__ = ["runs_workers", "serves_api"]
