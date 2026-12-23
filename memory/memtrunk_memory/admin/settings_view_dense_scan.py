"""The settings view of the dense search plans: effective values and their source."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..repositories.session_memory import effective_hnsw_ef_search, effective_hnsw_iterative_scan
from ..shared.dense_scan import dense_exact_max_rows

_EFFECTIVE: dict[str, Callable[[], Any]] = {
    "memoryHnswEfSearch": effective_hnsw_ef_search,
    "memoryHnswIterativeScan": effective_hnsw_iterative_scan,
    "memoryDenseExactMaxRows": dense_exact_max_rows,
}


def dense_scan_values() -> dict[str, Any]:
    """The value in effect for each key. The stored rows are tri-state, so they say nothing."""
    return {key: read() for key, read in _EFFECTIVE.items()}


def dense_scan_status(server: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The ``settingStatus`` entry of each key."""
    return {
        key: {"effective": value, "inherited": server.get(key) is None}
        for key, value in dense_scan_values().items()
    }
