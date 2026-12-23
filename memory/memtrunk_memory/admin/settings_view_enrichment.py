"""The settings view of the enrichment tick: effective values and their source.

The keys are tri-state, so the stored row is null until an admin pins one and the view reports the
value in effect instead.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..ingestion.backlog_cursor import effective_rescan_minutes
from ..ingestion.enrichment import effective_live_share_pct, effective_live_window_sec

_EFFECTIVE: dict[str, Callable[[], Any]] = {
    "memoryEnrichmentRescanMinutes": effective_rescan_minutes,
    "memoryEnrichmentLiveSharePct": effective_live_share_pct,
    "memoryEnrichmentLiveWindowSec": effective_live_window_sec,
}


def enrichment_values() -> dict[str, Any]:
    """The value in effect for each key."""
    return {key: read() for key, read in _EFFECTIVE.items()}


def enrichment_status(server: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The ``settingStatus`` entry of each key."""
    return {
        key: {"effective": value, "inherited": server.get(key) is None}
        for key, value in enrichment_values().items()
    }
