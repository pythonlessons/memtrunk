"""The settings view of the access fields: effective values and their source."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..ingestion.consolidation import effective_decay_access_grace_days
from ..shared.access_mode import effective_access_weight

_EFFECTIVE: dict[str, Callable[[], Any]] = {
    "memoryAccessWeight": effective_access_weight,
    "memoryDecayAccessGraceDays": effective_decay_access_grace_days,
}


def access_values() -> dict[str, Any]:
    """The value in effect for each key. The stored rows are tri-state, so they say nothing."""
    return {key: read() for key, read in _EFFECTIVE.items()}


def access_status(server: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The ``settingStatus`` entry of each key."""
    return {
        key: {"effective": value, "inherited": server.get(key) is None}
        for key, value in access_values().items()
    }
