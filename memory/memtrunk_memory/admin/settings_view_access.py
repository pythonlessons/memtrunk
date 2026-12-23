"""The settings view of the access fields: effective values and their source."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..ingestion.consolidation import effective_decay_access_grace_days
from ..shared.access_mode import (
    access_write_daily_enabled,
    effective_access_weight,
    effective_candidate_scorer_provider,
)
from ..shared.knob_registry import KNOBS_BY_KEY

_EFFECTIVE: dict[str, Callable[[], Any]] = {
    "memoryAccessWeight": effective_access_weight,
    "memoryDecayAccessGraceDays": effective_decay_access_grace_days,
    "memoryAccessWriteDaily": access_write_daily_enabled,
}


def access_values() -> dict[str, Any]:
    """The value in effect for each key. The stored rows are tri-state, so they say nothing."""
    return {key: read() for key, read in _EFFECTIVE.items()}


def access_status(server: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The ``settingStatus`` entry of each key, with the reason when the daily write cannot act."""
    status: dict[str, dict[str, Any]] = {
        key: {"effective": value, "inherited": server.get(key) is None}
        for key, value in access_values().items()
    }
    if (daily := status["memoryAccessWriteDaily"])["effective"]:
        if effective_access_weight() > 0.0:
            daily["inertReason"] = (
                "the access weight is above 0, so the ranking needs each access and each recall "
                "writes; set memoryAccessWeight to 0 to clear this"
            )
            daily["inertExit"] = KNOBS_BY_KEY["memoryAccessWriteDaily"].exit_key
        elif effective_candidate_scorer_provider() != "none":
            daily["inertReason"] = (
                "a candidate scorer is active and reads the access fields, so each recall writes; "
                "set MEMORY_CANDIDATE_SCORER_PROVIDER to none to clear this"
            )
            daily["inertExit"] = "MEMORY_CANDIDATE_SCORER_PROVIDER"
    return status
