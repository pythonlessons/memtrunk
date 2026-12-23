"""The settings view of the recall limits: effective values and their source."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..shared import recall_limits
from ..shared.runtime_config import effective_recall_deadline_ms

_EFFECTIVE: dict[str, Callable[[], Any]] = {
    "memoryRecallDeadlineMs": effective_recall_deadline_ms,
    "memoryRecallMaxMs": recall_limits.recall_max_ms,
    "memoryRecallStopOnDisconnect": recall_limits.recall_stop_on_disconnect,
    "memoryRecallMaxConcurrent": recall_limits.recall_max_concurrent,
    "memoryRecallMaxWaitMs": recall_limits.recall_max_wait_ms,
    "memoryLexicalMaxTerms": recall_limits.lexical_max_terms,
    "memoryLexicalMaxRows": recall_limits.lexical_max_rows,
}


def recall_limit_values() -> dict[str, Any]:
    """The value in effect for each key. The stored rows are tri-state, so they say nothing."""
    return {key: read() for key, read in _EFFECTIVE.items()}


def recall_limit_status(server: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The ``settingStatus`` entry of each key."""
    return {
        key: {"effective": value, "inherited": server.get(key) is None}
        for key, value in recall_limit_values().items()
    }
