"""The settings view of the recall and live-sessions content: effective values and their source."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..injection.live_sessions import memory_live_sessions_enabled
from ..shared import recall_content

_EFFECTIVE: dict[str, Callable[[], Any]] = {
    "memoryLiveSessionsEnabled": memory_live_sessions_enabled,
    "memoryRecallRawTurnsEnabled": recall_content.recall_raw_turns_enabled,
    "memoryRenderDirectiveRulesEnabled": recall_content.render_directive_rules_enabled,
    "memoryRenderCurrencyEnabled": recall_content.render_currency_enabled,
    "memoryInjectionMaxRows": recall_content.injection_max_rows,
    "memoryAgentReportedRecallEnabled": recall_content.agent_reported_recall_enabled,
    "memoryAgentReportedRecallWeight": recall_content.agent_reported_recall_weight,
    "memoryAgentReportedMinScore": recall_content.agent_reported_min_score,
    "memoryLiveSessionsSameProject": recall_content.live_sessions_same_project,
    "memoryLiveSessionsShortPath": recall_content.live_sessions_short_path,
}


def recall_content_values() -> dict[str, Any]:
    """The value in effect for each key. The stored rows are tri-state, so they say nothing."""
    return {key: read() for key, read in _EFFECTIVE.items()}


def recall_content_status(server: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The ``settingStatus`` entry of each key."""
    return {
        key: {"effective": value, "inherited": server.get(key) is None}
        for key, value in recall_content_values().items()
    }
