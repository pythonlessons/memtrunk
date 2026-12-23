"""Defaults of the settings for the content of the recall and live-sessions blocks.

Each key is tri-state: ``None`` follows the env value of ``MemorySettings``.
"""

from __future__ import annotations

from typing import Any

RECALL_CONTENT_KNOB_DEFAULTS: dict[str, Any] = {
    "memoryRecallRawTurnsEnabled": None,
    "memoryRenderDirectiveRulesEnabled": None,
    "memoryRenderCurrencyEnabled": None,
    "memoryInjectionMaxRows": None,
    "memoryAgentReportedRecallEnabled": None,
    "memoryAgentReportedRecallWeight": None,
    "memoryAgentReportedMinScore": None,
    "memoryLiveSessionsSameProject": None,
    "memoryLiveSessionsShortPath": None,
}
