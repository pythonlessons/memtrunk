"""Defaults of the settings for the limits of the work of one recall.

Each key is tri-state: ``None`` follows the env value of ``MemorySettings``.
"""

from __future__ import annotations

from typing import Any

RECALL_LIMIT_KNOB_DEFAULTS: dict[str, Any] = {
    "memoryRecallMaxMs": None,
    "memoryRecallStopOnDisconnect": None,
    "memoryRecallMaxConcurrent": None,
    "memoryRecallMaxWaitMs": None,
    "memoryLexicalMaxTerms": None,
    "memoryLexicalMaxRows": None,
}
