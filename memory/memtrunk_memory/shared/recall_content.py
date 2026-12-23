"""The effective values of the settings for the content of the recall and live-sessions blocks.

Each resolver reads the admin value first and the env value of ``MemorySettings`` second.
"""

from __future__ import annotations

from .runtime_config import bool_setting, get_settings, optional_float_setting, optional_int_setting

MAX_INJECTION_ROWS = 200


def recall_raw_turns_enabled() -> bool:
    """Whether captured turns stay in the block for a user with a full summarizer setup."""
    return bool_setting(
        "memoryRecallRawTurnsEnabled", default=get_settings().memory_recall_raw_turns_enabled
    )


def render_directive_rules_enabled() -> bool:
    """Whether typed rules have their own first section in the block."""
    return bool_setting(
        "memoryRenderDirectiveRulesEnabled",
        default=get_settings().memory_render_directive_rules_enabled,
    )


def render_currency_enabled() -> bool:
    """Whether the newest line of a section has the ``(most recent)`` marker."""
    return bool_setting(
        "memoryRenderCurrencyEnabled", default=get_settings().memory_render_currency_enabled
    )


def injection_max_rows() -> int:
    """The most rows in the block; 0 sets no cap."""
    return optional_int_setting(
        "memoryInjectionMaxRows",
        env_default=get_settings().memory_injection_max_rows,
        lo=0,
        hi=MAX_INJECTION_ROWS,
    )


def agent_reported_recall_enabled() -> bool:
    """Whether agent reports take part in the recall. The user's consent is a separate check."""
    return bool_setting(
        "memoryAgentReportedRecallEnabled",
        default=get_settings().memory_agent_reported_recall_enabled,
    )


def agent_reported_recall_weight() -> float:
    """The factor on the score of an agent report."""
    return optional_float_setting(
        "memoryAgentReportedRecallWeight",
        env_default=get_settings().memory_agent_reported_recall_weight,
        lo=0.0,
        hi=1.0,
    )


def agent_reported_min_score() -> float:
    """The lowest relevance of an agent report that the recall keeps."""
    return optional_float_setting(
        "memoryAgentReportedMinScore",
        env_default=get_settings().memory_agent_reported_min_score,
        lo=0.0,
        hi=1.0,
    )


def live_sessions_same_project() -> bool:
    """Whether the live-sessions block lists only activity in the project of the request."""
    return bool_setting(
        "memoryLiveSessionsSameProject", default=get_settings().memory_live_sessions_same_project
    )


def live_sessions_short_path() -> bool:
    """Whether the live-sessions block shows only the last part of a workspace path."""
    return bool_setting(
        "memoryLiveSessionsShortPath", default=get_settings().memory_live_sessions_short_path
    )
