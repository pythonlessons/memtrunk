"""Registry rows for the settings of the recall and live-sessions content.

``knob_registry`` splices them into its ``KNOBS``. Each row is tri-state.
"""

from __future__ import annotations

from .knob_spec import Knob
from .recall_content import MAX_INJECTION_ROWS

RECALL_CONTENT_KNOBS: tuple[Knob, ...] = (
    Knob(
        key="memoryRecallRawTurnsEnabled",
        settings_attr="memory_recall_raw_turns_enabled",
        kind="bool",
    ),
    Knob(
        key="memoryRenderDirectiveRulesEnabled",
        settings_attr="memory_render_directive_rules_enabled",
        kind="bool",
    ),
    Knob(
        key="memoryRenderCurrencyEnabled",
        settings_attr="memory_render_currency_enabled",
        kind="bool",
    ),
    # Optional rows: a stored 0 or 0.0 is a value of its own.
    Knob(
        key="memoryInjectionMaxRows",
        settings_attr="memory_injection_max_rows",
        kind="int",
        lo=0,
        hi=MAX_INJECTION_ROWS,
        optional=True,
    ),
    Knob(
        key="memoryAgentReportedRecallEnabled",
        settings_attr="memory_agent_reported_recall_enabled",
        kind="bool",
    ),
    Knob(
        key="memoryAgentReportedRecallWeight",
        settings_attr="memory_agent_reported_recall_weight",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    Knob(
        key="memoryAgentReportedMinScore",
        settings_attr="memory_agent_reported_min_score",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    Knob(
        key="memoryLiveSessionsSameProject",
        settings_attr="memory_live_sessions_same_project",
        kind="bool",
    ),
    Knob(
        key="memoryLiveSessionsShortPath",
        settings_attr="memory_live_sessions_short_path",
        kind="bool",
    ),
)
