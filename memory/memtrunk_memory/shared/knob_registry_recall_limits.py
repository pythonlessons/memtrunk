"""Registry rows for the limits of the work of one recall.

``knob_registry`` splices them into its ``KNOBS``. Each row is tri-state.
"""

from __future__ import annotations

from .knob_spec import Knob
from .settings_recall_limits import (
    MAX_LEXICAL_ROWS,
    MAX_LEXICAL_TERMS,
    MAX_RECALL_CONCURRENT,
    MAX_RECALL_MS,
    MAX_RECALL_WAIT_MS,
)

RECALL_LIMIT_KNOBS: tuple[Knob, ...] = (
    Knob(
        key="memoryRecallDeadlineMs",
        settings_attr="memory_recall_deadline_ms",
        kind="int",
        lo=0,
        hi=60_000,
        optional=True,
    ),
    # Opt-in limits. An int row is optional: a stored 0 is a value of its own.
    Knob(
        key="memoryRecallMaxMs",
        settings_attr="memory_recall_max_ms",
        kind="int",
        lo=0,
        hi=MAX_RECALL_MS,
        optional=True,
    ),
    Knob(
        key="memoryRecallMaxConcurrent",
        settings_attr="memory_recall_max_concurrent",
        kind="int",
        lo=0,
        hi=MAX_RECALL_CONCURRENT,
        optional=True,
    ),
    Knob(
        key="memoryRecallMaxWaitMs",
        settings_attr="memory_recall_max_wait_ms",
        kind="int",
        lo=0,
        hi=MAX_RECALL_WAIT_MS,
        optional=True,
    ),
    Knob(
        key="memoryLexicalMaxTerms",
        settings_attr="memory_lexical_max_terms",
        kind="int",
        lo=0,
        hi=MAX_LEXICAL_TERMS,
        optional=True,
    ),
    Knob(
        key="memoryLexicalMaxRows",
        settings_attr="memory_lexical_max_rows",
        kind="int",
        lo=0,
        hi=MAX_LEXICAL_ROWS,
        optional=True,
    ),
    Knob(
        key="memoryRecallStopOnDisconnect",
        settings_attr="memory_recall_stop_on_disconnect",
        kind="bool",
    ),
)
