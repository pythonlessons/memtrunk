"""Registry rows for the limits of the work of one recall.

``knob_registry`` splices them into its ``KNOBS``. Each row is tri-state.
"""

from __future__ import annotations

from .knob_spec import Knob

RECALL_LIMIT_KNOBS: tuple[Knob, ...] = (
    Knob(
        key="memoryRecallDeadlineMs",
        settings_attr="memory_recall_deadline_ms",
        kind="int",
        lo=0,
        hi=60_000,
        optional=True,
    ),
)
