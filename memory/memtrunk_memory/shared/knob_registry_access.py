"""Registry rows for the settings of the access fields ``accessCount`` and ``lastAccessedAt``.

``knob_registry`` splices them into its ``KNOBS``. Each row is tri-state.
"""

from __future__ import annotations

from .knob_spec import Knob

ACCESS_KNOBS: tuple[Knob, ...] = (
    # hi=1.0 mirrors memoryRecencyWeight: _access_strength() (time_aware.py) is bounded
    # [0, 1] by construction, so the weighted term it multiplies can never itself exceed 1.0.
    Knob(
        key="memoryAccessWeight",
        settings_attr="memory_access_weight",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    # hi=3650 (10 years) is a judgement call, not a derived ceiling: the grace window is a
    # plain datetime subtraction with no structural limit, so any bound is a sanity cap
    # rather than a proof — kept generous so no live deployment's grace period is excluded.
    Knob(
        key="memoryDecayAccessGraceDays",
        settings_attr="memory_decay_access_grace_days",
        kind="int",
        lo=0,
        hi=3650,
        optional=True,
    ),
    # No static inert reason: two different conditions stop the daily write. The settings view
    # reports the one that applies.
    Knob(
        key="memoryAccessWriteDaily",
        settings_attr="memory_access_write_daily",
        kind="bool",
        exit_key="memoryAccessWeight",
    ),
)
