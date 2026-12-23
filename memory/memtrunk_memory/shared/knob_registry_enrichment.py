"""Registry rows for the settings of the enrichment tick.

``knob_registry`` splices them into its ``KNOBS``.
"""

from __future__ import annotations

from .knob_spec import Knob

ENRICHMENT_KNOBS: tuple[Knob, ...] = (
    # The sole merge="max" knob: the stricter pause wins whichever side it came
    # from, so a deploy-time floor can't be lowered from the UI. NOT tri-state — its raw
    # stored 0 IS the operator's choice, which is why the settings view reports its
    # effective value additively in settingStatus instead of overwriting the raw key.
    Knob(
        key="memoryEnrichmentThrottleMs",
        settings_attr="memory_enrichment_throttle_ms",
        kind="int",
        lo=0,
        hi=10_000,
        merge="max",
        tri_state=False,
    ),
    # Optional: a stored 0 turns the backlog cursor off and does not mean "inherit".
    Knob(
        key="memoryEnrichmentRescanMinutes",
        settings_attr="memory_enrichment_rescan_minutes",
        kind="int",
        lo=0,
        hi=1_440,
        optional=True,
    ),
)
