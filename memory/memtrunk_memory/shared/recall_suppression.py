"""Auto-recall suppression: stop re-surfacing memories a reader never once acted on.

The predicate reads the EXISTING memory_label_stat rollup (memory outcome-learning
label store) — no new table, no new label source, no migration. A memory is
suppressed for one reader once it has accumulated at least N ``neutral`` labels with
ZERO ``attributed`` ones: it has been put in front of that reader N times and has never
once been measured as contributing to an answer. One attribution immunizes it
permanently, however deep the neutral count runs, because the label store is cumulative
and the attributed sum never decreases.

Per-READER, never per-memory-globally: the counts are keyed by the recalling ``userId``,
so one user's indifference cannot darken a memory for anyone else.

Split resolve-outside / pass-in, mirroring ``ProjectInjectScope``: the DB read that
builds the scope lives in ``injection`` (which may import ``repositories``), and only
this pure carrier lives in ``shared``, so ``retrieval`` can accept it as a parameter
without gaining a repositories edge the subpackage DAG denies it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .memory_service_wire import wire_str_set
from .runtime_config import get_settings, optional_int_setting


def effective_recall_suppress_min_neutral() -> int:
    """Neutral labels a memory needs before recall suppresses it; 0 = off (and the default).

    ``optional_int_setting`` rather than its plain twin for the usual pair of reasons: 0 is
    both a real setting (the gate does not run at all, and nothing queries the label store)
    AND the shipped default, so under ``int_setting``'s ``admin or env_default`` an operator
    who deliberately stored 0 to switch the gate back off would be indistinguishable from
    one who never touched it. ``lo=0`` for the same reason. ``hi`` bounds a typo rather than
    a useful configuration — a memory shown a thousand times without one attribution has
    long since made the point.
    """
    return optional_int_setting(
        "memoryRecallSuppressMinNeutral",
        env_default=get_settings().memory_recall_suppress_min_neutral,
        lo=0,
        hi=1000,
    )


@dataclass(frozen=True, slots=True)
class RecallSuppressionScope:
    """One reader's resolved set of suppressed memory ids, as TEXT scope keys.

    ``suppressed`` holds ``memory_label_stat.scopeKey`` values, which are memory ids stored
    as text; recalled rows carry the id in its native column type (int on every dialect in
    use). ``is_suppressed`` str()-coerces per lookup so the two meet on one representation
    — the alternative, coercing the whole recalled set per call, pays for every row instead
    of only the ones actually tested.
    """

    suppressed: frozenset[str]

    def is_suppressed(self, memory_id: Any) -> bool:
        return str(memory_id) in self.suppressed

    def to_wire(self) -> dict[str, list[str]]:
        return {"suppressed": sorted(self.suppressed)}

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> RecallSuppressionScope:
        return cls(suppressed=wire_str_set(data, "suppressed"))


__all__ = ["RecallSuppressionScope", "effective_recall_suppress_min_neutral"]
