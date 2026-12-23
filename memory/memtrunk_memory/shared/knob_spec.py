"""The descriptor type of an admin-tunable memory knob, with the exits of the inert gates.

The rows live in ``knob_registry``, which re-exports the names of this module. A module with more
rows imports ``Knob`` from here, so ``knob_registry`` can import that module without a cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .runtime_config import MergePolicy

KnobKind = Literal["int", "float", "bool", "str"]

# Which admin control clears each `inert_unless` gate — the mapping needed to
# decide whether an inert control may be disabled at all. Closed on purpose: a row naming
# a gate that is not a key here fails in Knob.__post_init__, so introducing a new
# dependency means declaring its exit and writing its predicate in
# memory/admin/settings_view.setting_status, not reusing whichever exit was nearest.
INERT_GATE_EXITS: dict[str, str] = {
    "reranker": "memoryRerankerEnabled",
    "chunking": "memoryChunkingEnabled",
    "temporal": "memoryTemporalFilter",
    "adjudicator": "memoryDedupAdjudicatorEnabled",
    "knownFacts": "memoryKnownFactsEnabled",
    "dedupSweep": "memoryDedupSweepEnabled",
}


# The same exit, addressed to a human instead of to the UI. INERT_GATE_EXITS names the KEY the
# frontend matches on; a reason is read by an operator who then has to find the control, and
# many gated rows sit on a card that does not contain it and none may assume otherwise — so
# every reason under a gate ends with one of the two clauses below, built here rather than
# restated per row.
def _exit_hint(control: str, card: str) -> str:
    """The exit clause for a TOGGLE exit, in one of the two shapes the frontend gate parses.

    Both quoted spans are load-bearing rather than decorative: they name a control label and a
    card title the FRONTEND owns, and a frontend test extracts them back out of
    the reason it receives, failing unless a control with that accessible name renders in a
    card with that title. Renaming the control or moving it to another card therefore reddens
    that gate instead of leaving a reason that confidently points at nothing — which is worse
    than the silence this clause replaced.
    """
    return f'turn "{control}" on in the "{card}" card to clear this'


def _numeric_exit_hint(control: str, card: str) -> str:
    """The same clause for an exit that is a NUMBER rather than a toggle.

    Two reasons need it — memoryRerankTopN's exit is memoryRecallK, and memoryTemporalPool's
    coupled-inert exit is memoryRecallOverfetch — and both named their exit by registry KEY
    until this shape existed, because `turn "X" on` is simply false of a numeric field. Those
    were the two recorded exceptions to the frontend gate's "every reason resolves its exit"
    invariant, and an invariant with a growing exception list is not one.

    Only the lowering direction is built, because that is what clears both regions the shape
    serves: a top-N at or below the recall depth is freed by lowering that depth, and a temporal
    pool inside the over-fetch product by lowering the multiplier. Wording it "raise" would be
    false advice in both. The frontend parser accepts either direction verb, so a later exit
    cleared by RAISING it is held to the same resolution instead of quietly dropping out of the
    gate's located set — which is the failure mode the exception list was.
    """
    return f'lower "{control}" in the "{card}" card to clear this'


RERANKER_EXIT_HINT = _exit_hint("Cross-encoder reranker", "Embedder service")
CHUNKING_EXIT_HINT = _exit_hint("Per-turn embedding chunking", "Memory settings")
TEMPORAL_EXIT_HINT = _exit_hint("Time-window candidate filter", "Time-window recall")
RECALL_K_EXIT_HINT = _numeric_exit_hint("Recalled memories per request", "Recall & injection")
OVERFETCH_EXIT_HINT = _numeric_exit_hint("Recall over-fetch multiplier", "Recall & injection")
ADJUDICATOR_EXIT_HINT = _exit_hint("LLM dedup adjudicator", "Knowledge dedup")
KNOWN_FACTS_EXIT_HINT = _exit_hint("Known-facts block", "Extraction quality")
DEDUP_SWEEP_EXIT_HINT = _exit_hint("Retro dedup sweep", "Retro dedup sweep")


@dataclass(frozen=True, slots=True, kw_only=True)
class Knob:
    """One admin-tunable memory knob, as every site that mentions it must agree it is.

    *key* is the camelCase server-settings key; *settings_attr* the `MemorySettings` field whose
    env value is the default the resolver falls back to. *lo*/*hi* are ONE pair of numbers
    serving two roles that must never diverge: the resolver's clamp and the
    `MemorySettingsUpdate` ge/le. *merge* and *optional* name which resolver semantic the
    read site uses ("replace"/"max"; optional = a stored 0 is a real 0, i.e.
    optional_int_setting rather than int_setting).

    *tri_state* means `MEMORY_KNOB_DEFAULTS[key]` is `None` and the key is absent from
    `MEMORY_ENV_SEEDED` — the default for a new row, see the ``knob_registry`` docstring.
    *inert_reason* with *inert_unless* is the dependency hook: a knob that structurally cannot
    fire while another gate is off reports that reason additively in `settingStatus`. The gate
    names are the keys of `INERT_GATE_EXITS`; a knob inert under a DIFFERENT condition gets a new
    entry there plus the predicate for it, never a silent reuse of an existing one.

    *exit_key* names the control that CLEARS the inertness, and it is what makes the disable rule
    checkable instead of prose: the UI disables an inert control whenever that exit is itself
    a toggle, independently reachable regardless of which card renders it (retiring the
    earlier same-card carve-out); it stays writable, tooltip-only, only when
    the exit is a numeric setting this control's own disabled state could make practically
    unreachable (memoryRerankTopN vs memoryRecallK; memoryTemporalPool's coupled-product
    branch vs memoryRecallOverfetch). An inert reason with no declared exit is still the
    self-locking control that nearly shipped (inert because unset, unsettable because inert).
    Declared independently of *inert_unless* because a reason can also be computed at read
    time from a coupled settable knob (memoryRerankTopN's exit is memoryRecallK, and it
    declares no static reason at all).
    """

    key: str
    settings_attr: str
    kind: KnobKind
    lo: float | None = None
    hi: float | None = None
    merge: MergePolicy = "replace"
    optional: bool = False
    tri_state: bool = True
    inert_unless: str | None = None
    inert_reason: str | None = None
    exit_key: str | None = None

    def __post_init__(self) -> None:
        numeric = self.kind in ("int", "float")
        if numeric and (self.lo is None or self.hi is None):
            raise ValueError(f"{self.key}: a numeric knob must declare both lo and hi")
        if not numeric and (self.lo is not None or self.hi is not None):
            raise ValueError(f"{self.key}: a {self.kind} knob has no bounds to declare")
        if (self.inert_unless is None) != (self.inert_reason is None):
            raise ValueError(f"{self.key}: inert_unless and inert_reason go together")
        if self.inert_reason is not None and self.exit_key is None:
            raise ValueError(f"{self.key}: an inert_reason must name the exit_key that clears it")
        if self.inert_unless is not None and self.exit_key != INERT_GATE_EXITS.get(
            self.inert_unless
        ):
            raise ValueError(
                f"{self.key}: inert_unless={self.inert_unless!r} is cleared by "
                f"{INERT_GATE_EXITS.get(self.inert_unless)!r}, not by {self.exit_key!r} — a new "
                f"gate name needs an INERT_GATE_EXITS entry, not a hand-picked exit"
            )

    @property
    def env_var(self) -> str:
        """The env var whose value seeds this knob's default — shared/settings.py sets
        `env_prefix=""`, so pydantic-settings reads the field name uppercased."""
        return self.settings_attr.upper()
