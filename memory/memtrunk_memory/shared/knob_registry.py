"""Declarative descriptor registry for the admin-tunable memory knobs.

Promoting ONE knob to the Memory page touches five sites that nothing links together:
the `MemorySettings` field in memory/shared/settings.py, `MEMORY_KNOB_DEFAULTS` in memory/shared/knob_defaults.py,
`MemorySettingsUpdate` in the host application, `_MEMORY_SETTING_KEYS` in
memory/admin/settings_view.py, and the resolver call at the read site. Every skipped edit
fails SILENTLY: a key missing from `_MEMORY_SETTING_KEYS` is invisible to the settings
GET, the PUT response, the overview gates AND the audit diff, and a Pydantic
bound that disagrees with the resolver clamp either rejects a legal value or stores one
the resolver then quietly clamps away (both shapes of that bug have shipped before).

One row here is the shared identity those sites are checked against by
the host application's registry test — which is the actual fix: it converts each silent
skipped edit into a red test. The registry is NOT a code generator for four of the five
sites, deliberately:

  - `MEMORY_KNOB_DEFAULTS` stays hand-written, because
    `credentials/ -> memory/` is a forbidden edge and deriving it would mean
    inverting the dependency to remove a one-line edit. A gate asserts every row is
    keyed there, with `None` for a tri-state row.
  - `MemorySettingsUpdate` stays hand-written, because building ~60 fields through
    `create_model` makes the OpenAPI schema (and the module a reader opens to see what
    the PUT accepts) opaque. A gate asserts every row has a field whose ge/le equal the
    row's lo/hi exactly.
  - The resolver call stays hand-written, because each read site chooses its own helper
    and env default. A gate asserts every row's key is genuinely read through a resolver
    somewhere in the tree, and that a literal lo/hi at that call site matches the row.

`memory/admin/settings_view.MEMORY_SETTING_KEYS` IS derived from `KNOB_KEYS` (reached through
the memory/api.py facade like every other consumer), so that one edit is genuinely
eliminated rather than merely policed.

The module lives under memory/shared/ because the consumers that need `lo`/`hi`/the env
default are the resolver call sites in memory/retrieval|ingestion|injection, and those
may import `shared` (the layering DAG) — but not the host application's routes, config or
credentials layers.

TRI-STATE IS THE DEFAULT FOR EVERY NEW ROW, and `MEMORY_ENV_SEEDED` must gain no new members.
`knob_store.set_knobs` persists only the explicitly patched recognized keys, but a
PUT that carries an `MEMORY_ENV_SEEDED` key writes an explicit row for it at whatever that
process's env said at the time. `knob_store._normalize` then merges per key with the stored
row winning, so a later `.env` change is silently ignored forever — env seeding turns
into env freezing on first save. A tri-state row (`MEMORY_KNOB_DEFAULTS` default `None`,
resolved at the read site through int_setting/optional_int_setting against the live
`MemorySettings` value) is the only shape where "unset" survives that write, which is also
what keeps the eval harness's env sweeps honest (see the eval-interference gate).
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
    `MEMORY_ENV_SEEDED` — the default for a new row, see the module docstring. *inert_reason*
    with *inert_unless* is the dependency hook: a knob that structurally cannot fire while
    another gate is off reports that reason additively in `settingStatus`. The gate names
    are the keys of `INERT_GATE_EXITS`; a knob inert under a DIFFERENT condition gets a new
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


KNOBS: tuple[Knob, ...] = (
    Knob(
        key="memoryAgentReportedEnabled", settings_attr="memory_agent_reported_enabled", kind="bool"
    ),
    # The rerank pair. memoryRerankerEnabled is a BOOL over a str env field: the
    # resolver promotes as well as gates (env "none" + stored True -> "remote"), so its
    # env default is `memory_reranker_provider != "none"`, not the provider string.
    Knob(key="memoryRerankerEnabled", settings_attr="memory_reranker_provider", kind="bool"),
    Knob(
        key="memoryRerankMaxChars",
        settings_attr="memory_rerank_max_chars",
        kind="int",
        lo=0,
        hi=65536,
        inert_unless="reranker",
        inert_reason=(
            "the reranker is off, so get_reranker() returns None and this cap is never "
            f"applied — {RERANKER_EXIT_HINT}"
        ),
        exit_key="memoryRerankerEnabled",
    ),
    # Retrieval/injection shape. memoryMaxPerSession is the one optional row: its 0 means
    # "no cap", which int_setting's `admin or env_default` cannot represent.
    Knob(key="memoryRecallK", settings_attr="memory_recall_k", kind="int", lo=1, hi=200),
    Knob(
        key="memoryMaxPerSession",
        settings_attr="memory_max_per_session",
        kind="int",
        lo=0,
        hi=200,
        optional=True,
    ),
    Knob(
        key="memoryInjectionMaxChars",
        settings_attr="memory_injection_max_chars",
        kind="int",
        lo=1,
        hi=64_000,
    ),
    # Live-session awareness — a plain master-switch bool, same shape as
    # memoryKnownFactsEnabled/memoryDedupSweepEnabled below. Default OFF.
    Knob(
        key="memoryLiveSessionsEnabled", settings_attr="memory_live_sessions_enabled", kind="bool"
    ),
    # Injection-signal-scorer adaptive batch -- the outcome
    # scorer's own per-tick batch size, split out of periodic_prune_batch_size (a
    # shared knob documented for nine unrelated single-row DELETE sweepers) so a
    # failing batch degrades and retries instead of wedging the scorer at a fixed,
    # oversized size forever. Plain int_setting, not optional: 0 is illegal (lo=1),
    # so there is no meaningful stored 0 for optional semantics to protect. hi=5000
    # is a judgement-call ceiling, not a derived one.
    Knob(
        key="memoryInjectionSignalBatchSize",
        settings_attr="memory_injection_signal_batch_size",
        kind="int",
        lo=1,
        hi=5000,
    ),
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
    # Retrieval pool + budget shape. FIVE of the seven are optional=True, i.e. their
    # stored 0/0.0 is a value in its own right rather than "inherit the env default":
    # a recency prior of 0.0, complementarity off, no multi-hop cap swap, no query
    # char cap, no recall deadline. For the last three that 0 is ALSO the shipped env
    # default, so under int_setting/float_setting's `admin or env_default` an operator
    # who deliberately stored the shipped value would read back as never having set it.
    # The two plain rows have no such reading — a candidate pool or an over-fetch
    # multiplier of 0 retrieves nothing at all — so they keep the "replace" policy and
    # stay tri-state through it (`admin or env_default` with a None row is the env
    # default, which is exactly what tri-state means here).
    Knob(
        key="memoryRecallCandidates",
        settings_attr="memory_recall_candidates",
        kind="int",
        lo=1,
        hi=500,
    ),
    Knob(
        key="memoryRecallOverfetch",
        settings_attr="memory_recall_overfetch",
        kind="int",
        lo=1,
        hi=20,
    ),
    Knob(
        key="memoryRecencyWeight",
        settings_attr="memory_recency_weight",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    Knob(
        key="memoryRecencyHalfLifeHours",
        settings_attr="memory_recency_half_life_hours",
        kind="float",
        lo=0.0,
        hi=8760.0,
        optional=True,
    ),
    Knob(
        key="memoryRecallSuppressMinNeutral",
        settings_attr="memory_recall_suppress_min_neutral",
        kind="int",
        lo=0,
        hi=1000,
        optional=True,
    ),
    Knob(
        key="memoryComplementarityBeta",
        settings_attr="memory_complementarity_beta",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    Knob(
        key="memoryMultihopMaxPerSession",
        settings_attr="memory_multihop_max_per_session",
        kind="int",
        lo=0,
        hi=200,
        optional=True,
    ),
    Knob(
        key="memoryQueryMaxChars",
        settings_attr="memory_query_max_chars",
        kind="int",
        lo=0,
        hi=20_000,
        optional=True,
    ),
    Knob(
        key="memoryRecallDeadlineMs",
        settings_attr="memory_recall_deadline_ms",
        kind="int",
        lo=0,
        hi=60_000,
        optional=True,
    ),
    # The session-vote block plus the temporal k-boost. Both vote counters stop at 5
    # because the vote join reads a hardcoded rows[:3] / rows[:5] window, and 5 is the
    # widest of the two: no corpus can supply a 6th vote, so every value above it is one
    # behaviour wearing many numbers. Neither is bounded any TIGHTER, because usefulness
    # here is a property of the PAIR — at most window // min_votes sessions can qualify,
    # so a fan-out of 3 is inert at a threshold of 2 yet expands a third episode at a
    # threshold of 1 — and a flat hi would have to reject the working half. The coupled
    # predicate is enforced by a cross-field validator on MemorySettingsUpdate instead.
    # Both bounds encode today's window, not an intrinsic limit: parameterising the
    # window means moving them.
    Knob(key="memorySessionVote", settings_attr="memory_session_vote", kind="bool"),
    Knob(
        key="memorySessionVoteMin",
        settings_attr="memory_session_vote_min",
        kind="int",
        lo=1,
        hi=5,
    ),
    Knob(
        key="memorySessionVoteExtra",
        settings_attr="memory_session_vote_extra",
        kind="int",
        lo=1,
        hi=50,
    ),
    Knob(
        key="memorySessionVoteSessions",
        settings_attr="memory_session_vote_sessions",
        kind="int",
        lo=1,
        hi=5,
    ),
    # optional_int_setting, unlike the two vote counters above: its 0 means "no boost",
    # a value `admin or env_default` cannot express against a shipped default of 15.
    Knob(
        key="memoryTemporalKBoost",
        settings_attr="memory_temporal_k_boost",
        kind="int",
        lo=0,
        hi=200,
        optional=True,
    ),
    # The rerank-shape block. memoryRerankTopN keeps its FULL legal range and declares NO
    # inert_unless, for two independent reasons. It is not reranker-dependent: recall.py
    # derives target_n/pool_n/fetch_n and the rows[:target_n] cut from it, so it moves
    # retrieval depth with the reranker off. And its inert region — top_n <=
    # effective_recall_k(), because those two are combined with max() — is a function of
    # ANOTHER admin-settable knob over [1, 200], so no static hi can express it;
    # settings_view.setting_status reports it dynamically instead. Narrowing hi here would repeat
    # that class of defect exactly: a bound proved against a neighbour's assumed value becomes a
    # lie (a setting that cannot reach a value that works) the moment the neighbour moves.
    # It still declares an exit_key — the disable decision needs one whether the
    # reason is static or computed, and this knob's exit (memoryRecallK, on another card) is
    # precisely why its control must NOT be disabled while inert.
    Knob(
        key="memoryRerankTopN",
        settings_attr="memory_rerank_top_n",
        kind="int",
        lo=1,
        hi=500,
        exit_key="memoryRecallK",
    ),
    # The three knobs that ARE reachable only through the cross-encoder, so each declares
    # inert_unless="reranker". optional_int_setting on the summary cap: its 0 means "no
    # summary cap" AND is the shipped env default, so `admin or env_default` could never
    # read the choice back.
    Knob(
        key="memoryRerankSummaryMaxChars",
        settings_attr="memory_rerank_summary_max_chars",
        kind="int",
        lo=0,
        hi=65536,
        optional=True,
        inert_unless="reranker",
        inert_reason=(
            "the reranker is off, so rerank_rows returns early and this scoring-only cap on "
            f"digest rows is never applied — {RERANKER_EXIT_HINT}"
        ),
        exit_key="memoryRerankerEnabled",
    ),
    Knob(
        key="memoryRerankSummaryFirstSentence",
        settings_attr="memory_rerank_summary_first_sentence",
        kind="bool",
        inert_unless="reranker",
        inert_reason=(
            "the reranker is off, so rerank_rows returns early and no digest row is ever "
            f"reduced to its lead sentence for scoring — {RERANKER_EXIT_HINT}"
        ),
        exit_key="memoryRerankerEnabled",
    ),
    Knob(
        key="memoryRerankChunkAware",
        settings_attr="memory_rerank_chunk_aware",
        kind="bool",
        inert_unless="reranker",
        inert_reason=(
            "the reranker is off, so the chunk text this would substitute reaches no scorer — "
            "recall still passes the chunk map, and rerank_rows returns before reading it; "
            f"{RERANKER_EXIT_HINT}"
        ),
        exit_key="memoryRerankerEnabled",
    ),
    # The dedup ladder, known-facts block, quality gate and retro sweep. Every
    # numeric row is optional=True: each one's 0/0.0 is an operator choice with its own
    # meaning (no known facts, no sweep spend, fold everything, retrieve everything), and
    # for the ratio rows 0.0 is reachable only because lo/hi are ALSO the resolver clamp —
    # the Pydantic bound cannot be stricter than the clamp without recreating the
    # "rejects a legal value" bug. What actually stops a blackhole combination is
    # MemorySettingsUpdate._dedup_thresholds_stay_ordered (floor <= ceiling), which is a
    # cross-field invariant no per-field lo/hi can express.
    #
    # FIVE of the block's rows carry a dependency gate, and each membership was decided by
    # EXECUTING the read site rather than by reading the knob's name or copying a neighbour:
    # a false "currently inert" is operator-facing misinformation, and the four
    # rows below that look gated and are NOT are exactly where the name would have lied.
    #
    #   - memoryDedupCandidateFloor and memorySemanticDuplicateCeiling are NOT
    #     adjudicator-gated ("cosine generates candidates only; it never
    #     decides"). Both are read unconditionally at the top of ingest_facts and consumed by
    #     the band-1 verbatim fold, which needs no LLM at all — executed with the
    #     adjudicator off, a ceiling of 0.90 folds the pair the 0.999 one inserts.
    #   - memoryDedupCandidatesPerFact is NOT adjudicator-gated either, for a subtler reason:
    #     it is the `limit` of the SAME candidate query, and with the adjudicator off that
    #     query still runs and still hands its rows to _verbatim_match. Widening the window
    #     genuinely changes the fold — leg 1 is an exact-identity scan over
    #     (*candidates, *existing), `existing` is tier=='semantic' only, and
    #     nearest_semantic_facts is cross-tier, so a procedural row restating the claim is
    #     reachable ONLY through the window this knob bounds.
    #   - memoryFactQualityGateEnabled is a gate, not a gated row.
    Knob(
        key="memoryDedupCandidateFloor",
        settings_attr="memory_dedup_candidate_floor",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    Knob(
        key="memoryDedupAdjudicatorEnabled",
        settings_attr="memory_dedup_adjudicator_enabled",
        kind="bool",
    ),
    # The only knob of the ladder the adjudicator gate really does silence. Its ingest read
    # sits inside _resolve, which adjudicate reaches only past `if not adjudicator_enabled():
    # return _distinct_batch(...)`; the retro sweep's second read survives that gate but
    # cannot matter, because a fail-open batch is DISTINCT with ref None and the bar is
    # compared only inside the DUPLICATE branch that ref never reaches (executed: the sweep
    # report is identical at bar 0.0 and 1.0 with the adjudicator off).
    Knob(
        key="memoryDedupAdjudicatorConfidenceBar",
        settings_attr="memory_dedup_adjudicator_confidence_bar",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
        inert_unless="adjudicator",
        inert_reason=(
            "the adjudicator is off, so every claim resolves to a fail-open DISTINCT and no "
            "verdict is ever scored against this bar — the retro sweep still reads it, and a "
            f"DISTINCT verdict reaches no branch that compares it; {ADJUDICATOR_EXIT_HINT}"
        ),
        exit_key="memoryDedupAdjudicatorEnabled",
    ),
    Knob(
        key="memoryDedupCandidatesPerFact",
        settings_attr="memory_dedup_candidates_per_fact",
        kind="int",
        lo=1,
        hi=25,
        optional=True,
    ),
    Knob(key="memoryKnownFactsEnabled", settings_attr="memory_known_facts_enabled", kind="bool"),
    # Both shape a block that does not exist while the gate is off, but by different routes,
    # so their reasons say different things. The width is never read at all —
    # _known_facts_for_digest returns [] on the line above it. The budget IS read on every
    # digest, because _known_facts_block is called unconditionally; it just has nothing to
    # measure, so every value renders the same empty string (executed at 0 and 40000).
    Knob(
        key="memoryKnownFactsK",
        settings_attr="memory_known_facts_k",
        kind="int",
        lo=0,
        hi=100,
        optional=True,
        inert_unless="knownFacts",
        inert_reason=(
            "the known-facts block is off, so the digest lookup returns before this many stored "
            f"claims are ever retrieved — {KNOWN_FACTS_EXIT_HINT}"
        ),
        exit_key="memoryKnownFactsEnabled",
    ),
    Knob(
        key="memoryKnownFactsMaxChars",
        settings_attr="memory_known_facts_max_chars",
        kind="int",
        lo=0,
        hi=40_000,
        optional=True,
        inert_unless="knownFacts",
        inert_reason=(
            "the known-facts block is off, so no stored claim reaches the digest prompt for this "
            f"budget to trim — every value renders the same empty block; {KNOWN_FACTS_EXIT_HINT}"
        ),
        exit_key="memoryKnownFactsEnabled",
    ),
    Knob(
        key="memoryFactQualityGateEnabled",
        settings_attr="memory_fact_quality_gate_enabled",
        kind="bool",
    ),
    # Declares no inert_unless: like memoryKnownFactsEnabled it shapes the digest
    # prompt, and the digest-only gates in this file have never claimed
    # memoryConsolidationEnabled as an inertness condition — a knob whose whole subsystem is
    # off is not the "configured-but-inert" class INERT_GATE_EXITS exists to name.
    Knob(
        key="memoryDigestPitfallEnabled",
        settings_attr="memory_digest_pitfall_enabled",
        kind="bool",
    ),
    Knob(key="memoryDedupSweepEnabled", settings_attr="memory_dedup_sweep_enabled", kind="bool"),
    # The cleanest of the three gates: run_dedup_sweep is the sole caller of every read site
    # of both knobs, and it returns the disabled report before either is resolved — so with
    # the sweep off (an operator's choice, since the shipped default is on) neither is READ,
    # let alone applied.
    Knob(
        key="memoryDedupSweepMaxClustersPerCall",
        settings_attr="memory_dedup_sweep_max_clusters_per_call",
        kind="int",
        lo=1,
        hi=200,
        optional=True,
        inert_unless="dedupSweep",
        inert_reason=(
            "the retro sweep is off, so it returns before collecting a single cluster and this "
            f"per-call cap bounds nothing — {DEDUP_SWEEP_EXIT_HINT}"
        ),
        exit_key="memoryDedupSweepEnabled",
    ),
    Knob(
        key="memoryDedupSweepDailySpendCapUsd",
        settings_attr="memory_dedup_sweep_daily_spend_cap_usd",
        kind="float",
        lo=0.0,
        hi=1_000_000.0,
        optional=True,
        inert_unless="dedupSweep",
        inert_reason=(
            "the retro sweep is off, so it adjudicates nothing and spends nothing — there is no "
            f"daily total for this cap to stop — {DEDUP_SWEEP_EXIT_HINT}"
        ),
        exit_key="memoryDedupSweepEnabled",
    ),
    Knob(
        key="memorySemanticDuplicateCeiling",
        settings_attr="memory_semantic_duplicate_ceiling",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    # The chunk-retrieval block. The two recall-leg knobs are the first rows to carry the
    # "chunking" gate: both reads sit PAST recall._dense_leg's `if not chunking_enabled():
    # return hits, {}`, so at the shipped default (chunking off) neither can move a single
    # candidate — the configured-but-inert class INERT_GATE_EXITS exists to name. Their exit is
    # memoryChunkingEnabled, a residual key rather than a registry row, which is why
    # exit_key is checked against the exposed setting keys and not against KNOB_KEYS.
    #
    # memoryChunkRecallFanout is int_setting: it is a Postgres-only `LIMIT :fanout` on the
    # inner chunk scan, so 0 fetches no chunk rows at all — the same nothing that turning
    # chunking off already expresses, hence no meaning of its own and lo=1. hi is generous
    # because the clamp binds the env default too, and the pool is deliberately wider than
    # memory_recall_candidates (many chunks can belong to few memories).
    Knob(
        key="memoryChunkRecallFanout",
        settings_attr="memory_chunk_recall_fanout",
        kind="int",
        lo=1,
        hi=2000,
        inert_unless="chunking",
        inert_reason=(
            "chunking is off, so recall's chunk dense leg returns before this fan-out is passed "
            f"to dense_search_chunks — no chunk row is scored at all; {CHUNKING_EXIT_HINT}"
        ),
        exit_key="memoryChunkingEnabled",
    ),
    # optional_float_setting, verified by running _merge_dense_hits across the range rather
    # than argued: 1.0 / 0.85 / 0.70 / 0.55 / 0.0 each produce a DIFFERENT merged pool, and
    # 0.0 is a setting of its own — every chunk similarity collapses to 0.0, so no chunk can
    # ever outrank a parent hit and chunk-only candidates sort to the bottom. Against a
    # shipped env default of 0.70, float_setting's `admin or env_default` would read that
    # stored 0.0 straight back as 0.70, i.e. the operator could never reach the value. lo=0.0
    # for the same reason. (0.0 does NOT drop chunk candidates from the pool — they still
    # occupy slots and still populate the rerank chunk map; only their ranking weight goes.)
    Knob(
        key="memoryChunkRecallDiscount",
        settings_attr="memory_chunk_recall_discount",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
        inert_unless="chunking",
        inert_reason=(
            "chunking is off, so recall's chunk dense leg returns before any chunk similarity "
            f"exists for this multiplier to discount — {CHUNKING_EXIT_HINT}"
        ),
        exit_key="memoryChunkingEnabled",
    ),
    # The one row in this block read OUTSIDE memory/: the host application's doc-harvest
    # recorder resolves it through memory.api (the only memory/ name that module may import),
    # which is why the resolver itself lives in memory/shared/chunking.py. int_setting with
    # lo=1, and here the bound is a hang guard rather than a preference: chunk_markdown's
    # `while len(paragraph) > max_chars: paragraph = paragraph[max_chars:]` does not terminate
    # at 0 (verified by execution, not by reading). NO inert_unless — doc harvest is gated by
    # sessionContentCaptureEnabled AND a per-user opt-in, so there is no global predicate
    # settingStatus could evaluate honestly (membership is a claim about
    # behaviour).
    Knob(
        key="memoryKnowledgeChunkChars",
        settings_attr="memory_knowledge_chunk_chars",
        kind="int",
        lo=1,
        hi=100_000,
    ),
    # The temporal-filter block. The bool is the gate the other two sit behind, so
    # it carries the THIRD dependency name in INERT_GATE_EXITS; its own stored False is a
    # legitimate configuration (bool_setting's strict-identity read gives it its own meaning),
    # not a destructive zero.
    Knob(key="memoryTemporalFilter", settings_attr="memory_temporal_filter", kind="bool"),
    # The coupled case with THREE composing dependencies. The read site is
    # `pool_n = max(target_n, pool)` feeding `fetch_n = max(pool_n, target_n * overfetch)`
    # with `target_n = max(rerank_top_n, recall_k)`, so this knob changes the fetch only once
    # it exceeds `max(rerank_top_n, recall_k) * recall_overfetch` — a product of three
    # admin-settable knobs, verified by executing _recall_candidates over a 4-axis grid rather
    # than argued. Hence the FULL [1, 2000] and a dynamic reason in
    # settings_view.setting_status, exactly as memoryRerankTopN: a hi (or a lo above 1) narrowed to
    # the product would be a bound proved against three neighbours' assumed values.
    #
    # exit_key is memoryRecallOverfetch, chosen among the three because it is the only one an
    # operator can lower for free: recall_k is how many memories the model actually sees,
    # rerank_top_n is invisible to the product whenever it sits below recall_k (so it clears
    # nothing in exactly that region), and the over-fetch is a pure
    # multiplier whose whole job is fetch depth. That exit holds for the COUPLED condition only:
    # this knob is also inert while the temporal filter is off, and then the exit is the filter
    # toggle itself — so the exit is condition-dependent and settings_view.setting_status emits the
    # one matching the ACTIVE condition rather than this row's value. The coupled reason reaches
    # it through OVERFETCH_EXIT_HINT (a numeric exit cannot be "turned on"), which is the second
    # clause shape rather than a key spelled into operator prose.
    Knob(
        key="memoryTemporalPool",
        settings_attr="memory_temporal_pool",
        kind="int",
        lo=1,
        hi=2000,
        exit_key="memoryRecallOverfetch",
    ),
    # int_setting with a PROVED lo: `if len(in_window) >= this` is unconditionally true at 0,
    # so the branch substitutes the EMPTY in-window set and recall returns nothing whenever a
    # window parses and nothing falls inside it. Destructive, not meaningful — the opposite
    # verdict from the five optional_* rows, whose stored 0 had to survive the
    # resolver. hi is the arithmetic ceiling of the fetch itself (see the resolver docstring),
    # above which the threshold is unreachable for any corpus.
    Knob(
        key="memoryTemporalMinResults",
        settings_attr="memory_temporal_min_results",
        kind="int",
        lo=1,
        hi=10_000,
        inert_unless="temporal",
        inert_reason=(
            "the temporal candidate filter is off, so no query time window is ever parsed and "
            f"the in-window fallback this threshold governs is never evaluated — {TEMPORAL_EXIT_HINT}"
        ),
        exit_key="memoryTemporalFilter",
    ),
    # The decay/access-scoring block: three knobs promoted straight from env-only
    # settings, none of them gated (tri_state=True, no inert_unless). All three are the
    # MEANINGFUL half of the zero axis — each read site treats <= 0 as "feature off"
    # on purpose (recall.py's `if access_weight > 0.0`, consolidation.py's
    # `... if grace_days > 0 else None`, and consolidation.py's `if every_n > 0 and
    # _tick_count % every_n == 0`) — so every one of them is optional_* with lo=0. A plain
    # int/float_setting lo>=1 here would make a stored 0 unrepresentable, and for the tick
    # cadence it would silently invert the very guard that also protects the modulo from a
    # ZeroDivisionError.
    #
    # hi=1.0 mirrors memoryRecencyWeight: _access_strength() (time_aware.py) is bounded
    # [0, 1] by construction, so the weighted term it multiplies can never itself exceed 1.0.
    Knob(
        key="memoryRowClassRawWeight",
        settings_attr="memory_row_class_raw_weight",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    Knob(
        key="memoryRowClassDocWeight",
        settings_attr="memory_row_class_doc_weight",
        kind="float",
        lo=1.0,
        hi=3.0,
        optional=True,
    ),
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
    # hi=1_000_000 is a judgement call mirroring memoryDedupSweepDailySpendCapUsd's own
    # generous ceiling: there's no structural cap on a tick-cadence divisor either, and one
    # sweep every ~2 years at a 15-minute tick is already past any real deployment's horizon.
    Knob(
        key="memoryDecayEveryNTicks",
        settings_attr="memory_decay_every_n_ticks",
        kind="int",
        lo=0,
        hi=1_000_000,
        optional=True,
    ),
    # Doc-capture size/count promotion: two knobs promoted straight from env-only settings
    # (the host application's extract_doc_events), the DESTRUCTIVE half of the zero
    # axis — unlike the decay/access-scoring block above, neither read site treats 0 as "off";
    # a 0 byte cap or a 0 docs-per-request cap is pure silent data loss (verified by
    # execution, not by reading: extract_doc_events(body) returns [] at cap=0 and the
    # harvested doc(s) unchanged at the shipped default, for both knobs). Both are therefore plain
    # int_setting, not optional_int_setting, each its own resolver in
    # memory/shared/doc_capture.py (not combined — this suite's bound-matching gate scans
    # literal lo=/hi= per call site). NO inert_unless, matching memoryKnowledgeChunkChars
    # above: doc harvest is gated by sessionContentCaptureEnabled AND a per-user opt-in, so
    # there is no single global predicate settingStatus could evaluate honestly.
    Knob(
        key="memoryDocCaptureMaxDocBytes",
        settings_attr="memory_doc_capture_max_doc_bytes",
        kind="int",
        lo=1,
        hi=5_000_000,
    ),
    Knob(
        key="memoryDocCaptureMaxDocsPerRequest",
        settings_attr="memory_doc_capture_max_docs_per_request",
        kind="int",
        lo=1,
        hi=200,
    ),
    # memoryReembedStallWarnTicks: the optional shape
    # (optional_int_setting), not a plain int_setting — lo=0 is DERIVED, not "unset":
    # both enrichment.py read sites (_note_reembed_stall, _note_chunk_backfill_stall)
    # guard with `if threshold > 0`, so a stored 0 is the operator's real "never warn,"
    # which only optional_int_setting's zero-is-meaningful semantics can represent.
    # hi=1_000_000 is an UNPROVED judgement call mirroring memoryDecayEveryNTicks's
    # identical ceiling above: no structural cap on a tick-cadence divisor either. Both
    # sites deliberately share this one threshold because both gauge the same
    # failure shape — effective_reembed_stall_warn_ticks() in
    # memory/ingestion/enrichment.py is their single resolver.
    Knob(
        key="memoryReembedStallWarnTicks",
        settings_attr="memory_reembed_stall_warn_ticks",
        kind="int",
        lo=0,
        hi=1_000_000,
        optional=True,
    ),
    # memoryEmbedderEnabled: the same BOOL-over-str-env shape as memoryRerankerEnabled
    # above (settings_attr is the embedding provider string, not a bool field). Its
    # resolver, effective_embedder_provider() in memory/clients/embedder_client.py,
    # mirrors effective_reranker_provider() line for line. Joins _SIDECAR_CONNECTION_KEYS
    # (in the host application) for the same reason memoryRerankerEnabled does:
    # get_embedder() is a lazy singleton guarded by _embedder_loaded and cached for the
    # process lifetime, so the toggle would otherwise be inert until redeploy.
    Knob(key="memoryEmbedderEnabled", settings_attr="memory_embedding_provider", kind="bool"),
    # The enrichment priority lane's two parameters. Neither carries an
    # inert_unless: the lane is gated by memoryEnrichmentEnabled like the whole worker, and
    # a knob inert only because its own worker is off is inert the way every enrichment knob
    # is, which is not a dependency settingStatus should report.
    #
    # memoryEnrichmentLiveSharePct is optional (optional_int_setting): lo=0 is DERIVED, a
    # real "turn the lane off and drain pure FIFO" that int_setting's `admin or env_default`
    # would read as unset. hi=90 is derived too, not a preference — it is what keeps the
    # backlog's reserved remainder non-empty at EVERY storable value, which is the whole
    # guarantee the split exists for; 100 would let a busy hour starve backfill outright.
    Knob(
        key="memoryEnrichmentLiveSharePct",
        settings_attr="memory_enrichment_live_share_pct",
        kind="int",
        lo=0,
        hi=90,
        optional=True,
    ),
    # The shortest captured turn still promoted into a memory, applied
    # in BOTH enrichment selection legs. No inert_unless for the same reason as its
    # neighbours: it is gated by memoryEnrichmentEnabled like the whole worker.
    #
    # optional (optional_int_setting): 0 is a real "keep every turn" that int_setting's
    # `admin or env_default` would read back as the default. hi=1000 is a guard, not a
    # preference — a floor above a few hundred characters would discard ordinary turns
    # wholesale, and there is no operator intent this side of it worth reaching from the UI.
    Knob(
        key="memoryMinContentChars",
        settings_attr="memory_min_content_chars",
        kind="int",
        lo=0,
        hi=1_000,
        optional=True,
    ),
    # memoryEnrichmentLiveWindowSec is a PLAIN int_setting, unlike its neighbour: lo=2 (the
    # recorder's usageFlushMs debounce — a window shorter than the debounce cannot see a
    # committed turn) makes 0 unstorable, so there is no meaningful stored zero for the
    # optional semantics to protect. hi=900 is the one bound doing safety work: the liveness
    # query is Index-Scan-served for seconds-to-minutes windows and degrades to a Seq Scan
    # at a window of days, and a whole-table read on the worker's hot path hits the memory
    # pool's statement_timeout — so the UI must not be able to reach that region at all.
    Knob(
        key="memoryEnrichmentLiveWindowSec",
        settings_attr="memory_enrichment_live_window_sec",
        kind="int",
        lo=2,
        hi=900,
    ),
    # The live-session consolidation trigger's char leg, and the ONLY row this
    # feature adds: its companion turn threshold is derived from digestChunkTurns at the
    # read site, because the cost case for consolidating a live session IS "one window ==
    # one chunk == one LLM call" and a second knob is a knob that can be set to contradict
    # the invariant that justifies the feature (effective_heartbeat_cutoff_sec's precedent).
    #
    # optional (optional_int_setting): lo=0 is a real "turn the size trigger off, drain
    # idle-only", the feature's kill switch, which int_setting's `admin or env_default`
    # would read as unset. hi=500_000 is deliberately NOT a restatement of the 100_000
    # default — widening a pathology guard is a legitimate operator choice, and digestMaxTurns
    # plus the summarizer's 400/413 skip still backstop overflow above it. No inert_unless:
    # the trigger is gated by memoryConsolidationEnabled like the whole worker, which is not
    # a dependency settingStatus should report.
    Knob(
        key="memoryConsolidationWindowChars",
        settings_attr="memory_consolidation_window_chars",
        kind="int",
        lo=0,
        hi=500_000,
        optional=True,
    ),
    # The digest map step's per-call CHARACTER budget, which replaced the per-turn
    # 4,000-char truncation. Plain int_setting, not optional: a 0 budget is not a kill switch
    # here but a packer that emits one turn per call, so there is no stored 0 worth
    # preserving. lo=65_536 is session_content_max_bytes — one maximum-size turn must fit;
    # hi=480_000 is 2x the default (~120k tokens), headroom for a wider-context model rather
    # than a restatement of the default, with digestMaxTurns and the 400/413 skip still
    # backstopping overflow above it. No inert_unless: it binds whenever an LLM summarizer
    # runs at all.
    Knob(
        key="digestChunkChars",
        settings_attr="memory_digest_chunk_chars",
        kind="int",
        lo=65_536,
        hi=480_000,
    ),
    # The synthesis tier's switch. Its MODEL is not a knob at all: it is resolved
    # per task from user_summarizer_config, the same (userId, task, ordinal) chain digest /
    # facts / procedures / adjudicator already resolve through, so choosing a better model
    # for synthesis is config rather than a setting. No inert_unless: like the live-session trigger
    # it is gated by memoryConsolidationEnabled, which is the worker's own switch and
    # not a dependency settingStatus should report.
    Knob(key="memorySynthesisEnabled", settings_attr="memory_synthesis_enabled", kind="bool"),
    # Weighted concurrent embedder routing: the EMA smoothing factor for the
    # PER-ENDPOINT adaptive weight memory/clients/embedder_weights.py derives from
    # observed real call latency (used only for an endpoint carrying no admin-pinned
    # `weight` of its own). Plain float_setting, not optional: 0.0 is out of range
    # anyway (lo=0.01 excludes it) rather than a distinguished "off" state a resolver
    # needs to special-case — every value in [lo, hi] is a legitimate smoothing choice,
    # unlike the ratio knobs elsewhere in this file whose 0.0 means something specific.
    # No inert_unless: it is read on every embed/rerank call the router makes, whenever
    # 2+ endpoints are configured, independent of any other gate.
    Knob(
        key="memoryEmbedderAdaptiveWeightSmoothing",
        settings_attr="memory_embedder_adaptive_weight_smoothing",
        kind="float",
        lo=0.01,
        hi=1.0,
    ),
    # Promoted from env-only. The first six are tri-state like every other row; no row here
    # declares inert_unless, because none sits behind a gate settingStatus could evaluate.
    #
    # memoryMmrLambda is optional_float_setting: 0.0 is both the shipped default and the real
    # "MMR off" value, which float_setting's `admin or env_default` could never store back.
    Knob(
        key="memoryMmrLambda",
        settings_attr="memory_mmr_lambda",
        kind="float",
        lo=0.0,
        hi=1.0,
        optional=True,
    ),
    # lo=1 / hi=1000 is pgvector's own accepted hnsw.ef_search range: Postgres rejects a value
    # outside it inside the savepoint on every recall, which leaves the scan silently untuned.
    Knob(
        key="memoryHnswEfSearch",
        settings_attr="memory_hnsw_ef_search",
        kind="int",
        lo=1,
        hi=1000,
    ),
    # A closed string set, so the bound is the Literal on MemorySettingsUpdate and the
    # HNSW_ITERATIVE_SCAN_MODES whitelist at the SET LOCAL interpolation site rather than lo/hi.
    Knob(key="memoryHnswIterativeScan", settings_attr="memory_hnsw_iterative_scan", kind="str"),
    # A closed string set, bound by the Literal on MemorySettingsUpdate. The resolver
    # effective_packer_mode() falls back to the env default for any other stored value.
    Knob(key="memoryPackerMode", settings_attr="memory_packer_mode", kind="str"),
    # lo=100 keeps a digest title-sized at minimum; a 0 budget would store the empty string.
    Knob(
        key="memorySummaryMaxChars",
        settings_attr="memory_summary_max_chars",
        kind="int",
        lo=100,
        hi=20_000,
    ),
    Knob(
        key="memoryContaminationShadowEnabled",
        settings_attr="memory_contamination_shadow_enabled",
        kind="bool",
    ),
    # Worker tick cadences. lo>0 is load-bearing: run_periodic sleeps interval() between
    # ticks, so a 0 would spin. An env value <= 0 stays the hard off switch and is answered
    # before the clamp (see the two effective_* resolvers).
    Knob(
        key="memoryInjectionSignalScanIntervalSec",
        settings_attr="memory_injection_signal_scan_interval_sec",
        kind="int",
        lo=5,
        hi=86_400,
    ),
    Knob(
        key="memoryInjectionEventSweepIntervalSec",
        settings_attr="memory_injection_event_sweep_interval_sec",
        kind="int",
        lo=60,
        hi=86_400,
    ),
)

KNOBS_BY_KEY: dict[str, Knob] = {knob.key: knob for knob in KNOBS}
KNOB_KEYS: tuple[str, ...] = tuple(knob.key for knob in KNOBS)
TRI_STATE_KEYS: frozenset[str] = frozenset(knob.key for knob in KNOBS if knob.tri_state)

__all__ = [
    "CHUNKING_EXIT_HINT",
    "INERT_GATE_EXITS",
    "OVERFETCH_EXIT_HINT",
    "RECALL_K_EXIT_HINT",
    "RERANKER_EXIT_HINT",
    "TEMPORAL_EXIT_HINT",
    "KNOBS",
    "KNOBS_BY_KEY",
    "KNOB_KEYS",
    "TRI_STATE_KEYS",
    "Knob",
    "KnobKind",
]
