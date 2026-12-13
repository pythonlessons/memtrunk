"""The console view of the memory knobs: which keys the settings page exposes, the per-setting
status (effective value, inherited-or-pinned, inert reason) and the embedder-health projection.

Every key here lives in the memory knob store, so one snapshot answers the whole page. The
gateway reaches this only through the admin operations and ``memory.api``.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from ..clients.embedder_client import (
    effective_embedder_endpoints,
    effective_embedder_provider,
    effective_reranker_provider,
)
from ..clients.embedder_weights import adaptive_weight, effective_embedder_adaptive_weight_smoothing
from ..ingestion.adjudicator import (
    adjudicator_enabled,
    effective_adjudicator_confidence_bar,
    effective_dedup_candidate_floor,
    effective_semantic_duplicate_ceiling,
)
from ..ingestion.agent_report import enabled as agent_report_enabled
from ..ingestion.consolidation import (
    contamination_shadow_enabled,
    effective_consolidation_window_chars,
    effective_decay_access_grace_days,
    effective_decay_every_n_ticks,
    effective_known_facts_k,
    fact_quality_gate_enabled,
    known_facts_enabled,
    synthesis_enabled,
)
from ..ingestion.dedup_sweep import (
    effective_sweep_max_clusters,
    effective_sweep_spend_cap_usd,
    sweep_enabled,
)
from ..ingestion.enrichment import (
    effective_live_share_pct,
    effective_live_window_sec,
    effective_min_content_chars,
    effective_reembed_stall_warn_ticks,
    effective_throttle_ms,
)
from ..ingestion.ingest_plan import effective_dedup_candidates_per_fact
from ..ingestion.summarizer import (
    effective_digest_chunk_chars,
    effective_digest_pitfall_enabled,
    effective_known_facts_max_chars,
    effective_summary_max_chars,
)
from ..injection.injection import effective_injection_max_chars
from ..injection.live_sessions import memory_live_sessions_enabled
from ..injection.loop_reading import loop_reading_enabled
from ..injection.pack_density import effective_packer_mode
from ..observability.injection_signal_worker import (
    effective_injection_signal_batch_size,
    effective_injection_signal_scan_interval_sec,
)
from ..repositories.embedder_health import list_all as embedder_health_list_all
from ..repositories.session_memory import effective_hnsw_ef_search, effective_hnsw_iterative_scan
from ..retrieval.query_construction import effective_query_max_chars
from ..retrieval.recall import (
    effective_access_weight,
    effective_chunk_recall_discount,
    effective_chunk_recall_fanout,
    effective_complementarity_beta,
    effective_max_per_session,
    effective_mmr_lambda,
    effective_multihop_max_per_session,
    effective_recall_candidates,
    effective_recall_k,
    effective_recall_overfetch,
    effective_recency_half_life_hours,
    effective_recency_weight,
    effective_rerank_top_n,
    effective_row_class_doc_weight,
    effective_row_class_raw_weight,
    effective_session_vote,
    effective_session_vote_extra,
    effective_session_vote_min,
    effective_session_vote_sessions,
    effective_temporal_filter,
    effective_temporal_k_boost,
    effective_temporal_min_results,
    effective_temporal_pool,
)
from ..retrieval.rerank import (
    effective_rerank_chunk_aware,
    effective_rerank_max_chars,
    effective_rerank_summary_first_sentence,
    effective_rerank_summary_max_chars,
)
from ..shared import extensions
from ..shared.chunking import chunking_enabled, effective_knowledge_chunk_chars
from ..shared.doc_capture import (
    effective_doc_capture_max_doc_bytes,
    effective_doc_capture_max_docs_per_request,
)
from ..shared.knob_registry import (
    INERT_GATE_EXITS,
    KNOBS_BY_KEY,
    KNOB_KEYS,
    OVERFETCH_EXIT_HINT,
    RECALL_K_EXIT_HINT,
    TEMPORAL_EXIT_HINT,
)
from ..shared.recall_suppression import effective_recall_suppress_min_neutral
from ..shared.runtime_config import (
    agent_report_facts_enabled,
    archive_export_enabled,
    effective_injection_event_sweep_interval_sec,
    effective_recall_deadline_ms,
    get_settings,
    inactive_retention_days,
    inblock_dedup_threshold,
    retention_action,
    subagent_turn_facts_mode,
    subagent_turn_facts_on_share_pct,
    subagent_turn_facts_spend_share_pct,
    subagent_turn_facts_user_ids,
)


def masked_embedder_endpoints(raw: list[Any] | None) -> list[dict[str, Any]]:
    """{url, weight, authTokenSet} per configured entry — every entry's token masked
    to a boolean, never the raw value. weight is echoed VERBATIM (never a
    secret): the admin-pinned value, or None meaning this endpoint draws its
    share from the adaptive per-process latency signal
    (memory/clients/embedder_weights.py) instead. priority is retired along
    with the strict-order failover it described — routing is weighted-
    concurrent now, so list order carries no ranking meaning to restate.

    Shared by the settings-view projection (memory_settings_view, read by GET
    .../settings and GET .../overview alike) and the audit before/after
    (memory/admin/settings.py's put_settings) — one projection, so the
    two can never drift apart and an admin's audit trail stays USEFUL (which
    urls/weights changed) without ever holding a token.
    """
    return [
        {
            "url": entry["url"],
            "weight": entry.get("weight"),
            "authTokenSet": bool(entry.get("authToken")),
        }
        for entry in raw or []
        if isinstance(entry, dict) and entry.get("url")
    ]


# Keys that predate the knob registry. Kept as an explicit tuple rather than
# folded into the registry: migrating a key here into a registry row is a per-key step
# with its own gates (a resolver call site, matching bounds, a settingStatus entry), so
# it happens knob by knob — listing it there without a row would silently drop it from
# the settings GET, the PUT response, the overview gates AND the audit changed_keys
# filter. Every entry that still names a live `Settings` field is ratcheted by
# the host application's knob-registry test (its _PRE_REGISTRY_KEYS), which only ever
# shrinks.
RESIDUAL_SETTING_KEYS = (
    "memoryEnrichmentEnabled",
    "memoryChunkingEnabled",
    "memoryInjectionEnabled",
    "memoryConsolidationEnabled",
    "memoryCrossProject",
    "memoryAdminAccess",
    "memoryProjectSharingEnabled",
    "memoryLoopReadingEnabled",
    "memoryLoopReadingMaxHops",
    "memoryLoopSentinelWindowChars",
    "memoryLoopSentinelWindowMs",
    # Placement A/B for the memory-mechanism note. A pure DB boolean with no
    # Settings field, so residual by construction like memoryAdminAccess.
    "memoryMechanismNoteInSystem",
    # The proxy-hosted memory_search tool toggle. A pure DB boolean with no
    # Settings field, so residual by construction like memoryMechanismNoteInSystem above.
    "memorySearchToolEnabled",
    "memoryLedgerEnabled",
    "memoryLedgerMaxEntries",
    "memoryLedgerIdleMinutes",
    "memoryRetentionDays",
    "memoryRetentionMode",
    # The archive of expired memories. Pure DB switches like memoryRetentionDays above.
    "memoryRetentionAction",
    "memoryInactiveRetentionDays",
    "memoryArchiveExportEnabled",
    "memoryAgentReportFactsEnabled",
    # The subagent turn-facts stage: four pure DB keys with no Settings field.
    "memorySubagentTurnFactsMode",
    "memorySubagentTurnFactsUserIds",
    "memorySubagentTurnFactsSpendSharePct",
    "memorySubagentTurnFactsOnSharePct",
    # Memory-injection-quality instrument: retention window for the
    # append-only per-injection event record. Pure DB switch like memoryRetentionDays
    # above (no Settings field of its own — only the sweeper's INTERVAL,
    # memory_injection_event_sweep_interval_sec, has one, and that is a different
    # key), so it is outside knob_registry's scope entirely.
    "memoryInjectionEventRetentionDays",
    # Age window for the capture inbox. Read raw from the knob snapshot by the enrichment
    # sweep, with no Settings field, so residual like memoryInjectionEventRetentionDays.
    "memoryCaptureRetentionDays",
    "memoryEnrichmentBatchSize",
    "memoryEmbedBacklogDrain",
    # The rest of the enrichment/chunking/consolidation loop shape,
    # env-only before this. A key missing from this tuple is invisible to the
    # settings GET, the PUT response, the overview gates AND the audit
    # changed_keys filter, so promoting a knob means listing it here.
    "memoryEnrichmentIntervalSec",
    "memorySweepEveryNTicks",
    "memoryChunkBackfillEveryNTicks",
    "memoryEnrichmentBatchHardCap",
    "memoryEmbedFailureBackoffBaseSec",
    "memoryEmbedFailureBackoffMaxSec",
    "memoryChunkTargetChars",
    "memoryChunkOverlapChars",
    "memoryChunkMinContentChars",
    "memoryConsolidationIntervalSec",
    "memoryConsolidationIdleSec",
    "memoryEmbedderTimeoutSec",
    "memoryEmbedderUrl",
    # Pushed to the embedder's own
    # /config, not read by any gateway-side resolver — see MEMORY_KNOB_DEFAULTS and the
    # settings PUT in memory/admin/settings.py. Same shape as
    # memoryAdminAccess: a pure DB switch with no Settings field, so it is
    # deliberately outside knob_registry.
    "memoryEmbedderOnnxBatchSize",
    "embedderHealthAlertsEnabled",
    "embedderHealthThrottleHours",
    "embedderHealthMinConsecutiveFailures",
    # Retrieval-quality guardrail (floor + abstain + alert triad).
    "memoryLowConfidenceFloor",
    "memoryAbstainEnabled",
    "memoryRecallQueryCapture",
    "memorySubagentRecallMode",
    "memoryRecallExcludeSubagentWorkingDays",
    "memoryRecallExcludeDigestedRawDays",
    "memoryInblockDedupThreshold",
    "memoryLowConfidenceAlertsEnabled",
    "memoryLowConfidenceAlertThrottleHours",
    "memoryLowConfidenceAlertMinRecalls",
    "memoryLowConfidenceAlertRate",
    # Durable consolidation queue: batch/concurrency/backoff/deadline knobs,
    # dead-letter threshold + gate defer, and digest chunking/spend-cap/truncation-retry.
    "consolidationBatchSize",
    "consolidationPromoteChunkSize",
    "consolidationMaxRequestsPerMinute",
    "consolidationMaxConcurrency",
    "consolidationLookahead",
    "consolidationBackoffBaseSec",
    "consolidationBackoffMaxSec",
    "consolidationStallTimeoutSec",
    "consolidationItemDeadlineMaxSec",
    "consolidationDeadLetterThreshold",
    "consolidationGateDeferSec",
    "consolidationGateDeferMaxSec",
    "consolidationFaultDeferAlertThreshold",
    "consolidationClaimLeaseSec",
    "consolidationStatementTimeoutMs",
    "dailyDigestSpendCapUsd",
    "digestMaxTurns",
    "digestChunkTurns",
    "digestTruncationRetryEnabled",
)

# The keys the settings GET, the PUT response, the overview gates AND the audit
# changed_keys filter all read. Half derived: a registry row carries its key
# here for free, so promoting a knob can no longer half-land with a key that resolves at
# the read site but is invisible to every admin surface.
MEMORY_SETTING_KEYS = (*RESIDUAL_SETTING_KEYS, *KNOB_KEYS)
# memoryEmbedderAuthToken is deliberately NOT in the readable key set: it is
# write-only through the API — reads (settings GET + overview gates) expose
# only the boolean below.


def memory_setting_keys() -> tuple[str, ...]:
    """The shipped setting keys plus the keys that registered extensions add."""
    return (*MEMORY_SETTING_KEYS, *extensions.get_setting_keys())


# Keys that are switched on in the admin UI but structurally cannot fire while
# effective_reranker_provider() resolves to "none": memoryRerankMaxChars is dead code
# because get_reranker() returns None for provider "none", and its three siblings
# (the cross-encoder-scoring knobs) are unreachable for the same reason. One row per
# key — a future reranker-dependent setting is an addition here, not a new `if`, and a
# REGISTRY knob declares it as inert_unless="reranker" instead, so its reason
# lives next to its bounds rather than in a second table.
#
# The six retrieval-quality guardrail keys used to be hand-listed here too: top_relevance() was
# sigmoid-of-the-max-rerankScore only, so it was unscored — and therefore these settings
# inert — whenever the reranker was off. top_relevance() now has a raw dense-cosine
# fallback for exactly the configuration this table was written for
# (MEMORY_RERANKER_PROVIDER=none), so whether a given recall scores at all is now a
# PER-REQUEST fact (did the dense leg find a hit this time?), not a settings-level
# constant this synchronous, server-global table can honestly express. Removed outright
# rather than reworded.
_INERT_WHEN_RERANKER_OFF: dict[str, str] = {
    k.key: k.inert_reason
    for k in KNOBS_BY_KEY.values()
    if k.inert_unless == "reranker" and k.inert_reason
}

# The same shape for the second dependency gate: the chunk dense leg short-circuits on
# `if not chunking_enabled(): return hits, {}`, so both chunk-recall knobs are read only past
# that guard. A separate table rather than a second condition on the reranker one, because
# The knob registry requires a knob inert under a DIFFERENT gate to declare its own inert_unless value
# — which keeps the two predicates separately falsifiable, and keeps each reason's exit
# (KNOBS_BY_KEY[key].exit_key) pointing at the control that actually clears it.
_INERT_WHEN_CHUNKING_OFF: dict[str, str] = {
    k.key: k.inert_reason
    for k in KNOBS_BY_KEY.values()
    if k.inert_unless == "chunking" and k.inert_reason
}

# The THIRD dependency gate: both temporal knobs are read only after
# `parse_time_window(...) if effective_temporal_filter() and now else None` has produced a
# window, so with the filter off neither can move a row. memoryTemporalPool is hand-listed
# rather than declaring inert_unless="temporal" — it has TWO independent inert conditions with
# two DIFFERENT exits (this gate's toggle, and the coupled over-fetch product setting_status
# computes), and Knob.__post_init__ rightly forbids a gated row naming any exit but its gate's. The
# hand-listed shape is for exactly this case — a row needing a bespoke, non-gate exit that a
# plain KNOBS-derived comprehension can't express.
# Ordering is load-bearing: this loop runs AFTER the computed reason, so when the filter is off
# the operator reads the reason that actually blocks them.
_INERT_WHEN_TEMPORAL_FILTER_OFF: dict[str, str] = {
    "memoryTemporalPool": (
        "the temporal candidate filter is off, so no query time window is ever parsed and the "
        f"fused pool is never widened to this depth — {TEMPORAL_EXIT_HINT}"
    ),
    **{
        k.key: k.inert_reason
        for k in KNOBS_BY_KEY.values()
        if k.inert_unless == "temporal" and k.inert_reason
    },
}

# Gates FOUR through SIX (the dedup ladder), each its own table for the same reason the
# first three are: a knob inert under a different condition declares its own inert_unless, which
# keeps every predicate separately falsifiable. All three are pure comprehensions — unlike the
# reranker and temporal tables, no key here is inert without a registry row to say so.
#
# What is NOT in them is the load-bearing part, and it was decided by execution:
# memoryDedupCandidateFloor, memorySemanticDuplicateCeiling and memoryDedupCandidatesPerFact all
# LOOK adjudicator-gated and are not — they feed the band-1 verbatim fold, which runs
# with the adjudicator off. See the block comment on their registry rows.
_INERT_WHEN_ADJUDICATOR_OFF: dict[str, str] = {
    k.key: k.inert_reason
    for k in KNOBS_BY_KEY.values()
    if k.inert_unless == "adjudicator" and k.inert_reason
}

_INERT_WHEN_KNOWN_FACTS_OFF: dict[str, str] = {
    k.key: k.inert_reason
    for k in KNOBS_BY_KEY.values()
    if k.inert_unless == "knownFacts" and k.inert_reason
}

_INERT_WHEN_DEDUP_SWEEP_OFF: dict[str, str] = {
    k.key: k.inert_reason
    for k in KNOBS_BY_KEY.values()
    if k.inert_unless == "dedupSweep" and k.inert_reason
}

# The rule "disable the control only when its exit is reachable" is decided in the frontend,
# which therefore needs the exit next to the reason. The two gate loops below take theirs from
# INERT_GATE_EXITS (which is what every gated row's exit_key is checked against in
# Knob.__post_init__, so it holds for the six non-row keys in _INERT_WHEN_RERANKER_OFF too); a
# reason computed at read time has no gate name, so its exit comes off the row itself. Either
# way the exit is READ from the registry, never restated — a second mapping of key -> exit is
# the divergence exit_key was added to remove.
_COMPUTED_INERT_EXITS: dict[str, str] = {
    k.key: k.exit_key for k in KNOBS_BY_KEY.values() if k.exit_key and not k.inert_reason
}


def setting_status(server: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-setting status the raw stored value doesn't tell on its own.

    A key is present here only when there's something to report — most keys carry
    neither an override nor a dependency, so most keys never appear.
    memoryEnrichmentThrottleMs always reports its merge="max" effective value (see
    memory_settings_view for why the raw key stays untouched). Every tri-state
    registry row additionally reports its resolved `effective` value plus
    whether it's `inherited` from the env default (the raw row in *server* is None) or
    pinned by an explicit PUT — the settings GET otherwise can't tell those two apart,
    which is exactly what a "reset to env default" control needs to know. The four
    reranker-dependent keys report an inertReason only while the reranker is off;
    memoryRerankMaxChars is both tri-state and reranker-dependent, so while the
    reranker is off it carries effective/inherited AND inertReason together. The two
    chunk-recall knobs are the same shape under a SECOND gate (chunking off), which is a
    separate table rather than another clause on the first — see _INERT_WHEN_CHUNKING_OFF.
    The dedup ladder adds three more gates on the same pattern (adjudicator, known-facts
    block, retro sweep); each is a table plus one predicate, and membership in each was
    settled by executing the read site, never by the knob's name — which is why three knobs
    that read as dedup-adjudicator settings are deliberately in none of them.

    memoryRerankTopN's inertReason is the one computed per request rather than looked up:
    it does nothing while it sits at or below effective_recall_k() (recall.py takes their
    max), and since that neighbour is itself settable over [1, 200] the inert region is not
    a range a static bound could have excluded — reporting it here is what keeps the knob's
    full [1, 500] honest instead of narrowing it against one assumed recall depth.
    Additive like every other entry: the stored and effective values are untouched.

    Every inertReason ships an `inertExit` beside it — the control that clears it. The UI
    disables an inert control whenever that exit is itself a toggle, independently reachable
    regardless of which card renders it; it stays writable, tooltip-only, only when the exit is a numeric setting the
    control's own disabled state could make practically unreachable (memoryRerankTopN vs
    memoryRecallK; memoryTemporalPool's coupled-product branch vs memoryRecallOverfetch). Either
    way it cannot decide from a reason alone, so the two fields always appear together.

    memoryTemporalPool is the first knob whose exit DEPENDS ON WHICH CONDITION is active: the
    coupled region is left by lowering memoryRecallOverfetch (another card, so the UI must keep
    the control writable), the filter-off gate by turning memoryTemporalFilter on (its own card,
    so the UI may disable it). Both are emitted below from the branch that actually fired, never
    from the registry row — that row can hold only one of the two and would be confidently wrong
    in the other state, which is worse for an operator than no exit at all. A UI reading the exit
    from anywhere but this payload inherits exactly that bug.
    """
    status: dict[str, dict[str, Any]] = {
        "memoryEnrichmentThrottleMs": {"effective": effective_throttle_ms()},
        "memoryRerankerEnabled": {
            "effective": effective_reranker_provider() != "none",
            "inherited": server.get("memoryRerankerEnabled") is None,
        },
        "memoryRerankMaxChars": {
            "effective": effective_rerank_max_chars(),
            "inherited": server.get("memoryRerankMaxChars") is None,
        },
        "memoryRecallK": {
            "effective": effective_recall_k(),
            "inherited": server.get("memoryRecallK") is None,
        },
        "memoryMaxPerSession": {
            "effective": effective_max_per_session(),
            "inherited": server.get("memoryMaxPerSession") is None,
        },
        "memoryInjectionMaxChars": {
            "effective": effective_injection_max_chars(),
            "inherited": server.get("memoryInjectionMaxChars") is None,
        },
        "memoryAgentReportedEnabled": {
            "effective": agent_report_enabled(),
            "inherited": server.get("memoryAgentReportedEnabled") is None,
        },
        "memoryLiveSessionsEnabled": {
            "effective": memory_live_sessions_enabled(),
            "inherited": server.get("memoryLiveSessionsEnabled") is None,
        },
        "memoryInjectionSignalBatchSize": {
            "effective": effective_injection_signal_batch_size(),
            "inherited": server.get("memoryInjectionSignalBatchSize") is None,
        },
        "memoryRecallCandidates": {
            "effective": effective_recall_candidates(),
            "inherited": server.get("memoryRecallCandidates") is None,
        },
        "memoryRecallOverfetch": {
            "effective": effective_recall_overfetch(),
            "inherited": server.get("memoryRecallOverfetch") is None,
        },
        "memoryRecencyWeight": {
            "effective": effective_recency_weight(),
            "inherited": server.get("memoryRecencyWeight") is None,
        },
        "memoryRecencyHalfLifeHours": {
            "effective": effective_recency_half_life_hours(),
            "inherited": server.get("memoryRecencyHalfLifeHours") is None,
        },
        "memoryRecallSuppressMinNeutral": {
            "effective": effective_recall_suppress_min_neutral(),
            "inherited": server.get("memoryRecallSuppressMinNeutral") is None,
        },
        "memoryComplementarityBeta": {
            "effective": effective_complementarity_beta(),
            "inherited": server.get("memoryComplementarityBeta") is None,
        },
        "memoryMultihopMaxPerSession": {
            "effective": effective_multihop_max_per_session(),
            "inherited": server.get("memoryMultihopMaxPerSession") is None,
        },
        "memoryQueryMaxChars": {
            "effective": effective_query_max_chars(),
            "inherited": server.get("memoryQueryMaxChars") is None,
        },
        "memoryRecallDeadlineMs": {
            "effective": effective_recall_deadline_ms(),
            "inherited": server.get("memoryRecallDeadlineMs") is None,
        },
        "memorySessionVote": {
            "effective": effective_session_vote(),
            "inherited": server.get("memorySessionVote") is None,
        },
        "memorySessionVoteMin": {
            "effective": effective_session_vote_min(),
            "inherited": server.get("memorySessionVoteMin") is None,
        },
        "memorySessionVoteExtra": {
            "effective": effective_session_vote_extra(),
            "inherited": server.get("memorySessionVoteExtra") is None,
        },
        "memorySessionVoteSessions": {
            "effective": effective_session_vote_sessions(),
            "inherited": server.get("memorySessionVoteSessions") is None,
        },
        "memoryTemporalKBoost": {
            "effective": effective_temporal_k_boost(),
            "inherited": server.get("memoryTemporalKBoost") is None,
        },
        "memoryRerankTopN": {
            "effective": effective_rerank_top_n(),
            "inherited": server.get("memoryRerankTopN") is None,
        },
        "memoryRerankSummaryMaxChars": {
            "effective": effective_rerank_summary_max_chars(),
            "inherited": server.get("memoryRerankSummaryMaxChars") is None,
        },
        "memoryRerankSummaryFirstSentence": {
            "effective": effective_rerank_summary_first_sentence(),
            "inherited": server.get("memoryRerankSummaryFirstSentence") is None,
        },
        "memoryRerankChunkAware": {
            "effective": effective_rerank_chunk_aware(),
            "inherited": server.get("memoryRerankChunkAware") is None,
        },
        "memoryDedupCandidateFloor": {
            "effective": effective_dedup_candidate_floor(),
            "inherited": server.get("memoryDedupCandidateFloor") is None,
        },
        "memoryDedupAdjudicatorEnabled": {
            "effective": adjudicator_enabled(),
            "inherited": server.get("memoryDedupAdjudicatorEnabled") is None,
        },
        "memoryDedupAdjudicatorConfidenceBar": {
            "effective": effective_adjudicator_confidence_bar(),
            "inherited": server.get("memoryDedupAdjudicatorConfidenceBar") is None,
        },
        "memoryDedupCandidatesPerFact": {
            "effective": effective_dedup_candidates_per_fact(),
            "inherited": server.get("memoryDedupCandidatesPerFact") is None,
        },
        "memoryKnownFactsEnabled": {
            "effective": known_facts_enabled(),
            "inherited": server.get("memoryKnownFactsEnabled") is None,
        },
        "memoryKnownFactsK": {
            "effective": effective_known_facts_k(),
            "inherited": server.get("memoryKnownFactsK") is None,
        },
        "memoryKnownFactsMaxChars": {
            "effective": effective_known_facts_max_chars(),
            "inherited": server.get("memoryKnownFactsMaxChars") is None,
        },
        "memoryDigestPitfallEnabled": {
            "effective": effective_digest_pitfall_enabled(),
            "inherited": server.get("memoryDigestPitfallEnabled") is None,
        },
        "memoryFactQualityGateEnabled": {
            "effective": fact_quality_gate_enabled(),
            "inherited": server.get("memoryFactQualityGateEnabled") is None,
        },
        "memoryDedupSweepEnabled": {
            "effective": sweep_enabled(),
            "inherited": server.get("memoryDedupSweepEnabled") is None,
        },
        "memoryDedupSweepMaxClustersPerCall": {
            "effective": effective_sweep_max_clusters(),
            "inherited": server.get("memoryDedupSweepMaxClustersPerCall") is None,
        },
        "memoryDedupSweepDailySpendCapUsd": {
            "effective": effective_sweep_spend_cap_usd(),
            "inherited": server.get("memoryDedupSweepDailySpendCapUsd") is None,
        },
        "memorySemanticDuplicateCeiling": {
            "effective": effective_semantic_duplicate_ceiling(),
            "inherited": server.get("memorySemanticDuplicateCeiling") is None,
        },
        "memoryChunkRecallFanout": {
            "effective": effective_chunk_recall_fanout(),
            "inherited": server.get("memoryChunkRecallFanout") is None,
        },
        "memoryChunkRecallDiscount": {
            "effective": effective_chunk_recall_discount(),
            "inherited": server.get("memoryChunkRecallDiscount") is None,
        },
        "memoryKnowledgeChunkChars": {
            "effective": effective_knowledge_chunk_chars(),
            "inherited": server.get("memoryKnowledgeChunkChars") is None,
        },
        "memoryTemporalFilter": {
            "effective": effective_temporal_filter(),
            "inherited": server.get("memoryTemporalFilter") is None,
        },
        "memoryTemporalPool": {
            "effective": effective_temporal_pool(),
            "inherited": server.get("memoryTemporalPool") is None,
        },
        "memoryTemporalMinResults": {
            "effective": effective_temporal_min_results(),
            "inherited": server.get("memoryTemporalMinResults") is None,
        },
        "memoryRowClassRawWeight": {
            "effective": effective_row_class_raw_weight(),
            "inherited": server.get("memoryRowClassRawWeight") is None,
        },
        "memoryRowClassDocWeight": {
            "effective": effective_row_class_doc_weight(),
            "inherited": server.get("memoryRowClassDocWeight") is None,
        },
        "memoryAccessWeight": {
            "effective": effective_access_weight(),
            "inherited": server.get("memoryAccessWeight") is None,
        },
        "memoryDecayAccessGraceDays": {
            "effective": effective_decay_access_grace_days(),
            "inherited": server.get("memoryDecayAccessGraceDays") is None,
        },
        "memoryDecayEveryNTicks": {
            "effective": effective_decay_every_n_ticks(),
            "inherited": server.get("memoryDecayEveryNTicks") is None,
        },
        "memoryDocCaptureMaxDocBytes": {
            "effective": effective_doc_capture_max_doc_bytes(),
            "inherited": server.get("memoryDocCaptureMaxDocBytes") is None,
        },
        "memoryDocCaptureMaxDocsPerRequest": {
            "effective": effective_doc_capture_max_docs_per_request(),
            "inherited": server.get("memoryDocCaptureMaxDocsPerRequest") is None,
        },
        "memoryReembedStallWarnTicks": {
            "effective": effective_reembed_stall_warn_ticks(),
            "inherited": server.get("memoryReembedStallWarnTicks") is None,
        },
        "memoryEnrichmentLiveSharePct": {
            "effective": effective_live_share_pct(),
            "inherited": server.get("memoryEnrichmentLiveSharePct") is None,
        },
        "memoryMinContentChars": {
            "effective": effective_min_content_chars(),
            "inherited": server.get("memoryMinContentChars") is None,
        },
        "memoryEnrichmentLiveWindowSec": {
            "effective": effective_live_window_sec(),
            "inherited": server.get("memoryEnrichmentLiveWindowSec") is None,
        },
        "memoryConsolidationWindowChars": {
            "effective": effective_consolidation_window_chars(),
            "inherited": server.get("memoryConsolidationWindowChars") is None,
        },
        "digestChunkChars": {
            "effective": effective_digest_chunk_chars(),
            "inherited": server.get("digestChunkChars") is None,
        },
        "memorySynthesisEnabled": {
            "effective": synthesis_enabled(),
            "inherited": server.get("memorySynthesisEnabled") is None,
        },
        "memoryEmbedderEnabled": {
            "effective": effective_embedder_provider() != "none",
            "inherited": server.get("memoryEmbedderEnabled") is None,
        },
        "memoryEmbedderAdaptiveWeightSmoothing": {
            "effective": effective_embedder_adaptive_weight_smoothing(),
            "inherited": server.get("memoryEmbedderAdaptiveWeightSmoothing") is None,
        },
        "memoryMmrLambda": {
            "effective": effective_mmr_lambda(),
            "inherited": server.get("memoryMmrLambda") is None,
        },
        "memoryHnswEfSearch": {
            "effective": effective_hnsw_ef_search(),
            "inherited": server.get("memoryHnswEfSearch") is None,
        },
        "memoryHnswIterativeScan": {
            "effective": effective_hnsw_iterative_scan(),
            "inherited": server.get("memoryHnswIterativeScan") is None,
        },
        "memoryPackerMode": {
            "effective": effective_packer_mode(),
            "inherited": server.get("memoryPackerMode") is None,
        },
        "memorySummaryMaxChars": {
            "effective": effective_summary_max_chars(),
            "inherited": server.get("memorySummaryMaxChars") is None,
        },
        "memoryContaminationShadowEnabled": {
            "effective": contamination_shadow_enabled(),
            "inherited": server.get("memoryContaminationShadowEnabled") is None,
        },
        "memoryInjectionSignalScanIntervalSec": {
            "effective": effective_injection_signal_scan_interval_sec(),
            "inherited": server.get("memoryInjectionSignalScanIntervalSec") is None,
        },
        "memoryInjectionEventSweepIntervalSec": {
            "effective": effective_injection_event_sweep_interval_sec(),
            "inherited": server.get("memoryInjectionEventSweepIntervalSec") is None,
        },
        # Reported beside the stored toggle because these two are OR'd with a deploy-time env
        # floor the UI cannot lower: a stored False reads as "off" while the env still forces
        # the feature on, and only `effective` vs `envFloor` tells those apart.
        "memoryLoopReadingEnabled": {
            "effective": loop_reading_enabled(),
            "envFloor": get_settings().memory_loop_reading_enabled,
        },
        "memoryChunkingEnabled": {
            "effective": chunking_enabled(),
            "envFloor": get_settings().memory_chunk_enabled,
        },
        "memoryEmbedderOnnxBatchSize": {
            # 8 here is the EMBEDDER's own shipped code-level default
            # (embedder/embedder_service/config.py) for DISPLAY only when nothing is
            # stored — the gateway has no live read of the embedder's actual deployed
            # value (that would need a GET /config round-trip on every settings-page
            # load). Never mistake this for a confirmed live value.
            "effective": server.get("memoryEmbedderOnnxBatchSize") or 8,
            "inherited": server.get("memoryEmbedderOnnxBatchSize") is None,
        },
    }
    top_n, recall_k = status["memoryRerankTopN"]["effective"], effective_recall_k()
    if top_n <= recall_k:
        status["memoryRerankTopN"]["inertReason"] = (
            f"a top-N of {top_n} is at or below the recall depth of {recall_k}, so the rerank "
            f"pool is already max(top-N, recall depth) = {recall_k} rows wide and this has no "
            f"effect; raise it above {recall_k}, or {RECALL_K_EXIT_HINT}"
        )
        status["memoryRerankTopN"]["inertExit"] = _COMPUTED_INERT_EXITS["memoryRerankTopN"]
    # The second computed reason, and the first whose region is a product of THREE settable
    # knobs: the temporal branch fetches max(pool, target_n * over-fetch) rows, so a pool at or
    # below that product cannot deepen anything. Derived by executing _recall_candidates over a
    # 4-axis grid, and reported here rather than bounded for the same reason
    # memoryRerankTopN is. The filter-off case is NOT folded in here — the gate
    # loop below overwrites both keys with the more fundamental reason when it fires.
    over_fetch = status["memoryRecallOverfetch"]["effective"]
    plain_depth = max(top_n, recall_k) * over_fetch
    if (pool := status["memoryTemporalPool"]["effective"]) <= plain_depth:
        status["memoryTemporalPool"]["inertReason"] = (
            f"a temporal pool of {pool} is at or below the {plain_depth} rows the plain "
            f"over-fetch already fetches (max(top-N {top_n}, recall depth {recall_k}) x "
            f"over-fetch {over_fetch}), and the fetch takes max() of the two — so the time-window "
            f"branch reaches exactly as deep either way and no recalled row changes; raise it "
            f"above {plain_depth}, or {OVERFETCH_EXIT_HINT}"
        )
        status["memoryTemporalPool"]["inertExit"] = _COMPUTED_INERT_EXITS["memoryTemporalPool"]
    if effective_reranker_provider() == "none":
        for key, reason in _INERT_WHEN_RERANKER_OFF.items():
            entry = status.setdefault(key, {})
            entry["inertReason"] = reason
            entry["inertExit"] = INERT_GATE_EXITS["reranker"]
    if not chunking_enabled():
        for key, reason in _INERT_WHEN_CHUNKING_OFF.items():
            entry = status.setdefault(key, {})
            entry["inertReason"] = reason
            entry["inertExit"] = INERT_GATE_EXITS["chunking"]
    if not status["memoryTemporalFilter"]["effective"]:
        for key, reason in _INERT_WHEN_TEMPORAL_FILTER_OFF.items():
            entry = status.setdefault(key, {})
            entry["inertReason"] = reason
            entry["inertExit"] = INERT_GATE_EXITS["temporal"]
    if not status["memoryDedupAdjudicatorEnabled"]["effective"]:
        for key, reason in _INERT_WHEN_ADJUDICATOR_OFF.items():
            entry = status.setdefault(key, {})
            entry["inertReason"] = reason
            entry["inertExit"] = INERT_GATE_EXITS["adjudicator"]
    if not status["memoryKnownFactsEnabled"]["effective"]:
        for key, reason in _INERT_WHEN_KNOWN_FACTS_OFF.items():
            entry = status.setdefault(key, {})
            entry["inertReason"] = reason
            entry["inertExit"] = INERT_GATE_EXITS["knownFacts"]
    if not status["memoryDedupSweepEnabled"]["effective"]:
        for key, reason in _INERT_WHEN_DEDUP_SWEEP_OFF.items():
            entry = status.setdefault(key, {})
            entry["inertReason"] = reason
            entry["inertExit"] = INERT_GATE_EXITS["dedupSweep"]
    return status


def memory_settings_view(server: dict[str, Any]) -> dict[str, Any]:
    view = {key: server.get(key) for key in memory_setting_keys()}
    view["memoryEmbedderAuthTokenSet"] = bool(server.get("memoryEmbedderAuthToken"))
    # Both rerank knobs store tri-state (None = inherit the env default), so
    # the raw row tells an admin nothing. Report the value actually in effect instead.
    view["memoryRerankerEnabled"] = effective_reranker_provider() != "none"
    view["memoryRerankMaxChars"] = effective_rerank_max_chars()
    # Same overwrite, same reason: all three store tri-state. Note the CONTRAST with the
    # throttle below — a tri-state key's raw value is null, which tells an admin
    # nothing, whereas the throttle's raw 0 IS the operator's choice. The two are
    # deliberately handled differently; neither should be "fixed" to match the other.
    view["memoryRecallK"] = effective_recall_k()
    view["memoryMaxPerSession"] = effective_max_per_session()
    view["memoryInjectionMaxChars"] = effective_injection_max_chars()
    view["memoryAgentReportedEnabled"] = agent_report_enabled()
    view["memoryLiveSessionsEnabled"] = memory_live_sessions_enabled()
    # A stored value outside [0.80, 1.0] reads as off, so report what the recall injection uses.
    view["memoryInblockDedupThreshold"] = inblock_dedup_threshold()
    # A stored action the sweep cannot read does not archive, and a stored day count outside
    # [0, 3650] keeps the archive, so report what the sweep uses.
    view["memoryRetentionAction"] = retention_action()
    view["memoryInactiveRetentionDays"] = inactive_retention_days()
    view["memoryArchiveExportEnabled"] = archive_export_enabled()
    view["memoryAgentReportFactsEnabled"] = agent_report_facts_enabled()
    # A stored value the stage cannot read leaves it off, so report what the stage uses.
    view["memorySubagentTurnFactsMode"] = subagent_turn_facts_mode()
    view["memorySubagentTurnFactsUserIds"] = sorted(subagent_turn_facts_user_ids())
    view["memorySubagentTurnFactsSpendSharePct"] = subagent_turn_facts_spend_share_pct()
    view["memorySubagentTurnFactsOnSharePct"] = subagent_turn_facts_on_share_pct()
    view["memoryInjectionSignalBatchSize"] = effective_injection_signal_batch_size()
    # The retrieval pool/budget knobs, same overwrite for the same reason. Note
    # five of them CAN legitimately hold a stored 0/0.0, unlike the three above — the
    # overwrite is still safe because the resolver returns that stored 0 verbatim
    # (optional_int_setting/optional_float_setting), so no explicit choice is replaced.
    view["memoryRecallCandidates"] = effective_recall_candidates()
    view["memoryRecallOverfetch"] = effective_recall_overfetch()
    view["memoryRecencyWeight"] = effective_recency_weight()
    view["memoryRecencyHalfLifeHours"] = effective_recency_half_life_hours()
    view["memoryRecallSuppressMinNeutral"] = effective_recall_suppress_min_neutral()
    view["memoryComplementarityBeta"] = effective_complementarity_beta()
    view["memoryMultihopMaxPerSession"] = effective_multihop_max_per_session()
    view["memoryQueryMaxChars"] = effective_query_max_chars()
    view["memoryRecallDeadlineMs"] = effective_recall_deadline_ms()
    # The session-vote block + temporal k-boost, same overwrite for the same reason.
    # memoryTemporalKBoost can legitimately hold a stored 0 and the overwrite stays safe
    # because optional_int_setting returns that 0 verbatim; memorySessionVote's stored
    # False survives bool_setting's strict-identity read the same way.
    view["memorySessionVote"] = effective_session_vote()
    view["memorySessionVoteMin"] = effective_session_vote_min()
    view["memorySessionVoteExtra"] = effective_session_vote_extra()
    view["memorySessionVoteSessions"] = effective_session_vote_sessions()
    view["memoryTemporalKBoost"] = effective_temporal_k_boost()
    # The rerank-shape block, same overwrite for the same reason. memoryRerankSummaryMaxChars
    # can legitimately hold a stored 0 and the overwrite stays safe because
    # optional_int_setting returns that 0 verbatim; both bools' stored False survives
    # bool_setting's strict-identity read.
    view["memoryRerankTopN"] = effective_rerank_top_n()
    view["memoryRerankSummaryMaxChars"] = effective_rerank_summary_max_chars()
    view["memoryRerankSummaryFirstSentence"] = effective_rerank_summary_first_sentence()
    view["memoryRerankChunkAware"] = effective_rerank_chunk_aware()
    # The dedup/known-facts/sweep knobs, same overwrite for the same reason: all
    # twelve are tri-state, so the raw row is null until an admin pins one and would tell
    # the Memory page nothing about what the pipeline is actually doing.
    view["memoryDedupCandidateFloor"] = effective_dedup_candidate_floor()
    view["memoryDedupAdjudicatorEnabled"] = adjudicator_enabled()
    view["memoryDedupAdjudicatorConfidenceBar"] = effective_adjudicator_confidence_bar()
    view["memoryDedupCandidatesPerFact"] = effective_dedup_candidates_per_fact()
    view["memoryKnownFactsEnabled"] = known_facts_enabled()
    view["memoryKnownFactsK"] = effective_known_facts_k()
    view["memoryKnownFactsMaxChars"] = effective_known_facts_max_chars()
    view["memoryFactQualityGateEnabled"] = fact_quality_gate_enabled()
    view["memoryDigestPitfallEnabled"] = effective_digest_pitfall_enabled()
    view["memoryDedupSweepEnabled"] = sweep_enabled()
    view["memoryDedupSweepMaxClustersPerCall"] = effective_sweep_max_clusters()
    view["memoryDedupSweepDailySpendCapUsd"] = effective_sweep_spend_cap_usd()
    view["memorySemanticDuplicateCeiling"] = effective_semantic_duplicate_ceiling()
    # The chunk-retrieval knobs, same overwrite for the same reason: all three are
    # tri-state. memoryChunkRecallDiscount can legitimately hold a stored 0.0 and the
    # overwrite stays safe because optional_float_setting returns that 0.0 verbatim.
    view["memoryChunkRecallFanout"] = effective_chunk_recall_fanout()
    view["memoryChunkRecallDiscount"] = effective_chunk_recall_discount()
    view["memoryKnowledgeChunkChars"] = effective_knowledge_chunk_chars()
    # The temporal-filter block, same overwrite for the same reason: all three are
    # tri-state, so the raw row is null until an admin pins one. None of the three can hold a
    # meaningful stored 0 — the pool's is inert and the threshold's is destructive — so no
    # optional_* resolver is involved and the overwrite replaces no explicit choice.
    view["memoryTemporalFilter"] = effective_temporal_filter()
    view["memoryTemporalPool"] = effective_temporal_pool()
    view["memoryTemporalMinResults"] = effective_temporal_min_results()
    # The decay/access-scoring knobs, same overwrite for the same reason: all three are
    # tri-state. memoryAccessWeight, memoryDecayAccessGraceDays and memoryDecayEveryNTicks
    # can each legitimately hold a stored 0 (or 0.0) and the overwrite stays safe because
    # optional_float_setting / optional_int_setting returns that stored zero verbatim.
    view["memoryRowClassRawWeight"] = effective_row_class_raw_weight()
    view["memoryRowClassDocWeight"] = effective_row_class_doc_weight()
    view["memoryAccessWeight"] = effective_access_weight()
    view["memoryDecayAccessGraceDays"] = effective_decay_access_grace_days()
    view["memoryDecayEveryNTicks"] = effective_decay_every_n_ticks()
    # Doc-capture size/count promotion, same overwrite pattern: both are tri-state, and
    # unlike the decay/access-scoring knobs above neither has a legitimate stored 0 to protect
    # — int_setting's replace policy already treats a stored 0 as unset, so the overwrite
    # can't lose an operator's real choice.
    view["memoryDocCaptureMaxDocBytes"] = effective_doc_capture_max_doc_bytes()
    view["memoryDocCaptureMaxDocsPerRequest"] = effective_doc_capture_max_docs_per_request()
    # Final pair of this promotion program, same overwrite pattern as the rerank
    # pair above: memoryReembedStallWarnTicks is tri-state and its stored 0 is a real
    # "never warn" choice, preserved verbatim by optional_int_setting; memoryEmbedderEnabled
    # is the same bool-over-str-env shape as memoryRerankerEnabled, so the raw row (null
    # until pinned) is replaced with the resolved provider gate.
    view["memoryReembedStallWarnTicks"] = effective_reembed_stall_warn_ticks()
    view["memoryEmbedderEnabled"] = effective_embedder_provider() != "none"
    # The priority-lane pair, same overwrite for the same reason: both tri-state, so
    # the raw row is null until an admin pins one. The share's stored 0 is a real "lane off"
    # and survives the overwrite verbatim (optional_int_setting returns it); the window has
    # no storable 0 at all (its lo=2 floor), so there is nothing for the overwrite to lose.
    view["memoryEnrichmentLiveSharePct"] = effective_live_share_pct()
    view["memoryEnrichmentLiveWindowSec"] = effective_live_window_sec()
    # The capture floor, same overwrite for the same reason: tri-state, and
    # its stored 0 ("keep every turn") survives verbatim through optional_int_setting.
    view["memoryMinContentChars"] = effective_min_content_chars()
    # The live-session consolidation trigger, same overwrite for the same reason:
    # tri-state, so the raw row is null until an admin pins it, and its stored 0 (the
    # trigger's kill switch) survives verbatim through optional_int_setting.
    view["memoryConsolidationWindowChars"] = effective_consolidation_window_chars()
    # The per-call transcript budget and synthesis switch, same overwrite for the
    # same reason: both tri-state, so the raw row is null until an admin pins one.
    view["digestChunkChars"] = effective_digest_chunk_chars()
    view["memorySynthesisEnabled"] = synthesis_enabled()
    # The seven keys promoted from env-only, same overwrite for the
    # same reason: all tri-state, so the raw row is null until an admin pins one. A stored 0.0
    # MMR lambda survives verbatim (optional_float_setting); the two cadences report 0 while
    # the env switch holds the worker off.
    view["memoryMmrLambda"] = effective_mmr_lambda()
    view["memoryHnswEfSearch"] = effective_hnsw_ef_search()
    view["memoryHnswIterativeScan"] = effective_hnsw_iterative_scan()
    view["memorySummaryMaxChars"] = effective_summary_max_chars()
    view["memoryContaminationShadowEnabled"] = contamination_shadow_enabled()
    view["memoryInjectionSignalScanIntervalSec"] = effective_injection_signal_scan_interval_sec()
    view["memoryInjectionEventSweepIntervalSec"] = effective_injection_event_sweep_interval_sec()
    # A stored value shows verbatim: a host add-on can store a mode this package does not run.
    view["memoryPackerMode"] = server.get("memoryPackerMode") or effective_packer_mode()
    # Additive, unlike the overwrites above: the Memory page binds this field's
    # <input> to defaultValue={gates.memoryEnrichmentThrottleMs} with an onBlur PUT and
    # no diff guard, so replacing the raw value with the effective one would silently
    # persist it over the operator's real stored 0 on a mere focus+blur. Unlike a
    # tri-state None, raw 0 here IS the operator's choice — leave it untouched; the
    # effective value goes in settingStatus only.
    #
    # The CONFIGURED N-endpoint list: what an admin has SET, distinct from
    # embedderHealth below (what the sampler has OBSERVED, keyed by url) — a just-added
    # endpoint appears here before the sampler has ever ticked it. Not part of
    # MEMORY_SETTING_KEYS (see put_settings's endpoints_rotated handling, which
    # keeps a stored authToken out of the audit log) — masked via masked_embedder_endpoints,
    # the same projection put_settings records into the audit before/after.
    view["memoryEmbedderEndpoints"] = masked_embedder_endpoints(
        server.get("memoryEmbedderEndpoints")
    )
    view["settingStatus"] = setting_status(server)
    return view


async def embedder_health_view(session: AsyncSession) -> dict[str, Any]:
    """Every embedder_health row keyed by url, plus a live weight-routing
    diagnostic per CONFIGURED endpoint.

    A plain async helper, not folded into the sync memory_settings_view above,
    since it needs a session — today holds at most one row; a future embedder
    pool surfaces this dict growing to many keys with no shape change here.
    ``recoveries``/``lastRecoveryAt`` count unhealthy->ok transitions
    claimed by the health sampler — already-fetched row attributes, not a second
    query, so this needs no extra fail-soft handling.

    ``weightSource``/``effectiveWeight`` are added only for a
    configured endpoint the sampler has ALREADY produced a row for — never a
    synthesized new entry, since every OTHER field here comes from that row and
    there is nothing to backfill for a url never yet sampled (a just-added
    endpoint simply carries neither field here until the sampler's next tick,
    same as every other embedderHealth field). Deliberately read from the
    in-memory embedder_weights module directly rather than through the audited
    settings snapshot: this is a best-effort, continuously-changing per-process
    diagnostic that must never appear in the audit before/after diff.
    """
    rows = await embedder_health_list_all(session)
    view = {
        row.url: {
            "status": row.status,
            "latencyMs": row.latencyMs,
            "model": row.model,
            "dim": row.dim,
            "reranker": row.reranker,
            "rerankerModel": row.rerankerModel,
            "version": row.version,
            "checkedAt": row.checkedAt,
            "lastError": row.lastError,
            "recoveries": row.recoveries,
            "lastRecoveryAt": row.lastRecoveryAt,
        }
        for row in rows
    }
    for ep in effective_embedder_endpoints():
        if ep.url not in view:
            continue
        view[ep.url]["weightSource"] = "pinned" if ep.weight is not None else "adaptive"
        view[ep.url]["effectiveWeight"] = (
            ep.weight if ep.weight is not None else adaptive_weight(ep.url)
        )
    return view
