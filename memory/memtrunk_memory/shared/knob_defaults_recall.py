"""Knob defaults for recall, ranking, the answer loop, the ledger, sharing and the guardrails."""

from __future__ import annotations

from typing import Any

RANKING_KNOB_DEFAULTS: dict[str, Any] = {
    # Promoted from env-only, same tri-state None (inherit MEMORY_MMR_LAMBDA /
    # MEMORY_HNSW_EF_SEARCH / MEMORY_HNSW_ITERATIVE_SCAN / MEMORY_SUMMARY_MAX_CHARS /
    # MEMORY_CONTAMINATION_SHADOW_ENABLED / MEMORY_INJECTION_SIGNAL_SCAN_INTERVAL_SEC /
    # MEMORY_DENSE_EXACT_MAX_ROWS /
    # MEMORY_INJECTION_EVENT_SWEEP_INTERVAL_SEC; none is in MEMORY_ENV_SEEDED). Resolved at the
    # read sites (memory/retrieval/recall.py, memory/repositories/session_memory.py,
    # memory/ingestion/extractive_summarizer.py, consolidation.py, memory/observability/
    # injection_signal_worker.py, memory/shared/runtime_config.py).
    "memoryMmrLambda": None,
    "memoryHnswEfSearch": None,
    "memoryHnswIterativeScan": None,
    "memoryDenseExactMaxRows": None,
    "memoryPackerMode": None,
    "memorySummaryMaxChars": None,
    "memoryContaminationShadowEnabled": None,
    "memoryInjectionSignalScanIntervalSec": None,
    "memoryInjectionEventSweepIntervalSec": None,
    # Cross-encoder rerank knobs, promoted from env-only. Tri-state:
    # None = inherit the env default (MEMORY_RERANKER_PROVIDER / MEMORY_RERANK_MAX_CHARS),
    # so an operator's env choice is never silently overridden by a persisted row.
    # NOT in MEMORY_ENV_SEEDED for that reason. Resolved at the read site
    # (memory/clients/embedder_endpoints.py, memory/retrieval/rerank.py).
    # Also pushed to the POST /config of every configured embedder endpoint, each with its own
    # token, so the switch loads or releases the model with no embedder restart. A save pushes
    # after it commits, in the background, so the save does not wait for the model load. The
    # push sends the raw stored value as it is when the push runs. A reset to the default sends
    # a JSON null, which clears only the reranker override and needs embedder 1.12.0 or newer.
    # An older embedder answers 422 and the reset only logs there. The health sampler pushes
    # the stored value again to an endpoint that reports another state, within one sampler
    # interval of an embedder restart. The sampler runs only in the roles worker and all, only
    # while embedder_health_sample_interval_sec is above 0 (default 60), and its first tick comes
    # 15 seconds after the start. With the role api alone, no resync happens after an embedder
    # restart. It pushes nothing while the stored value is None. A batch-size reset pushes the
    # stored switch again to each endpoint that accepted the clear, because DELETE /config clears
    # both embedder overrides. A disable at runtime releases the model object. The RSS of the
    # embedder can stay high until the process restarts.
    "memoryRerankerEnabled": None,
    "memoryRerankMaxChars": None,
    # Retrieval/injection shape, promoted from env-only on the same tri-state pattern
    # as the two rerank keys above (None = inherit MEMORY_RECALL_K /
    # MEMORY_MAX_PER_SESSION / MEMORY_INJECTION_MAX_CHARS; NOT in MEMORY_ENV_SEEDED, so
    # persisting None continues to follow environment changes). memoryMaxPerSession
    # is the key that needed a None-aware resolver at all: its 0 means "no cap", a
    # value int_setting's `admin or env_default` policy cannot represent. Resolved at
    # the read sites (memory/retrieval/recall.py, memory/injection/injection.py).
    "memoryRecallK": None,
    "memoryMaxPerSession": None,
    "memoryInjectionMaxChars": None,
    # Live-session awareness — same tri-state pattern (None = inherit
    # MEMORY_LIVE_SESSIONS_ENABLED; NOT in MEMORY_ENV_SEEDED for the same reason as the three
    # keys above). Resolved at the read site (memory/injection/live_sessions.py).
    "memoryLiveSessionsEnabled": None,
    # The retrieval pool/budget knobs, same tri-state None for the same
    # reason (inherit MEMORY_RECALL_CANDIDATES / _OVERFETCH / MEMORY_RECENCY_WEIGHT /
    # MEMORY_COMPLEMENTARITY_BETA / MEMORY_MULTIHOP_MAX_PER_SESSION /
    # MEMORY_QUERY_MAX_CHARS / MEMORY_RECALL_DEADLINE_MS; none of them is in
    # MEMORY_ENV_SEEDED). The last five resolve through optional_int_setting/
    # optional_float_setting: their 0 means "off"/"no cap" rather than "inherit", and
    # for three of them 0 is also the shipped env default. Resolved at the read sites
    # (memory/retrieval/recall.py, memory/retrieval/query_construction.py,
    # memory/injection/recall_injection.py).
    "memoryRecallCandidates": None,
    "memoryRecallOverfetch": None,
    "memoryRecencyWeight": None,
    # The recency FORM selector and the auto-recall suppression threshold, same tri-state
    # None (inherit MEMORY_RECENCY_HALF_LIFE_HOURS / MEMORY_RECALL_SUPPRESS_MIN_NEUTRAL).
    # Both resolve through the optional_* twins: 0.0/0 is each one's shipped default AND
    # its real "off" value, so an operator switching either back off must be storable as
    # something other than "never touched it".
    "memoryRecencyHalfLifeHours": None,
    "memoryRecallSuppressMinNeutral": None,
    "memoryComplementarityBeta": None,
    "memoryMultihopMaxPerSession": None,
    "memoryQueryMaxChars": None,
    "memoryRecallDeadlineMs": None,
    # The session-vote block plus the temporal k-boost, same tri-state
    # None (inherit MEMORY_SESSION_VOTE / _MIN / _EXTRA / _SESSIONS /
    # MEMORY_TEMPORAL_K_BOOST; none of them is in MEMORY_ENV_SEEDED). memoryTemporalKBoost
    # resolves through optional_int_setting because its 0 means "no boost" against a
    # shipped default of 15. memorySessionVoteMin and memorySessionVoteSessions are
    # bounded below their widest storable value to exclude the region the join's
    # hardcoded rows[:3]/rows[:5] window makes inert. Resolved at the read sites
    # (memory/retrieval/recall.py).
    "memorySessionVote": None,
    "memorySessionVoteMin": None,
    "memorySessionVoteExtra": None,
    "memorySessionVoteSessions": None,
    "memoryTemporalKBoost": None,
    # The rerank-shape block, same tri-state None (inherit MEMORY_RERANK_TOP_N /
    # _SUMMARY_MAX_CHARS / _SUMMARY_FIRST_SENTENCE / MEMORY_RERANK_CHUNK_AWARE; none of them
    # is in MEMORY_ENV_SEEDED). memoryRerankSummaryMaxChars resolves through optional_int_setting
    # because its 0 means "no summary cap" against a shipped default that is also 0.
    # memoryRerankTopN keeps its full [1, 500] and reports its inert region — a top-N at or
    # below memoryRecallK, which is itself settable — dynamically in settingStatus instead of
    # encoding a neighbour's value in a bound. Resolved at the read sites
    # (memory/retrieval/recall.py, memory/retrieval/rerank.py).
    "memoryRerankTopN": None,
    "memoryRerankSummaryMaxChars": None,
    "memoryRerankSummaryFirstSentence": None,
    "memoryRerankChunkAware": None,
}

RETRIEVAL_KNOB_DEFAULTS: dict[str, Any] = {
    # The chunk-retrieval block, same tri-state None (inherit
    # MEMORY_CHUNK_RECALL_FANOUT / MEMORY_CHUNK_RECALL_DISCOUNT /
    # MEMORY_KNOWLEDGE_CHUNK_CHARS; none of them is in MEMORY_ENV_SEEDED).
    # memoryChunkRecallDiscount resolves through optional_float_setting because its 0.0 is a
    # setting of its own (chunk hits carry no ranking weight) against a shipped default of
    # 0.70. The other two are int_setting with lo=1: a 0 fan-out fetches no chunk rows, and a
    # 0 chunk size makes chunk_markdown's hard-split loop non-terminating. Resolved at the
    # read sites (memory/retrieval/recall.py, memory/shared/chunking.py — the last of which
    # is reached from the host's doc-harvest recorder through memory.api).
    "memoryChunkRecallFanout": None,
    "memoryChunkRecallDiscount": None,
    "memoryKnowledgeChunkChars": None,
    # The temporal-filter block, same tri-state None (inherit
    # MEMORY_TEMPORAL_FILTER / _POOL / _MIN_RESULTS; none of them is in MEMORY_ENV_SEEDED). All
    # three are int_setting/bool_setting: memoryTemporalMinResults' 0 is DESTRUCTIVE rather
    # than meaningful (it makes the in-window guard unconditionally true, so the branch
    # returns the empty in-window set), so lo=1 is a proved floor, and memoryTemporalPool's 0
    # is merely inert (max(target_n, 0) == target_n). Resolved at the read sites
    # (memory/retrieval/recall.py).
    "memoryTemporalFilter": None,
    "memoryTemporalPool": None,
    "memoryTemporalMinResults": None,
    # The decay/access-scoring block, same tri-state None (inherit
    # MEMORY_ACCESS_WEIGHT / MEMORY_DECAY_ACCESS_GRACE_DAYS / MEMORY_DECAY_EVERY_N_TICKS;
    # none of them is in MEMORY_ENV_SEEDED). All three resolve through optional_float_setting/
    # optional_int_setting because their 0/0.0 is MEANINGFUL, not destructive: 0.0 turns
    # the access-reinforcement term off, 0 grace days exempts nothing by recency, and 0
    # ticks disables the decay sweep entirely (and is also the ZeroDivisionError guard on
    # the modulo cadence check). Resolved at the read sites (memory/retrieval/recall.py,
    # memory/ingestion/consolidation.py).
    "memoryRowClassRawWeight": None,
    "memoryRowClassDocWeight": None,
    "memoryAccessWeight": None,
    "memoryDecayAccessGraceDays": None,
    "memoryAccessWriteDaily": None,
    "memoryDecayEveryNTicks": None,
}

SWITCH_KNOB_DEFAULTS: dict[str, Any] = {
    "memoryInjectionEnabled": True,
}

LOOP_AND_SHARING_KNOB_DEFAULTS: dict[str, Any] = {
    # When False (default), recall is
    # PROJECT-ISOLATED — a request only recalls memories from its own project
    # (plus NULL-project global rows: knowledge docs, cross-session facts).
    # True = one shared memory across all the user's projects.
    "memoryCrossProject": False,
    # Bounded evidence-loop ("loop reading") at the answer stage:
    # master switch (OR'd with the memory_loop_reading_enabled env floor, see
    # memory/injection/loop_reading.py) and the admin-tunable hop cap (clamped [1, 5]).
    # The switch ships OFF. Measured with the switch ON: LongMemEval-S full-470 0.713 ->
    # 0.800 (+8.7) and LoCoMo full-1,540 +5.1, with no question category
    # regressing. An operator can turn it on. The default lives here rather than on the
    # env floor so an admin can still change it. This default only reaches a deployment
    # whose memory_setting row for the key is ABSENT: knob_store._normalize merges
    # per-key, so a stored row keeps winning.
    "memoryLoopReadingEnabled": False,
    "memoryLoopReadingMaxHops": 2,
    # Geometry of the <memory_search> hop sentinel (memory/loop_reading.py): the char
    # window the opening tag must begin within, and the wall-clock bound the streaming
    # sniff holds text frames for while that window is open. Env-seeded (see MEMORY_ENV_SEEDED)
    # so the settings API reports the deployment's effective value; both are API-tunable
    # only — unlike the sibling loop-reading knobs above, neither has a Memory page field.
    "memoryLoopSentinelWindowChars": 200,
    "memoryLoopSentinelWindowMs": 1500,
    # A/B toggle: where the memory-mechanism note is placed. False keeps LOOP_INSTRUCTION in
    # the latest user turn; True (default) moves a constant note into the outbound `system`
    # array and writes NO directive segment into any turn, so the prompt-cache effect of the
    # two placements can be compared on live traffic.
    # Admin-only — no `MemorySettings` env field, hence NOT in MEMORY_ENV_SEEDED and no
    # knob_registry row (whose settings_attr is required), the same residual shape as
    # memoryAdminAccess.
    "memoryMechanismNoteInSystem": True,
    # The proxy-hosted memory_search tool. Default OFF (today's behaviour, byte for
    # byte — no `tools` array entry, no seam touched); the running gate decides when this
    # flips. Admin-only — no `MemorySettings` env field, hence NOT in MEMORY_ENV_SEEDED and no
    # knob_registry row, the same residual shape as memoryMechanismNoteInSystem above.
    "memorySearchToolEnabled": False,
    # Per-session memory ledger (cache-resident re-injection) — default ON.
    "memoryLedgerEnabled": True,
    "memoryLedgerMaxEntries": 8,
    "memoryLedgerIdleMinutes": 240,
    # Admin cross-user memory visibility (default ON, mirrors
    # sessionContentAdminAccess): when True, a master_admin/auditor may pass
    # ?userId= to the memory read endpoints to view another user's memory. All
    # memory writes and the default self-scope for every caller are unaffected.
    "memoryAdminAccess": True,
    # Cross-user memory sharing per project (default OFF): when True, a recall
    # for a project the caller shares widens to that project's share pool
    # (memory_project_share). Strictly independent of memoryAdminAccess above — that one
    # SUBSTITUTES another user's scope for an admin's read, this one POOLS consenting
    # peers into a proxy recall; the two never combine.
    "memoryProjectSharingEnabled": False,
}

GUARDRAIL_KNOB_DEFAULTS: dict[str, Any] = {
    # Retrieval-quality guardrail. The floor is the [0,1] top-relevance
    # (sigmoid of the max cross-encoder logit) below which a recall is "low
    # confidence"; it drives the Memory Health panel rate, the abstain gate, and
    # the admin alert alike. The floor ships at 0.001, so a recall counts as low
    # confidence only when its top relevance is below 0.001. memoryAbstainEnabled ships
    # OFF: a sub-floor recall is recorded and still injected (observe-only). An operator
    # can turn it ON, and then a sub-floor recall is recorded but NOT injected, because
    # injecting weakly related memory is what makes a stitched-in directive or an
    # off-topic detail reach the model at all. The defaults apply to new/unseeded
    # deployments only: knob_store._normalize prefers a stored row over them, so a
    # deployment keeps its own row until an admin changes it. Fail-open either way: an
    # unscored recall is never abstained. The alert triad mirrors the embedderHealth*
    # keys: fire an
    # admin notification at most once per throttle-window when the low-confidence
    # rate stays >= alertRate over >= alertMinRecalls scored recalls; alerts
    # default OFF (zero work).
    "memoryLowConfidenceFloor": 0.001,
    "memoryAbstainEnabled": False,
    "memoryRecallQueryCapture": "selector",
    # How a nested subagent gets its recalled memory. "own" (default) runs the child's own recall.
    # "seed" copies the parent ledger and runs no recall. "ab" splits by agent id. DB-only.
    "memorySubagentRecallMode": "own",
    # Recall candidate-pool age exclusion, in days (0 = off). DB-only, no Settings field and
    # no registry row, so it is pinned against the runtime_config resolver defaults by test.
    "memoryRecallExcludeSubagentWorkingDays": 0,
    "memoryRecallExcludeDigestedRawDays": 0,
    # Cosine at or above which the injection drops a recalled row that repeats a kept row of the
    # same block. 0.0 is off and the valid range is [0.80, 1.0]. DB-only, like the keys above.
    "memoryInblockDedupThreshold": 0.0,
    "memoryLowConfidenceAlertsEnabled": False,
    "memoryLowConfidenceAlertThrottleHours": 12,
    "memoryLowConfidenceAlertMinRecalls": 20,
    "memoryLowConfidenceAlertRate": 0.5,
}
