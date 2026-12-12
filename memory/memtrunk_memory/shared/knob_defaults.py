"""Defaults for every admin-tunable key the memory package persists in ``memory_setting``.

The literals mirror the env-level defaults of ``MemorySettings`` and exist for readers of this
dict; ``MEMORY_ENV_SEEDED`` names the keys whose default is the live env value instead.
"""

from __future__ import annotations

from typing import Any

from . import extensions

MEMORY_KNOB_DEFAULTS: dict[str, Any] = {
    # memoryInjectionEvent (memory-injection-quality instrument) — retention
    # window for the append-only per-injection event record; no write toggle exists
    # (the event is written unconditionally, mirroring memory_recall_stat). Matches
    # sessionContentRetentionDays, the outer bound of the assistant-text join.
    "memoryInjectionEventRetentionDays": 30,
    # Age window for the capture inbox (memory_capture_turn), swept by the enrichment loop's
    # periodic sweep and independent of the gateway's sessionContentRetentionDays. Turns marked
    # retentionExempt (imported transcripts, direct ingest) are never swept. A pure DB knob with
    # no Settings field, like memoryInjectionEventRetentionDays above. Matches the gateway
    # window's default, and the migration seeds an admin-chosen gateway value into this key.
    "memoryCaptureRetentionDays": 30,
    # Outcome scorer (memory/observability/injection_signal_worker.py)
    # -- unscored-row batch size per tick, promoted to its own knob so it
    # is no longer read off periodic_prune_batch_size (a shared knob documented for
    # nine unrelated single-row DELETE sweepers, not this worker). Tri-state, same
    # pattern as every other knob_registry row (inherit
    # MEMORY_INJECTION_SIGNAL_BATCH_SIZE; not in MEMORY_ENV_SEEDED). Resolved at the read
    # site (memory/observability/injection_signal_worker.py).
    "memoryInjectionSignalBatchSize": None,
    # memory — master switches (both default ON). Enrichment
    # builds the memory index; injection recalls it into live Claude requests. Surfaced
    # API-only via set_server_settings (parity with sessionContentCaptureEnabled — no
    # dedicated /settings route, no frontend toggle); per-user opt-in is User.memoryEnabled.
    "memoryEnrichmentEnabled": True,
    # Live-tunable duty-cycle pause (ms, 0 = off)
    # between background enrichment embeds — protects 1-vCPU hosts from CPU
    # starvation while a backlog drains. The EFFECTIVE throttle is
    # max(this, the MEMORY_ENRICHMENT_THROTTLE_MS env default): stricter wins,
    # so a deploy-time floor can't be silently lowered from the UI.
    "memoryEnrichmentThrottleMs": 200,
    # Ceiling for the jobs-role enrichment tick's AIMD adaptive
    # embed batch size (embed_worker_state.batchCeiling persists the live,
    # possibly-lower, adaptive value across restarts; this is the operator-set
    # ceiling it AIMD-grows toward, not the live batch size itself). Default
    # from env MEMORY_ENRICHMENT_BATCH_SIZE (see _default_settings()).
    "memoryEnrichmentBatchSize": 16,  # default overridden in _default_settings() from env
    # The rest of the enrichment loop's shape, promoted from env-only to
    # live-tunable so an operator who diagnoses a slow backlog can act on the
    # diagnosis without a redeploy. Every one of these is env-seeded in
    # _default_settings() and re-read per tick by the jobs-role worker.
    "memoryEnrichmentIntervalSec": 10,  # tick cadence; 0 at the env level still disables
    "memorySweepEveryNTicks": 360,  # retention sweep runs every Nth tick
    "memoryChunkBackfillEveryNTicks": 6,  # chunk backfill runs every Nth tick
    # OOM backstop the AIMD ceiling is clamped to, now operator-tunable.
    # enrichment.py::_BATCH_HARD_CAP_MAX (64) remains the absolute guard.
    "memoryEnrichmentBatchHardCap": 24,
    # Quarantine backoff for a row the embedder REFUSES (doubles per attempt).
    "memoryEmbedFailureBackoffBaseSec": 300.0,
    "memoryEmbedFailureBackoffMaxSec": 86400.0,
    # Backlog-drain mode for the same re-embed sweep (default OFF).
    # The sweep already selects NULL-embedding rows but orders them id DESC:
    # newest-first is a LIFO, and
    # fresh NULL rows keep arriving at the head whenever the embedder flaps, so
    # a large never-attempted tail never reaches the front of the queue. ON
    # flips that one page to oldest-first (FIFO) so the tail provably converges,
    # at the cost of newly captured rows becoming searchable later. Read fresh
    # by the jobs-role tick (a web-role process cannot drain), so it
    # takes effect on the next tick with no restart. Selection limit is
    # unchanged either way: drain never widens the embed request (OOM lever).
    "memoryEmbedBacklogDrain": False,
    # Per-turn embedding chunking (default ON): additive chunk-write
    # pass inside the same reembed sweep tick (memory/shared/chunking.py::split_into_
    # chunks), OR'd with the memory_chunk_enabled env floor. Flag OFF is
    # byte-identical to no chunking — enrich_batch/reembed_batch's existing
    # embed convergence is untouched either way.
    "memoryChunkingEnabled": True,
    # Chunk geometry for that same pass: window width, overlap, and the
    # content length below which a memory is left unchunked. Live-tunable because
    # the right geometry is corpus-dependent and only observable on real data.
    "memoryChunkTargetChars": 900,
    "memoryChunkOverlapChars": 120,
    "memoryChunkMinContentChars": 900,
    # The shortest captured turn still worth promoting into a memory; 0
    # keeps every turn. Tri-state, so None here and the real default lives on MemorySettings: a
    # literal would be what the resolver reads instead of the live env value.
    "memoryMinContentChars": None,
    # Embedder-sidecar connection, settable at runtime from the Memory
    # page: a non-empty URL upgrades the default in-process ("onnx") providers
    # to "remote" without a restart (model singletons reset on change). Empty =
    # env-configured behavior. The token is WRITE-ONLY through the API — reads
    # expose only a boolean `memoryEmbedderAuthTokenSet`.
    "memoryEmbedderUrl": "",
    "memoryEmbedderAuthToken": "",
    # N-endpoint priority failover: ordered [{"url": ..., "authToken": ...}, ...].
    # Empty (default) falls back to memoryEmbedderUrl/-AuthToken above plus the numbered
    # MEMORY_EMBEDDER_URL_2/_3 env vars (memory/clients/embedder_client.py:
    # effective_embedder_endpoints()). A non-empty array here WINS OUTRIGHT, verbatim, in
    # order — index 0 becomes the new primary, superseding memoryEmbedderUrl entirely
    # rather than merging with it.
    "memoryEmbedderEndpoints": [],
    # Per-request timeout for that sidecar. Captured when the httpx client
    # is constructed, so a change resets the model singletons.
    "memoryEmbedderTimeoutSec": 30.0,
    # Weighted concurrent embedder routing: the EMA smoothing factor for
    # the adaptive per-endpoint weight (memory/clients/embedder_weights.py), tri-state
    # like every other knob_registry row (inherit
    # MEMORY_EMBEDDER_ADAPTIVE_WEIGHT_SMOOTHING; not in MEMORY_ENV_SEEDED). Resolved at its
    # own read site (embedder_weights.effective_embedder_adaptive_weight_smoothing).
    "memoryEmbedderAdaptiveWeightSmoothing": None,
    # Promoted from env-only, same tri-state None (inherit MEMORY_MMR_LAMBDA /
    # MEMORY_HNSW_EF_SEARCH / MEMORY_HNSW_ITERATIVE_SCAN / MEMORY_SUMMARY_MAX_CHARS /
    # MEMORY_CONTAMINATION_SHADOW_ENABLED / MEMORY_INJECTION_SIGNAL_SCAN_INTERVAL_SEC /
    # MEMORY_INJECTION_EVENT_SWEEP_INTERVAL_SEC; none is in MEMORY_ENV_SEEDED). Resolved at the
    # read sites (memory/retrieval/recall.py, memory/repositories/session_memory.py,
    # memory/ingestion/summarizer.py, consolidation.py, memory/observability/
    # injection_signal_worker.py, memory/shared/runtime_config.py).
    "memoryMmrLambda": None,
    "memoryHnswEfSearch": None,
    "memoryHnswIterativeScan": None,
    "memoryPackerMode": None,
    "memorySummaryMaxChars": None,
    "memoryContaminationShadowEnabled": None,
    "memoryInjectionSignalScanIntervalSec": None,
    "memoryInjectionEventSweepIntervalSec": None,
    # Cross-encoder rerank knobs, promoted from env-only. Tri-state:
    # None = inherit the env default (MEMORY_RERANKER_PROVIDER / MEMORY_RERANK_MAX_CHARS),
    # so an operator's env choice is never silently overridden by a persisted row.
    # NOT in MEMORY_ENV_SEEDED for that reason. Resolved at the read site
    # (memory/clients/embedder_client.py, memory/retrieval/rerank.py).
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
    # embedder can stay high until the process restarts. These figures are observations, not
    # guarantees. A live test on a production host on 2026-11-24 showed RSS at 597 MB after a
    # disable and a rise of 36 MB after the enable. A container test on aarch64 Linux used a fake
    # embedding model and the real reranker. The release alone returned 15 to 30 MB, and
    # malloc_trim(0) returned about 10 MB more.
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
    # The LLM dedup adjudicator ladder, the known-facts digest block, the
    # structural fact-quality gate and the retro dedup sweep, on the same tri-state None
    # (inherit MEMORY_DEDUP_* / MEMORY_KNOWN_FACTS_* / MEMORY_FACT_QUALITY_GATE_ENABLED /
    # MEMORY_SEMANTIC_DUPLICATE_CEILING; none of them is in MEMORY_ENV_SEEDED). Every numeric
    # one resolves through optional_int_setting/optional_float_setting: a stored 0/0.0 is
    # a real value (no known facts, no sweep spend allowed, fold everything) rather than
    # "inherit". Resolved at the read sites (memory/ingestion/adjudicator.py,
    # consolidation.py, dedup_sweep.py, summarizer.py).
    "memoryDedupCandidateFloor": None,
    "memoryDedupAdjudicatorEnabled": None,
    "memoryDedupAdjudicatorConfidenceBar": None,
    "memoryDedupCandidatesPerFact": None,
    "memoryKnownFactsEnabled": None,
    "memoryKnownFactsK": None,
    "memoryKnownFactsMaxChars": None,
    "memoryFactQualityGateEnabled": None,
    "memoryDigestPitfallEnabled": None,
    "memoryDedupSweepEnabled": None,
    "memoryDedupSweepMaxClustersPerCall": None,
    "memoryDedupSweepDailySpendCapUsd": None,
    "memorySemanticDuplicateCeiling": None,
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
    "memoryDecayEveryNTicks": None,
    # Doc-capture size/count block, same tri-state None (inherit
    # MEMORY_DOC_CAPTURE_MAX_DOC_BYTES / MEMORY_DOC_CAPTURE_MAX_DOCS_PER_REQUEST; neither is
    # in MEMORY_ENV_SEEDED). Both resolve through plain int_setting — unlike the decay block
    # above, their 0 is DESTRUCTIVE, not meaningful (proved by execution against
    # the host's extract_doc_events; see memory/shared/doc_capture.py).
    "memoryDocCaptureMaxDocBytes": None,
    "memoryDocCaptureMaxDocsPerRequest": None,
    # Final two of this promotion program, same tri-state None (inherit
    # MEMORY_REEMBED_STALL_WARN_TICKS / MEMORY_EMBEDDING_PROVIDER; neither is in
    # MEMORY_ENV_SEEDED). memoryReembedStallWarnTicks resolves through optional_int_setting —
    # its 0 is MEANINGFUL, not destructive (both enrichment.py read sites guard with
    # `if threshold > 0`, so a stored 0 is a real "never warn"). memoryEmbedderEnabled is
    # the same bool-over-str-env shape as memoryRerankerEnabled above: the stored bool
    # gates and promotes the str env field it shadows, not a field of its own. Resolved
    # at the read sites (memory/ingestion/enrichment.py, memory/clients/embedder_client.py).
    "memoryReembedStallWarnTicks": None,
    "memoryEmbedderEnabled": None,
    # The enrichment priority lane, same tri-state None (inherit
    # MEMORY_ENRICHMENT_LIVE_SHARE_PCT / MEMORY_ENRICHMENT_LIVE_WINDOW_SEC; neither is in
    # MEMORY_ENV_SEEDED). memoryEnrichmentLiveSharePct resolves through optional_int_setting —
    # its 0 is MEANINGFUL ("turn the lane off, drain pure FIFO"), not destructive.
    # memoryEnrichmentLiveWindowSec resolves through plain int_setting: its lo=2 floor
    # (the recorder's flush debounce) makes 0 unstorable, so there is no stored zero to
    # preserve. Resolved at the read site (memory/ingestion/enrichment.py).
    "memoryEnrichmentLiveSharePct": None,
    "memoryEnrichmentLiveWindowSec": None,
    # The live-session consolidation trigger, same tri-state None (inherit
    # MEMORY_CONSOLIDATION_WINDOW_CHARS; not in MEMORY_ENV_SEEDED). optional_int_setting, because
    # its 0 is MEANINGFUL — "turn the size trigger off, drain idle-only" — and is the whole
    # feature's kill switch. Resolved at the read site (memory/ingestion/consolidation.py).
    "memoryConsolidationWindowChars": None,
    # The per-call transcript budget and synthesis-tier switch, same tri-state None
    # (inherit MEMORY_DIGEST_CHUNK_CHARS / MEMORY_SYNTHESIS_ENABLED; neither in
    # MEMORY_ENV_SEEDED). int_setting and bool_setting respectively — digestChunkChars has no
    # meaningful 0 (its lo is one full-size turn), and the switch is a plain gate.
    # Resolved at the read sites (memory/ingestion/summarizer.py, ingestion/consolidation.py).
    "digestChunkChars": None,
    "memorySynthesisEnabled": None,
    # The embedder-onnx-batch-admin knob (with a [1, 8] ceiling): the
    # EMBEDDER's own internal ONNX forward-pass sub-batch size, admin-pushed to
    # the embedder's POST/DELETE /config (memory/clients/embedder_client.py) —
    # NOT resolved here at all. Deliberately absent from MEMORY_ENV_SEEDED and outside
    # the knob registry: the real env default (EMBEDDER_ONNX_BATCH_SIZE)
    # lives in the EMBEDDER's own process, invisible to this gateway, so there is
    # no Settings field for a resolver to fall back to — same shape as
    # memoryAdminAccess, a pure DB switch. None means "never pinned by an admin";
    # the settings PUT handler reads this RAW value and pushes it only when it is not None,
    # so an untouched row never overwrites a legitimate host env override. The embedder keeps the
    # pushed value in process memory. After an embedder restart it stays on its env default until
    # an admin saves the knob again, because the health sampler resyncs only the reranker switch.
    "memoryEmbedderOnnxBatchSize": None,
    "memoryRetentionDays": 36500,
    # How memoryRetentionDays is counted. "active-days" (default) —
    # the clock ticks only on days the (user, project) scope had captured
    # activity, so dormant projects keep their memory (a 60-day team pause
    # consumes zero retention); "calendar-days" — the legacy wall-clock sweep.
    "memoryRetentionMode": "active-days",
    # What the retention sweep does with an expired memory. "delete" (default) removes it.
    # "retain-inactive" archives it first, in the same transaction, then removes the live row.
    # A closed default: no stored text outlives the retention window unless an admin chooses it.
    # DB-only, like memoryRetentionDays.
    "memoryRetentionAction": "delete",
    # Days that an archived memory stays before the sweep deletes it. 0 keeps it for ever. The
    # valid range is [0, 3650]. DB-only.
    "memoryInactiveRetentionDays": 0,
    # Gate of the archive export operation. Off by default. DB-only.
    "memoryArchiveExportEnabled": False,
    # Whether a new agent report is also mined for typed semantic and procedural rows. Off by
    # default: the mining is one more paid call per report. DB-only.
    "memoryAgentReportFactsEnabled": False,
    # The subagent turn-facts stage mines the raw assistant text of a finished subagent run for
    # typed rows. All four keys are DB-only, and the stage is off until an admin sets a mode and
    # lists a user. Mode: off, shadow (hidden rows) or on (live rows, with a holdout share).
    # The list holds the user ids that may run it, and an empty list means nobody. The two shares
    # are percents: the spend share of the daily digest cap (0 to 40) and the share of runs that
    # write live rows in mode on (0 to 100).
    "memorySubagentTurnFactsMode": "off",
    "memorySubagentTurnFactsUserIds": [],
    "memorySubagentTurnFactsSpendSharePct": 20,
    "memorySubagentTurnFactsOnSharePct": 100,
    "memoryInjectionEnabled": True,
    # Tiered consolidation master switch (default ON): the background
    # working->episodic->semantic->procedural pipeline. A session still needs the
    # per-project consolidation gate and a summarizer before a digest runs. Same API-only
    # surfacing as the two switches above. Knowledge-tier docs are NOT gated here —
    # doc-harvest piggybacks on sessionContentCaptureEnabled (+ the requester's own
    # sessionContentOptIn) rather than a standalone worker/env var.
    "memoryConsolidationEnabled": True,
    "memoryAgentReportedEnabled": None,
    # That pipeline's cadence and the idle gap after which a working-tier
    # session is considered finished and eligible for consolidation.
    "memoryConsolidationIntervalSec": 500,
    "memoryConsolidationIdleSec": 1800,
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
    # Cross-user memory sharing per project (default ON): when True, a recall
    # for a project the caller shares widens to that project's share pool
    # (memory_project_share). Strictly independent of memoryAdminAccess above — that one
    # SUBSTITUTES another user's scope for an admin's read, this one POOLS consenting
    # peers into a proxy recall; the two never combine.
    "memoryProjectSharingEnabled": True,
    # Admin alerting on sustained embedder outage. Throttle is a bucket width (hours) so
    # blue+green colors racing the same tick dedupe to the same bucket key;
    # min-consecutive-failures avoids alerting on a single transient probe. Read by the
    # memory service's embedder health sampler.
    "embedderHealthAlertsEnabled": True,
    "embedderHealthThrottleHours": 12,
    "embedderHealthMinConsecutiveFailures": 2,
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
    # block above: fire an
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
    # Durable claimable consolidation queue. API-only tunables (no dedicated
    # settings route; surfaced/edited via the memory settings API). The
    # worker reads each with a fail-safe default, so an unset key never breaks it.
    "consolidationBatchSize": 64,  # jobs claimed per tick
    "consolidationPromoteChunkSize": 500,  # promote/stamp UPDATE chunk size
    # Digest call-start ceiling, requests/minute. <= 0 (and None) = UNLIMITED,
    # the OPPOSITE polarity from dailyDigestSpendCapUsd below, whose stored 0 reads as
    # "unset, inherit the default". The regime this binds in (fast upstream rejections,
    # not healthy operation) is documented at consolidation.py's _QUEUE_DEFAULTS; see also
    # memory/ingestion/consolidation_throttle.py.
    "consolidationMaxRequestsPerMinute": 60.0,
    "consolidationMaxConcurrency": 5,  # in-flight digests per tick (semaphore)
    # Digest calls of ONE user that may be in flight together. The host bound is 1 to 8 and
    # _lookahead_for clamps to the same range. 1 is the sequential run. Above 1 the calls of one
    # user overlap and the results still store in claim order. No effect while known facts are on.
    "consolidationLookahead": 1,
    "consolidationBackoffBaseSec": 60,  # failed-job retry backoff base (x 2**attempts)
    "consolidationBackoffMaxSec": 3600,  # backoff ceiling
    # How long an item may publish NO progress before it is cancelled
    # (progress-based liveness, not a wall-clock budget). Must sit above the slowest
    # single unit of work (one summarizer completion, or one DB step already capped by
    # consolidationStatementTimeoutMs) and below the watchdog's stale window —
    # the settings PUT validates the latter directly against THIS key
    # (in the host), not against the ceiling below anymore.
    "consolidationStallTimeoutSec": 300,
    # The ABSOLUTE backstop for a pathological item that trickles progress
    # forever, NOT an expected budget (it was the latter, chunk-scaled, until
    # progress-based liveness replaced the guessed per-item deadline). The default is 2400
    # seconds. A session that needs longer than that needs a higher stored value. No longer
    # paired with the watchdog window — consolidationStallTimeoutSec above is.
    "consolidationItemDeadlineMaxSec": 2400,
    "consolidationDeadLetterThreshold": 5,  # attempts before a job parks as dead
    # Legacy leg — orphaned-claim reaper lease for a claim with NO progress
    # heartbeat (a worker that crashed before its first unit of work, or an older
    # blue-green colour). Progress-based liveness removed the
    # max(this, 2 * consolidationItemDeadlineMaxSec)
    # floor this used to apply — a persisted heartbeat now answers "is it still working?"
    # directly and far more truthfully than a claimedAt-age guess. The default is 900
    # seconds. The heartbeat leg (2 * consolidationStallTimeoutSec,
    # effective_heartbeat_cutoff_sec) reclaims a genuinely wedged claim sooner; see
    # consolidation.py.
    "consolidationClaimLeaseSec": 900,
    # Worker-side override of the memory-pool listener's 5s SET LOCAL
    # statement_timeout, applied as the first statement inside _digest_and_store's own
    # write transaction only (_apply_worker_statement_timeout); every other
    # memory-pool transaction keeps the listener's 5s request-path default unchanged.
    "consolidationStatementTimeoutMs": 60000,
    "dailyDigestSpendCapUsd": 100.0,  # per-user/day estimated LLM-digest spend cap (soft)
    # Fairness fix: how long a gate-off/budget-lookup-error release defers
    # nextAttemptAt so the skipped job steps out of the claim window instead of
    # starving another user's eligible job behind it (see consolidation_jobs.release).
    "consolidationGateDeferSec": 600,
    # Fault-deferral (budget/gate lookup error, no summarizer) backoff
    # ceiling: defer = min(consolidationGateDeferSec * 2**deferrals, this). Deliberate
    # (gate-off/budget-cap) cadence is unaffected — it always defers by the plain
    # consolidationGateDeferSec above.
    "consolidationGateDeferMaxSec": 3600,
    # Consecutive SAME-reason fault deferrals before one deduped
    # admin notification fires per reason per UTC day.
    "consolidationFaultDeferAlertThreshold": 5,
    "digestMaxTurns": 120,  # cap on ONE summarizer call's transcript (context guard)
    "digestChunkTurns": 60,  # map-reduce chunk size for an oversized session
    # Gate a ONE-TIME retry with a DOUBLED max-tokens budget (capped at
    # _TRUNCATION_RETRY_MAX_TOKENS=16384) when a digest completion is detected as
    # truncated (max_tokens/length stop reason), before falling back to the next
    # summarizer candidate. Distinct from the separate, always-on stricter-prompt
    # retry on a failed quality gate (_digest_one) — that one is not gated by this
    # setting (consumed by summarizer.py).
    "digestTruncationRetryEnabled": True,
}


def all_knob_defaults() -> dict[str, Any]:
    """The shipped defaults plus the keys that registered extensions add."""
    return {**MEMORY_KNOB_DEFAULTS, **extensions.get_knob_defaults()}


# Settings key -> MemorySettings attribute whose env value seeds the default, so the Memory page
# shows the real effective value instead of a literal placeholder that a deployment's env has
# already overridden.
MEMORY_ENV_SEEDED: dict[str, str] = {
    "memoryEnrichmentBatchSize": "memory_enrichment_batch_size",
    "memoryEnrichmentIntervalSec": "memory_enrichment_interval_sec",
    "memorySweepEveryNTicks": "memory_sweep_every_n_ticks",
    "memoryChunkBackfillEveryNTicks": "memory_chunk_backfill_every_n_ticks",
    "memoryEnrichmentBatchHardCap": "memory_enrichment_batch_hard_cap",
    "memoryEmbedFailureBackoffBaseSec": "memory_embed_failure_backoff_base_sec",
    "memoryEmbedFailureBackoffMaxSec": "memory_embed_failure_backoff_max_sec",
    "memoryEmbedderTimeoutSec": "memory_embedder_timeout_sec",
    "memoryChunkTargetChars": "memory_chunk_target_chars",
    "memoryChunkOverlapChars": "memory_chunk_overlap_chars",
    "memoryChunkMinContentChars": "memory_chunk_min_content_chars",
    "memoryConsolidationIntervalSec": "memory_consolidation_interval_sec",
    "memoryConsolidationIdleSec": "memory_consolidation_idle_sec",
    "memoryLoopSentinelWindowChars": "memory_loop_sentinel_window_chars",
    "memoryLoopSentinelWindowMs": "memory_loop_sentinel_window_ms",
    "memoryLedgerEnabled": "memory_ledger_enabled",
    "memoryLedgerMaxEntries": "memory_ledger_max_entries",
    "memoryLedgerIdleMinutes": "memory_ledger_idle_minutes",
}
