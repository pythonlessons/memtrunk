"""Knob defaults for consolidation: the pipeline switches, dedup, the digests and the queue."""

from __future__ import annotations

from typing import Any

DEDUP_KNOB_DEFAULTS: dict[str, Any] = {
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
}

DIGEST_KNOB_DEFAULTS: dict[str, Any] = {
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
}

PIPELINE_KNOB_DEFAULTS: dict[str, Any] = {
    # Tiered consolidation master switch (default ON): the background
    # working->episodic->semantic->procedural pipeline. A session still needs the
    # per-project consolidation gate and a summarizer before a digest runs. Same API-only
    # surfacing as the enrichment and injection switches. Knowledge-tier docs are NOT gated here —
    # doc-harvest piggybacks on sessionContentCaptureEnabled (+ the requester's own
    # sessionContentOptIn) rather than a standalone worker/env var.
    "memoryConsolidationEnabled": True,
    "memoryAgentReportedEnabled": None,
    # That pipeline's cadence and the idle gap after which a working-tier
    # session is considered finished and eligible for consolidation.
    "memoryConsolidationIntervalSec": 500,
    "memoryConsolidationIdleSec": 1800,
}

QUEUE_KNOB_DEFAULTS: dict[str, Any] = {
    # Durable claimable consolidation queue. API-only tunables (no dedicated
    # settings route; surfaced/edited via the memory settings API). The
    # worker reads each with a fail-safe default, so an unset key never breaks it.
    "consolidationBatchSize": 64,  # jobs claimed per tick
    # Model calls of the digest in one run of a job (one call for each chunk), 0 to 100. 0 is no
    # limit. A longer session takes several runs, and each run stores one digest.
    "consolidationMaxChunksPerRun": 12,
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
    # user overlap and the results still store in claim order. An early call whose known facts
    # changed is dropped and made again, so a value above 1 can cost a few more calls.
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
    # Later chances of a dead job, 0 to 50 (0 turns them off), and the base delay in seconds,
    # 60 to 86400. The delay doubles with each revive, at most one day. See dead_revive.py.
    "consolidationDeadReviveMax": 5,
    "consolidationDeadReviveBackoffSec": 3600,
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
    # statement_timeout, applied as the first statement of the worker's write transactions
    # and of the short sessions that read for an ingest plan
    # (apply_worker_statement_timeout); every other memory-pool transaction keeps the
    # listener's 5s request-path default unchanged.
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
