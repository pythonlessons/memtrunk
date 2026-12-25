"""Knob defaults for capture, enrichment, chunking, the embedder and the doc capture."""

from __future__ import annotations

from typing import Any

ENRICHMENT_KNOB_DEFAULTS: dict[str, Any] = {
    "memoryInjectionSignalBatchSize": None,
    # memory — master switches (both default ON). Enrichment
    # builds the memory index; injection recalls it into live Claude requests. Surfaced
    # API-only via set_server_settings (same as sessionContentCaptureEnabled — no
    # dedicated /settings route, no frontend toggle); per-user opt-in is User.memoryEnabled.
    "memoryEnrichmentEnabled": True,
    # Live-tunable duty-cycle pause (ms, 0 = off)
    # between background enrichment embeds — protects 1-vCPU hosts from CPU
    # starvation while a backlog drains. The EFFECTIVE throttle is
    # max(this, the MEMORY_ENRICHMENT_THROTTLE_MS env default): stricter wins,
    # so a deploy-time floor can't be silently lowered from the UI.
    "memoryEnrichmentThrottleMs": 200,
    # Minutes between full searches of the capture inbox, tri-state like every registry row
    # (inherit MEMORY_ENRICHMENT_RESCAN_MINUTES). 0 keeps no backlog cursor.
    "memoryEnrichmentRescanMinutes": None,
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
    # MEMORY_EMBEDDER_URL_2/_3 env vars (memory/clients/embedder_endpoints.py:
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
}

DOC_CAPTURE_AND_LANE_KNOB_DEFAULTS: dict[str, Any] = {
    # Doc-capture size/count block, same tri-state None (inherit
    # MEMORY_DOC_CAPTURE_MAX_DOC_BYTES / MEMORY_DOC_CAPTURE_MAX_DOCS_PER_REQUEST; neither is
    # in MEMORY_ENV_SEEDED). Both resolve through plain int_setting — unlike the decay keys,
    # their 0 is DESTRUCTIVE, not meaningful (proved by execution against
    # the host's extract_doc_events; see memory/shared/doc_capture.py).
    "memoryDocCaptureMaxDocBytes": None,
    "memoryDocCaptureMaxDocsPerRequest": None,
    # Final two of this promotion program, same tri-state None (inherit
    # MEMORY_REEMBED_STALL_WARN_TICKS / MEMORY_EMBEDDING_PROVIDER; neither is in
    # MEMORY_ENV_SEEDED). memoryReembedStallWarnTicks resolves through optional_int_setting —
    # its 0 is MEANINGFUL, not destructive (both enrichment.py read sites guard with
    # `if threshold > 0`, so a stored 0 is a real "never warn"). memoryEmbedderEnabled is
    # the same bool-over-str-env shape as memoryRerankerEnabled: the stored bool
    # gates and promotes the str env field it shadows, not a field of its own. Resolved
    # at the read sites (memory/ingestion/enrichment.py, memory/clients/embedder_endpoints.py).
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
}

EMBEDDER_PUSH_KNOB_DEFAULTS: dict[str, Any] = {
    # The embedder-onnx-batch-admin knob (with a [1, 8] ceiling): the
    # EMBEDDER's own internal ONNX forward-pass sub-batch size, admin-pushed to
    # the embedder's POST/DELETE /config (memory/clients/embedder_control.py) —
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
}
