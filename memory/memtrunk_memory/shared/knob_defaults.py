"""Defaults for every admin-tunable key the memory package persists in ``memory_setting``.

The literals mirror the env-level defaults of ``MemorySettings`` and exist for readers of this
dict; ``MEMORY_ENV_SEEDED`` names the keys whose default is the live env value instead.

The literals live in one module for each topic, as named groups. A new default goes into a group of
its topic. This module composes the groups and is the only import surface.
"""

from __future__ import annotations

from typing import Any

from . import extensions
from .knob_defaults_consolidation import (
    DEDUP_KNOB_DEFAULTS,
    DIGEST_KNOB_DEFAULTS,
    PIPELINE_KNOB_DEFAULTS,
    QUEUE_KNOB_DEFAULTS,
)
from .knob_defaults_ingest import (
    DOC_CAPTURE_AND_LANE_KNOB_DEFAULTS,
    EMBEDDER_PUSH_KNOB_DEFAULTS,
    ENRICHMENT_KNOB_DEFAULTS,
)
from .knob_defaults_lifecycle import (
    EMBEDDER_HEALTH_KNOB_DEFAULTS,
    INSTRUMENT_KNOB_DEFAULTS,
    RETENTION_KNOB_DEFAULTS,
)
from .knob_defaults_recall import (
    GUARDRAIL_KNOB_DEFAULTS,
    LOOP_AND_SHARING_KNOB_DEFAULTS,
    RANKING_KNOB_DEFAULTS,
    RETRIEVAL_KNOB_DEFAULTS,
    SWITCH_KNOB_DEFAULTS,
)
from .knob_defaults_recall_content import RECALL_CONTENT_KNOB_DEFAULTS
from .knob_defaults_recall_limits import RECALL_LIMIT_KNOB_DEFAULTS

# The order of the groups is the key order of the merged dict.
KNOB_DEFAULT_GROUPS: tuple[dict[str, Any], ...] = (
    INSTRUMENT_KNOB_DEFAULTS,
    ENRICHMENT_KNOB_DEFAULTS,
    RANKING_KNOB_DEFAULTS,
    DEDUP_KNOB_DEFAULTS,
    RETRIEVAL_KNOB_DEFAULTS,
    DOC_CAPTURE_AND_LANE_KNOB_DEFAULTS,
    DIGEST_KNOB_DEFAULTS,
    EMBEDDER_PUSH_KNOB_DEFAULTS,
    RETENTION_KNOB_DEFAULTS,
    SWITCH_KNOB_DEFAULTS,
    PIPELINE_KNOB_DEFAULTS,
    LOOP_AND_SHARING_KNOB_DEFAULTS,
    EMBEDDER_HEALTH_KNOB_DEFAULTS,
    GUARDRAIL_KNOB_DEFAULTS,
    QUEUE_KNOB_DEFAULTS,
    RECALL_CONTENT_KNOB_DEFAULTS,
    RECALL_LIMIT_KNOB_DEFAULTS,
)

MEMORY_KNOB_DEFAULTS: dict[str, Any] = {
    key: value for group in KNOB_DEFAULT_GROUPS for key, value in group.items()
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
