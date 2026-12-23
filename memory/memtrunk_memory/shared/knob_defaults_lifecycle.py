"""Knob defaults for retention, the archive, the turn facts and the health of the instruments."""

from __future__ import annotations

from typing import Any

INSTRUMENT_KNOB_DEFAULTS: dict[str, Any] = {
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
}

RETENTION_KNOB_DEFAULTS: dict[str, Any] = {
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
}

EMBEDDER_HEALTH_KNOB_DEFAULTS: dict[str, Any] = {
    # Admin alerting on sustained embedder outage. Throttle is a bucket width (hours) so
    # blue+green colors racing the same tick dedupe to the same bucket key;
    # min-consecutive-failures avoids alerting on a single transient probe. Read by the
    # memory service's embedder health sampler.
    "embedderHealthAlertsEnabled": True,
    "embedderHealthThrottleHours": 12,
    "embedderHealthMinConsecutiveFailures": 2,
}
