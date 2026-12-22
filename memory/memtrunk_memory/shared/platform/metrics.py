"""Memory's own Prometheus series, on a memory-owned registry.

Every label is a bounded, low-cardinality bucket. Recording helpers isolate failures: a metrics
failure must never break memory work. A host that serves ``/metrics`` appends ``render()`` to its
own exposition; series that only a background worker produces are staged for a durable mirror
(``drain_jobs_metric_pending``) and re-published into this registry by ``apply_jobs_metric_totals``.
"""

from __future__ import annotations

from typing import Any, Literal

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from .logs import logger

# Per-fact outcomes of the semantic-consolidation decision. Aggregate only:
# memory/observability/recall_metrics.py's tenant-keyed buffers carry raw query text and
# feed a non-admin route, so this scrape-side counter deliberately has no user, project, or
# text label. band1_reinforce is the cheap verbatim fold; insert_only is a claim with no
# candidate at all; every adjudicated_* is an LLM verdict actually applied, and every
# adjudicator_* is a fail-open path where the verdict could not be obtained or could not be
# trusted — so a corpus retiring rows shows adjudicated_refinement/adjudicated_correction
# rising, and a sustained adjudicator_* series is the operational signal that dedup is
# effectively off.

_KNOWN_USEFULNESS_ITEM_KINDS = frozenset(
    {"rendered", "unrendered_candidate", "unrendered_pool", "abstained_candidate", "placebo"}
)

_KNOWN_USEFULNESS_JUDGE_OUTCOMES = frozenset(
    {
        "judged",
        "no_evidence",
        "deferred",
        "session_capped",
        "not_sampled",
        "unconfigured",
        "over_budget",
        "share_over_budget",
        "budget_error",
        "unavailable",
        "call_failed",
        "model_mismatch",
        "parse_failed",
        "timed_out",
        "raced",
        "error",
        "crosscheck_stale_started",
    }
)
# Closed failover reasons of the cross-model judge's chain hops; a hop outcome is not an event
# disposition, so these never join _KNOWN_USEFULNESS_JUDGE_OUTCOMES.
_KNOWN_USEFULNESS_CROSSCHECK_FAILOVER_REASONS = frozenset(
    {"quota", "rate_limited", "auth", "unavailable", "capacity", "connect", "model_unserved"}
)
# Closed failure classes of a finalized cross-model judge attempt: every failover reason plus the
# classes that end a case without a failover.
_KNOWN_USEFULNESS_CROSSCHECK_FAILURE_REASONS = _KNOWN_USEFULNESS_CROSSCHECK_FAILOVER_REASONS | {
    "pool_capacity",
    "http_error",
    "timeout",
    "transport",
    "other",
}
# One folded label value, ``<field>|<kind>``, so the jobs-process mirror keeps a single label name
# per series. Any pair outside this product counts as ``other``: no text from model output ever
# becomes a label value.
_USEFULNESS_EXTENDED_FIELDS = (
    "value",
    "alreadyKnown",
    "usefulShare",
    "possiblyOutdated",
    "duplicateOf",
    "blockEffect",
)
_USEFULNESS_EXTENDED_ISSUE_KINDS = ("missing", "forged", "coerced")
_KNOWN_USEFULNESS_EXTENDED_ISSUES = frozenset(
    f"{field}|{kind}"
    for field in _USEFULNESS_EXTENDED_FIELDS
    for kind in _USEFULNESS_EXTENDED_ISSUE_KINDS
)
_KNOWN_USEFULNESS_LABELS = frozenset(
    {
        "contradicted",
        "harmful_stale",
        "used",
        "relevant_unused",
        "irrelevant",
        "unjudgeable",
        "missing",
    }
)

_KNOWN_USEFULNESS_CONFIDENCE_SOURCES = frozenset(
    {"reported", "rescaled", "verbal", "clamped", "invalid", "absent"}
)

_KNOWN_FACT_INGEST_OUTCOMES = frozenset(
    {
        "band1_reinforce",
        "insert_only",
        "adjudicated_duplicate",
        "adjudicated_refinement",
        "adjudicated_correction",
        "adjudicated_distinct",
        "adjudicator_unavailable",
        "adjudicator_unconfigured",
        "adjudicator_parse_failed",
        "adjudicator_over_budget",
        "adjudicator_retirement_capped",
        "rejected_low_quality",
    }
)
_KNOWN_TURN_CONTAMINATION_OUTCOMES = frozenset({"flagged", "clean"})

_CONTAMINATION_REASONS = frozenset(
    {
        "instructionOverride",
        "roleReassignment",
        "systemDisclosure",
        "directiveHeader",
        "encodingAnomaly",
        "opaqueRun",
        "specialDensity",
        "tokenRepetition",
        "directiveDensity",
        "discussionContext",
    }
)

registry: CollectorRegistry
memory_http_requests_total: Counter
memory_http_request_duration_seconds: Histogram
memory_recall_dense_skipped_total: Counter
memory_recall_rerank_skipped_total: Counter
memory_recall_duration_seconds: Histogram
memory_ledger_hit_total: Counter
memory_ledger_miss_total: Counter
memory_ledger_diverged_total: Counter
memory_ledger_reset_total: Counter
memory_ledger_overflow_total: Counter
memory_fact_ingest_total: Counter
memory_usefulness_judge_total: Counter
memory_usefulness_labels_total: Counter
memory_usefulness_crosscheck_failover_total: Counter
memory_usefulness_crosscheck_failure_total: Counter
memory_usefulness_extended_issue_total: Counter
memory_usefulness_confidence_total: Counter
memory_contamination_attempts_total: Counter
memory_contamination_errors_total: Counter
memory_contamination_scores_total: Counter
memory_contamination_reasons_total: Counter
memory_embed_rows_total: Counter
memory_embed_batch_size: Gauge
memory_embed_rate_per_minute: Gauge
memory_turn_contamination_total: Counter
memory_turn_contamination_errors_total: Counter

# Jobs-role mirror state. `_jobs_metric_pending` accrues deltas in whichever process produced
# them; `_jobs_metric_applied` is the re-publishing colour's record of how much of each durable
# total it has already applied, so a scrape increments the real Counter by the difference and the
# series stays monotone across scrapes.
_jobs_metric_pending: dict[tuple[str, str], float] = {}
_jobs_metric_applied: dict[tuple[str, str], float] = {}
_MIRRORED_SERIES: dict[str, tuple[Any, str | None, str]] = {}


def _bucket_reason(reason: str, known: frozenset[str]) -> str:
    return reason if reason in known else "other"


def _build() -> None:
    global registry
    global memory_http_requests_total
    global memory_http_request_duration_seconds
    global memory_recall_dense_skipped_total
    global memory_recall_rerank_skipped_total
    global memory_recall_duration_seconds
    global memory_ledger_hit_total
    global memory_ledger_miss_total
    global memory_ledger_diverged_total
    global memory_ledger_reset_total
    global memory_ledger_overflow_total
    global memory_fact_ingest_total
    global memory_usefulness_judge_total
    global memory_usefulness_labels_total
    global memory_usefulness_crosscheck_failover_total
    global memory_usefulness_crosscheck_failure_total
    global memory_usefulness_extended_issue_total
    global memory_usefulness_confidence_total
    global memory_contamination_attempts_total
    global memory_contamination_errors_total
    global memory_contamination_scores_total
    global memory_contamination_reasons_total
    global memory_embed_rows_total
    global memory_embed_batch_size
    global memory_embed_rate_per_minute
    global memory_turn_contamination_total
    global memory_turn_contamination_errors_total
    global _MIRRORED_SERIES

    registry = CollectorRegistry()
    memory_http_requests_total = Counter(
        "memtrunk_memory_http_requests_total",
        "Total HTTP requests handled by the standalone memory service.",
        labelnames=("method", "route", "status"),
        registry=registry,
    )
    memory_http_request_duration_seconds = Histogram(
        "memtrunk_memory_http_request_duration_seconds",
        "Standalone memory service HTTP request latency in seconds.",
        labelnames=("method", "route"),
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
        registry=registry,
    )
    memory_recall_dense_skipped_total = Counter(
        "memtrunk_memory_recall_dense_skipped_total",
        "Memory recall requests where the dense-embedding search stream was "
        "skipped because the query embed call failed.",
        registry=registry,
    )
    memory_recall_rerank_skipped_total = Counter(
        "memtrunk_memory_recall_rerank_skipped_total",
        "Memory recall requests where cross-encoder rerank failed and the "
        "fused (unranked) order was returned instead.",
        registry=registry,
    )
    memory_recall_duration_seconds = Histogram(
        "memtrunk_memory_recall_duration_seconds",
        "Memory recall end-to-end latency in seconds, successful recalls only "
        "(sheds are tracked separately by memtrunk_memory_recall_shed_total).",
        buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 2),
        registry=registry,
    )
    memory_ledger_hit_total = Counter(
        "memtrunk_memory_ledger_hit_total",
        "Per-session memory-ledger lookups that found an existing ledger and it passed "
        "validation against the incoming request body.",
        registry=registry,
    )
    memory_ledger_miss_total = Counter(
        "memtrunk_memory_ledger_miss_total",
        "Per-session memory-ledger lookups that found no ledger for the request's pin key.",
        registry=registry,
    )
    memory_ledger_diverged_total = Counter(
        "memtrunk_memory_ledger_diverged_total",
        "Per-session memory-ledger lookups that found a ledger but failed validation against "
        "the incoming request body (e.g. a rewind, branch, or compaction).",
        registry=registry,
    )
    memory_ledger_reset_total = Counter(
        "memtrunk_memory_ledger_reset_total",
        "Per-session memory-ledger resets -- entries cleared after a divergence or an "
        "explicit reset.",
        registry=registry,
    )
    memory_ledger_overflow_total = Counter(
        "memtrunk_memory_ledger_overflow_total",
        "Per-session memory-ledger entries refused because the ledger's max-entries cap was "
        "already reached; the search still runs but its block is not ledgered.",
        registry=registry,
    )
    memory_fact_ingest_total = Counter(
        "memtrunk_memory_fact_ingest_total",
        "Semantic consolidation fact disposition outcomes, by outcome.",
        labelnames=("outcome",),
        registry=registry,
    )
    memory_usefulness_judge_total = Counter(
        "memtrunk_memory_usefulness_judge_total",
        "Per-memory usefulness judge dispositions, by outcome.",
        labelnames=("outcome",),
        registry=registry,
    )
    memory_usefulness_labels_total = Counter(
        "memtrunk_memory_usefulness_labels_total",
        "Per-memory usefulness judge verdicts, by label and item kind.",
        labelnames=("label", "item_kind"),
        registry=registry,
    )
    memory_usefulness_crosscheck_failover_total = Counter(
        "memtrunk_memory_usefulness_crosscheck_failover_total",
        "Cross-model usefulness judge chain failovers, by the closed reason the failed hop "
        "was definitively refused for. One increment per failover hop, never per event.",
        labelnames=("reason",),
        registry=registry,
    )
    memory_usefulness_crosscheck_failure_total = Counter(
        "memtrunk_memory_usefulness_crosscheck_failure_total",
        "Cross-model usefulness judge attempts that ended in a failure, by the closed failure "
        "class. One increment per finalized attempt, never per hop.",
        labelnames=("reason",),
        registry=registry,
    )
    memory_usefulness_extended_issue_total = Counter(
        "memtrunk_memory_usefulness_extended_issue_total",
        "Extended usefulness judge fields that the judge left out, forged or coerced, by the "
        "closed ``<field>|<kind>`` pair. One increment per issue, never per event.",
        labelnames=("issue",),
        registry=registry,
    )
    memory_usefulness_confidence_total = Counter(
        "memtrunk_memory_usefulness_confidence_total",
        "Provenance of the usefulness judge's per-item confidence, by source.",
        labelnames=("source",),
        registry=registry,
    )
    memory_contamination_attempts_total = Counter(
        "memtrunk_memory_contamination_attempts_total",
        "Successful shadow scoring attempts, not unique turns, by outcome.",
        labelnames=("outcome",),
        registry=registry,
    )
    memory_contamination_errors_total = Counter(
        "memtrunk_memory_contamination_errors_total",
        "Shadow scoring or observation failures; not clean outcomes.",
        registry=registry,
    )
    memory_contamination_scores_total = Counter(
        "memtrunk_memory_contamination_scores_total",
        "Shadow heuristic scores in fixed buckets, not calibrated probabilities.",
        labelnames=("bucket",),
        registry=registry,
    )
    memory_contamination_reasons_total = Counter(
        "memtrunk_memory_contamination_reasons_total",
        "Shadow scoring reasons from a fixed vocabulary.",
        labelnames=("reason",),
        registry=registry,
    )
    # Per-container/in-process only, and jobs/web are
    # separate containers — the Memory settings page reads the
    # embed_worker_state DB row instead of scraping these; these three are for
    # same-container /metrics scraping of the jobs container only.
    memory_embed_rows_total = Counter(
        "memtrunk_memory_embed_rows_total",
        "Memory rows embedded by the enrichment worker since this process started "
        "(cumulative — the rate gauge below is a rolling window, this is the "
        "Prometheus-native series to rate() over).",
        registry=registry,
    )
    memory_embed_batch_size = Gauge(
        "memtrunk_memory_embed_batch_size",
        "Live adaptive embed-request batch size B for the memory enrichment worker.",
        registry=registry,
    )
    memory_embed_rate_per_minute = Gauge(
        "memtrunk_memory_embed_rate_per_minute",
        "Rolling embed throughput in rows/minute for the memory enrichment worker.",
        registry=registry,
    )
    memory_turn_contamination_total = Counter(
        "memtrunk_memory_turn_contamination_total",
        "Captured turns scored by the contamination scorer, by outcome "
        "(flagged / clean). Denominator for the flag rate.",
        labelnames=("outcome",),
        registry=registry,
    )
    memory_turn_contamination_errors_total = Counter(
        "memtrunk_memory_turn_contamination_errors_total",
        "Turns the ingest contamination scorer failed to score at all. Its OWN "
        "series rather than a third outcome label on memtrunk_memory_turn_contamination_total, "
        "for the same reason that counter is separate from the per-fact one: an error is not a "
        "scored turn, so folding it in would silently change the denominator of the flag rate "
        "the scored series exists to measure. A scorer raising on every turn used to be "
        "indistinguishable from one finding everything clean.",
        registry=registry,
    )

    _MIRRORED_SERIES = {
        "memtrunk_memory_fact_ingest_total": (memory_fact_ingest_total, "outcome", "sum"),
        "memtrunk_memory_usefulness_crosscheck_failover_total": (
            memory_usefulness_crosscheck_failover_total,
            "reason",
            "sum",
        ),
        "memtrunk_memory_usefulness_crosscheck_failure_total": (
            memory_usefulness_crosscheck_failure_total,
            "reason",
            "sum",
        ),
        "memtrunk_memory_usefulness_extended_issue_total": (
            memory_usefulness_extended_issue_total,
            "issue",
            "sum",
        ),
        "memtrunk_memory_turn_contamination_total": (
            memory_turn_contamination_total,
            "outcome",
            "sum",
        ),
        "memtrunk_memory_turn_contamination_errors_total": (
            memory_turn_contamination_errors_total,
            None,
            "sum",
        ),
        "memtrunk_memory_embed_rows_total": (memory_embed_rows_total, None, "sum"),
        "memtrunk_memory_embed_batch_size": (memory_embed_batch_size, None, "gauge"),
        "memtrunk_memory_embed_rate_per_minute": (memory_embed_rate_per_minute, None, "gauge"),
    }
    _jobs_metric_applied.clear()


_build()


def record_contamination_score(score: float, reasons: tuple[str, ...]) -> None:
    """Record only bounded labels; the consolidation boundary isolates observer failures."""
    outcome = "flagged" if score >= 0.5 else "clean"
    if score == 0:
        bucket = "zero"
    elif score >= 0.5:
        bucket = "flagged"
    else:
        bucket = "below_threshold"
    memory_contamination_attempts_total.labels(outcome=outcome).inc()
    memory_contamination_scores_total.labels(bucket=bucket).inc()
    for reason in reasons:
        memory_contamination_reasons_total.labels(
            reason=_bucket_reason(reason, _CONTAMINATION_REASONS)
        ).inc()
    record_turn_contamination(outcome)


def record_contamination_error() -> None:
    """Count failures separately from the successfully scored population."""
    try:
        memory_contamination_errors_total.inc()
        record_turn_contamination_error()
    except Exception as exc:
        logger.warn(f"metrics.record_contamination_error failed: {exc}")


def record_memory_ledger_outcome(
    outcome: Literal["hit", "miss", "diverged", "reset", "overflow"],
) -> None:
    """Record a per-session memory-ledger lookup outcome. Never raises (bare
    swallow, no logger.warn -- matches recall_metrics.py's precedent for this
    same per-request path)."""
    try:
        match outcome:
            case "hit":
                memory_ledger_hit_total.inc()
            case "miss":
                memory_ledger_miss_total.inc()
            case "diverged":
                memory_ledger_diverged_total.inc()
            case "reset":
                memory_ledger_reset_total.inc()
            case "overflow":
                memory_ledger_overflow_total.inc()
            case _:
                pass
    except Exception:  # noqa: BLE001 -- metrics must never break the proxy
        pass


def record_memory_http_request(
    *, method: str, route: str, status: int, duration_seconds: float
) -> None:
    try:
        memory_http_requests_total.labels(method=method, route=route, status=str(status)).inc()
        memory_http_request_duration_seconds.labels(method=method, route=route).observe(
            duration_seconds
        )
    except Exception as exc:
        logger.warn(f"metrics.record_memory_http_request failed: {exc}")


def record_memory_recall_dense_skipped() -> None:
    try:
        memory_recall_dense_skipped_total.inc()
    except Exception as exc:
        logger.warn(f"metrics.record_memory_recall_dense_skipped failed: {exc}")


def record_memory_recall_rerank_skipped() -> None:
    try:
        memory_recall_rerank_skipped_total.inc()
    except Exception as exc:
        logger.warn(f"metrics.record_memory_recall_rerank_skipped failed: {exc}")


def record_memory_recall_duration(seconds: float) -> None:
    try:
        memory_recall_duration_seconds.observe(seconds)
    except Exception as exc:
        logger.warn(f"metrics.record_memory_recall_duration failed: {exc}")


def record_fact_ingest_outcome(outcome: str) -> None:
    try:
        bucket = _bucket_reason(outcome, _KNOWN_FACT_INGEST_OUTCOMES)
        memory_fact_ingest_total.labels(outcome=bucket).inc()
        accrue_jobs_metric("memtrunk_memory_fact_ingest_total", bucket, 1)
    except Exception as exc:
        logger.warn(f"metrics.record_fact_ingest_outcome failed: {exc}")


def record_turn_contamination(outcome: str) -> None:
    """Count one captured turn scored by the contamination scorer.

    Called for every scored turn, flagged or not: the flag rate the scorer exists to measure
    needs a denominator drawn from the same population, and borrowing one from the per-fact
    series would answer a different question.
    """
    try:
        bucket = _bucket_reason(outcome, _KNOWN_TURN_CONTAMINATION_OUTCOMES)
        memory_turn_contamination_total.labels(outcome=bucket).inc()
        accrue_jobs_metric("memtrunk_memory_turn_contamination_total", bucket, 1)
    except Exception as exc:
        logger.warn(f"metrics.record_turn_contamination failed: {exc}")


def record_turn_contamination_error() -> None:
    try:
        memory_turn_contamination_errors_total.inc()
        accrue_jobs_metric("memtrunk_memory_turn_contamination_errors_total", "", 1)
    except Exception as exc:
        logger.warn(f"metrics.record_turn_contamination_error failed: {exc}")


def record_usefulness_judge_outcome(outcome: str) -> None:
    try:
        bucket = _bucket_reason(outcome, _KNOWN_USEFULNESS_JUDGE_OUTCOMES)
        memory_usefulness_judge_total.labels(outcome=bucket).inc()
        accrue_jobs_metric("memtrunk_memory_usefulness_judge_total", bucket, 1)
    except Exception as exc:
        logger.warn(f"metrics.record_usefulness_judge_outcome failed: {exc}")


def record_usefulness_crosscheck_failover(reason: str) -> None:
    """Count one cross-model judge chain failover hop by its closed refusal reason."""
    try:
        bucket = _bucket_reason(reason, _KNOWN_USEFULNESS_CROSSCHECK_FAILOVER_REASONS)
        memory_usefulness_crosscheck_failover_total.labels(reason=bucket).inc()
        accrue_jobs_metric("memtrunk_memory_usefulness_crosscheck_failover_total", bucket, 1)
    except Exception as exc:
        logger.warn(f"metrics.record_usefulness_crosscheck_failover failed: {exc}")


def record_usefulness_crosscheck_failure(reason: str) -> None:
    """Count one finalized cross-model judge attempt by its closed failure class."""
    try:
        bucket = _bucket_reason(reason, _KNOWN_USEFULNESS_CROSSCHECK_FAILURE_REASONS)
        memory_usefulness_crosscheck_failure_total.labels(reason=bucket).inc()
        accrue_jobs_metric("memtrunk_memory_usefulness_crosscheck_failure_total", bucket, 1)
    except Exception as exc:
        logger.warn(f"metrics.record_usefulness_crosscheck_failure failed: {exc}")


def record_usefulness_extended_issue(field: str, kind: str) -> None:
    """Count one extended judge field issue under its closed ``<field>|<kind>`` label value."""
    try:
        bucket = _bucket_reason(f"{field}|{kind}", _KNOWN_USEFULNESS_EXTENDED_ISSUES)
        memory_usefulness_extended_issue_total.labels(issue=bucket).inc()
        accrue_jobs_metric("memtrunk_memory_usefulness_extended_issue_total", bucket, 1)
    except Exception as exc:
        logger.warn(f"metrics.record_usefulness_extended_issue failed: {exc}")


def record_usefulness_label(label: str, item_kind: str) -> None:
    try:
        label = _bucket_reason(label, _KNOWN_USEFULNESS_LABELS)
        item_kind = _bucket_reason(item_kind, _KNOWN_USEFULNESS_ITEM_KINDS)
        memory_usefulness_labels_total.labels(label=label, item_kind=item_kind).inc()
        accrue_jobs_metric("memtrunk_memory_usefulness_labels_total", f"{label}|{item_kind}", 1)
    except Exception as exc:
        logger.warn(f"metrics.record_usefulness_label failed: {exc}")


def record_usefulness_confidence(source: str) -> None:
    try:
        bucket = _bucket_reason(source, _KNOWN_USEFULNESS_CONFIDENCE_SOURCES)
        memory_usefulness_confidence_total.labels(source=bucket).inc()
        accrue_jobs_metric("memtrunk_memory_usefulness_confidence_total", bucket, 1)
    except Exception as exc:
        logger.warn(f"metrics.record_usefulness_confidence failed: {exc}")


def record_embed_rows(count: int) -> None:
    try:
        memory_embed_rows_total.inc(count)
    except Exception as exc:
        logger.warn(f"metrics.record_embed_rows failed: {exc}")


def set_embed_batch_size(value: int) -> None:
    try:
        memory_embed_batch_size.set(value)
    except Exception as exc:
        logger.warn(f"metrics.set_embed_batch_size failed: {exc}")


def set_embed_rate_per_minute(value: float) -> None:
    try:
        memory_embed_rate_per_minute.set(value)
    except Exception as exc:
        logger.warn(f"metrics.set_embed_rate_per_minute failed: {exc}")


def accrue_jobs_metric(series: str, label_value: str, value: float) -> None:
    """Stage *value* for the durable mirror. In-process and free: only the jobs-role flusher ever
    drains it, so a web process simply carries a handful of unread keys."""
    key = (series, label_value)
    _jobs_metric_pending[key] = _jobs_metric_pending.get(key, 0.0) + value


def drain_jobs_metric_pending() -> dict[tuple[str, str], float]:
    """Take and clear every staged mirror delta. Re-stage on a failed flush: the accumulator is
    additive, so nothing is lost by replaying it."""
    pending = dict(_jobs_metric_pending)
    _jobs_metric_pending.clear()
    return pending


def mirrored_series_kinds() -> dict[str, str]:
    """Series name -> fold kind, for the flusher's repository call."""
    return {name: kind for name, (_, _, kind) in _MIRRORED_SERIES.items()}


def apply_jobs_metric_totals(totals: dict[tuple[str, str], float]) -> None:
    """Re-publish durable jobs-role totals into this registry.

    A ``sum`` series is advanced by the DIFFERENCE since the last apply, so the exported Counter
    stays monotone; a total that moved BACKWARDS re-baselines silently rather than emitting the
    negative increment prometheus_client would reject. ``gauge`` is set absolutely. A series the
    caller does not name is left untouched, never zeroed: an unwritten total stays ABSENT.
    """
    for (series, label_value), total in totals.items():
        entry = _MIRRORED_SERIES.get(series)
        if entry is None:
            continue
        metric, label_name, kind = entry
        try:
            child = metric.labels(**{label_name: label_value}) if label_name else metric
            if kind != "sum":
                child.set(total)
                continue
            applied = _jobs_metric_applied.get((series, label_value), 0.0)
            if total > applied:
                child.inc(total - applied)
            _jobs_metric_applied[(series, label_value)] = total
        except Exception as exc:
            logger.warn(f"metrics.apply_jobs_metric_totals failed for {series}: {exc}")


def render() -> tuple[bytes, str]:
    return generate_latest(registry), CONTENT_TYPE_LATEST


def _reset_registry() -> None:
    """Rebuild the registry and all metrics — for tests only."""
    _jobs_metric_pending.clear()
    _jobs_metric_applied.clear()
    _build()
