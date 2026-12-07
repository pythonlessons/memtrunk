from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from math import isfinite
from typing import Any

from ..shared.memory_weights import (
    MemoryWeightSuggestions,
    RowClassEvidence,
    RowClassWeightSuggestion,
)
from ..shared.row_class import classify_row

ROW_LIMIT = 10_000
WINDOW_DAYS = 30
JUDGE_VERSION = "llm-t1-bounded-abstained-v1"
_RELEVANT = {"used", "relevant_unused"}
_NEGATIVE = {"irrelevant", "harmful_stale", "contradicted"}


def _exclusion(row: Mapping[str, Any], raw_weight: float, doc_weight: float) -> str | None:
    if not row["eligible"]:
        return "ineligible_evidence"
    if row["status"] != "judged":
        return "not_judged"
    if row["judgeVersion"] != JUDGE_VERSION or row["taxonomyVersion"] != 1:
        return "unknown_judge_version"
    if row["label"] == "unjudgeable":
        return "unjudgeable"
    if row["label"] not in _RELEVANT | _NEGATIVE:
        return "invalid_label"
    if classify_row(row) == "other":
        return "unknown_class"
    fingerprint = dict(
        part.split("=", 1) for part in (row["configFingerprint"] or "").split(";") if "=" in part
    )
    if not {"rowClassRawWeight", "rowClassDocWeight"} <= fingerprint.keys():
        return "missing_weight_snapshot"
    try:
        if (
            float(fingerprint["rowClassRawWeight"]) != raw_weight
            or float(fingerprint["rowClassDocWeight"]) != doc_weight
        ):
            return "different_weights"
    except ValueError:
        return "different_weights"
    return None


def compute_weight_suggestions(
    rows: Sequence[Mapping[str, Any]],
    *,
    now: datetime,
    raw_weight: float,
    doc_weight: float,
    overflow: bool = False,
) -> MemoryWeightSuggestions:
    classes = {kind: RowClassEvidence() for kind in ("raw", "doc", "distilled", "other")}
    owners: dict[str, set[str]] = {kind: set() for kind in classes}
    seen: set[tuple[str, str, str]] = set()
    excluded: Counter[str] = Counter()
    for row in rows[:ROW_LIMIT]:
        row_kind = classify_row(row)
        identity = (row["ownerId"], row["sessionId"], row["judgeVersion"])
        reason = _exclusion(row, raw_weight, doc_weight)
        if reason is None and identity in seen:
            reason = "duplicate_session"
        if reason:
            classes[row_kind].excluded += 1
            excluded[reason] += 1
            continue
        seen.add(identity)
        owners[row_kind].add(row["ownerId"])
        classes[row_kind].eligible += 1
        classes[row_kind].relevant += row["label"] in _RELEVANT
        classes[row_kind].harmful += row["label"] in {"harmful_stale", "contradicted"}
    for kind, evidence in classes.items():
        evidence.owners = len(owners[kind])
        if evidence.eligible:
            evidence.relevanceRate = evidence.relevant / evidence.eligible
    baseline = classes["distilled"]
    arms = {}
    for kind, current, lo, hi in (("raw", raw_weight, 0.0, 1.0), ("doc", doc_weight, 1.0, 3.0)):
        arm = arms[kind] = RowClassWeightSuggestion(current=current)
        evidence = classes[kind]
        if overflow or len(rows) > ROW_LIMIT:
            arm.reason = "insufficient_bounded_window"
        elif min(evidence.eligible, baseline.eligible) < 30:
            arm.reason = "insufficient_sessions"
        elif min(evidence.owners, baseline.owners) < 3:
            arm.reason = "insufficient_owners"
        elif baseline.relevanceRate == 0:
            arm.reason = "zero_baseline"
        else:
            assert evidence.relevanceRate is not None and baseline.relevanceRate is not None
            ratio = evidence.relevanceRate / baseline.relevanceRate
            if not isfinite(ratio) or not isfinite(current):
                arm.reason = "nonfinite_result"
                continue
            arm.target = max(lo, min(hi, ratio))
            arm.suggested = current + 0.2 * (arm.target - current)
    return MemoryWeightSuggestions(
        windowStart=now - timedelta(days=WINDOW_DAYS),
        windowEnd=now,
        overflow=overflow or len(rows) > ROW_LIMIT,
        currentWeights={"raw": raw_weight, "doc": doc_weight},
        currentWeightFingerprint=f"rowClassRawWeight={raw_weight};rowClassDocWeight={doc_weight}",
        classes=classes,
        excludedReasons=dict(excluded),
        arms=arms,
    )
