from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class RowClassEvidence(BaseModel):
    eligible: int = 0
    excluded: int = 0
    owners: int = 0
    relevant: int = 0
    harmful: int = 0
    relevanceRate: float | None = None


class RowClassWeightSuggestion(BaseModel):
    current: float
    target: float | None = None
    suggested: float | None = None
    reason: (
        Literal[
            "insufficient_sessions",
            "insufficient_owners",
            "zero_baseline",
            "nonfinite_result",
            "insufficient_bounded_window",
        ]
        | None
    ) = None


class MemoryWeightSuggestions(BaseModel):
    mode: Literal["shadow"] = "shadow"
    algorithmVersion: Literal["row-class-heuristic-v1"] = "row-class-heuristic-v1"
    basis: Literal["selected_abstained_heuristic"] = "selected_abstained_heuristic"
    scope: Literal["platform"] = "platform"
    selectionBiased: Literal[True] = True
    qualityValidated: Literal[False] = False
    eligibleForAutoApply: Literal[False] = False
    causal: Literal[False] = False
    windowStart: datetime
    windowEnd: datetime
    rowLimit: int = 10_000
    overflow: bool
    currentWeights: dict[str, float]
    currentWeightFingerprint: str
    classes: dict[str, RowClassEvidence]
    excludedReasons: dict[str, int]
    arms: dict[str, RowClassWeightSuggestion]
