"""Env-only, reorder-only candidate scorer seam."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from ..shared.runtime_config import get_settings


class CandidateScorer(Protocol):
    def score(
        self,
        rows: Sequence[Mapping[str, Any]],
        features_by_id: Mapping[int, Mapping[str, Any]],
        *,
        question_type: str | None,
    ) -> list[float]: ...


class FakeCandidateScorer:
    """Deterministic reverse-order scorer for seam tests; never a learned model."""

    def score(
        self,
        rows: Sequence[Mapping[str, Any]],
        features_by_id: Mapping[int, Mapping[str, Any]],
        *,
        question_type: str | None,
    ) -> list[float]:
        return [float(index) for index in range(len(rows))]


def effective_candidate_scorer_provider() -> str:
    return get_settings().memory_candidate_scorer_provider


def get_candidate_scorer() -> CandidateScorer | None:
    return FakeCandidateScorer() if effective_candidate_scorer_provider() == "fake" else None
