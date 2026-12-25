"""The importance score that enrichment gives a captured turn."""

from __future__ import annotations

from typing import Any

_IMPORTANCE_LENGTH_SCALE = 200.0  # content length (chars) treated as "fully substantial"
_IMPORTANCE_USER_ROLE_BUMP = 0.15
_IMPORTANCE_QUESTION_BUMP = 0.10


def score_importance(row: dict[str, Any]) -> float:
    """Lightweight deterministic 0..1 importance heuristic.

    Longer content and a user-authored question score higher — a coarse, fast
    proxy for "worth recalling later" pending a learned signal.
    """
    content = row.get("content") or ""
    score = min(len(content) / _IMPORTANCE_LENGTH_SCALE, 1.0) * 0.75
    if row.get("role") == "user":
        score += _IMPORTANCE_USER_ROLE_BUMP
        if "?" in content:
            score += _IMPORTANCE_QUESTION_BUMP
    return min(score, 1.0)
