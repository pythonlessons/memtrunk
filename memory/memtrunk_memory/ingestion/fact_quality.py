"""Structural quality gate for distilled durable claims.

A candidate fact or procedure that clears this gate becomes a permanent row: dedup
reinforces it, decay only slowly retires it, and recall injects it into future prompts.
Debris that gets in stays in, so the ingest boundary is where it has to be refused.

Deliberately STRUCTURAL, never semantic. A claim is rejected only for a defect visible
in its own shape — a list-fragment prefix, a cut mid-sentence, a length below any
subject-predicate claim, or an explicit agent-self-narration frame. Whether a
well-formed claim is TRUE, USEFUL, or a duplicate is somebody else's job (the cosine
bands and the adjudicator). The asymmetry is the whole design: a false accept costs one
redundant row, a false reject silently loses real knowledge, so every ambiguous class
passes. In particular "I am a vegetarian", "I am the CTO", "My project uses subagents"
and "phase 2 ships in June" are all legitimate durable claims and all pass.

Complements — does not duplicate — the ExtractiveSummarizer's withdrawal from durable
extraction: that closes the regex path at the source, this also catches a
DEGRADED LLM emitting the same shapes.
"""

from __future__ import annotations

import re

# Floor on the stored text. The shortest legitimate durable claims observed are 20-23
# characters ("We use pnpm, not npm", "I prefer 2-space indent") and the shortest
# conceivable subject-predicate-object one ("Editor is vim") is 13; every ephemeral
# acknowledgement fragment in the corpus ("Done.", "All green.", "Looks good.") is 11 or
# fewer. 12 is the widest gap between the two populations.
_MIN_CLAIM_CHARS = 12

_LIST_FRAGMENT_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s")
# A claim ending in a colon, a comma or an ellipsis is elided by construction — its
# continuation was never captured.
_TRUNCATED_RE = re.compile(r"(?:[:,]|\.\.\.|…)$")

# Agent vocabulary narrow enough that no biographical claim uses it. "planner",
# "reviewer" and "assistant" are deliberately absent: urban planners, peer reviewers and
# personal assistants exist, and losing their claim costs more than keeping the debris.
_AGENT_ROLE = r"(?:sub-?agents?|implementer|orchestrator)"
# Self-identification counts ONLY alongside that vocabulary — "I am the/a <role>" alone
# is exactly the shape of a real biographical fact. The process nouns are the ones an
# agent uses for its own plumbing; "my role", "my project", "my team" stay legal.
_AGENT_NARRATION_RE = re.compile(
    rf"\b(?:i am|i'm)\b[^.!?]{{0,60}}?\b{_AGENT_ROLE}\b"
    r"|\bmy\s+(?:own\s+)?(?:system\s+prompt|context\s+window|prompt)\b"
    r"|\bmy\s+task\s+is\b",
    re.IGNORECASE,
)
# Orchestration phase markers are all-caps in the corpus ("for PHASE 2 of the refactor").
# Case-sensitive on purpose: "phase 2 of the rollout ships in June" is a real claim.
_PHASE_MARKER_RE = re.compile(r"\bPHASE\s+\d")


def claim_reject_reason(text: str) -> str | None:
    """The structural defect disqualifying *text* as a durable claim, or None to keep it.

    Pure and synchronous: no settings read, no I/O, no logging. The caller owns the admin
    gate and the ``rejected_low_quality`` metric, so this stays trivially testable and
    reusable from any ingest path.
    """
    stripped = text.strip()
    if _LIST_FRAGMENT_RE.match(stripped):
        return "list_fragment"
    if _TRUNCATED_RE.search(stripped):
        return "truncated"
    if len(stripped) < _MIN_CLAIM_CHARS:
        return "too_short"
    if _AGENT_NARRATION_RE.search(stripped) or _PHASE_MARKER_RE.search(stripped):
        return "agent_narration"
    return None


def is_well_formed_claim(text: str) -> bool:
    """Whether *text* is structurally well-formed enough to store as durable knowledge."""
    return claim_reject_reason(text) is None
