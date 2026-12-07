"""Served-model equivalence for the live usefulness judges.

A judge's configured model is the candidate identity; the response body's own ``model`` is what
actually answered. When the two name different models, the labels must not be attributed to the
configured one.
"""

from __future__ import annotations

import re

TIERED_MODEL_SUFFIX = "-tiered"
_ANTIGRAVITY_PREFIX = "antigravity/"
_PREFIXES = re.compile(r"^(?:(?:antigravity|models)/)+")
_SNAPSHOT_SUFFIX = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")
_LOG_CAP = 120

# Mirror of the host's Antigravity upstream mapping; a parity test in the host suite pins the two.
_ARGON_MODEL_IDS: frozenset[str] = frozenset(
    {
        "gemini-4-argon",
        "gemini-4-argon-high",
        "gemini-4-argon-medium",
        "gemini-4-argon-low",
        "gemini-4-argon-minimal",
    }
)
_CLAUDE_OPUS_55_TIER_IDS: frozenset[str] = frozenset(
    {
        "claude-opus-5-5-high",
        "claude-opus-5-5-medium",
        "claude-opus-5-5-low",
        "claude-opus-5-5-thinking",
    }
)
_CLAUDE_SONNET_55_TIER_IDS: frozenset[str] = frozenset(
    {
        "claude-sonnet-5-5-high",
        "claude-sonnet-5-5-medium",
        "claude-sonnet-5-5-low",
        "claude-sonnet-5-5-thinking",
    }
)


def _clean_model_id(model_id: str) -> str:
    return model_id.removeprefix("models/").removeprefix(_ANTIGRAVITY_PREFIX)


def _map_antigravity_upstream_model(model_id: str) -> str:
    if not model_id:
        return model_id
    if model_id.endswith(TIERED_MODEL_SUFFIX):
        return model_id
    lower = model_id.lower()
    if lower in _ARGON_MODEL_IDS:
        return "gemini-4-argon-high"
    if lower == "claude-opus-4" or lower.startswith("claude-opus-4-5"):
        return "claude-opus-4-6-thinking"
    if lower == "claude-opus-4-6" or lower.startswith("claude-opus-4-6-"):
        return "claude-opus-4-6-thinking"
    if lower in ("claude-opus-5", "claude-opus-5-5") or (
        lower.startswith("claude-opus-5-5-") and lower not in _CLAUDE_OPUS_55_TIER_IDS
    ):
        return "claude-opus-5-5-high"
    if lower.startswith("claude-sonnet-4-5"):
        return "claude-sonnet-4-6-thinking"
    if lower in ("claude-sonnet-5", "claude-sonnet-5-5") or (
        lower.startswith("claude-sonnet-5-5-") and lower not in _CLAUDE_SONNET_55_TIER_IDS
    ):
        return "claude-sonnet-5-5-high"
    if (
        lower in ("claude-haiku-4", "claude-haiku-5", "claude-3-haiku-20240307")
        or lower.startswith("claude-haiku-4-5")
        or lower.startswith("claude-haiku-5-5")
    ):
        return "claude-sonnet-4-6"
    return model_id


def _normalize_antigravity_model_id(model_id: str) -> str:
    return _map_antigravity_upstream_model(_clean_model_id(model_id)).removesuffix(
        TIERED_MODEL_SUFFIX
    )


def _canonical(model: str, *, antigravity: bool) -> str:
    bare = _SNAPSHOT_SUFFIX.sub("", model.strip().lower())
    if antigravity:
        return _normalize_antigravity_model_id(bare)
    return _PREFIXES.sub("", bare).removesuffix(TIERED_MODEL_SUFFIX)


def served_model_for_log(served: str | None) -> str:
    """The served id as one bounded log field: a response body is third-party text, so CR, LF and
    other control characters become spaces and the length is capped."""
    return "".join(char if char.isprintable() else " " for char in served or "")[:_LOG_CAP]


def served_model_matches(configured: str | None, served: str | None) -> bool:
    """True when *served* names the model *configured* asked for, or reports nothing.

    Prefix (``antigravity/``, ``models/``), case, the ``-tiered`` placeholder and an Anthropic
    dated snapshot suffix are not a difference. An Antigravity id is compared after its own
    upstream mapping (``claude-sonnet-5-5`` is answered by ``claude-sonnet-5-5-high``); other
    ids are never mapped, so e.g. ``claude-opus-4-5`` answered by ``claude-opus-4-6`` stays a
    mismatch. A missing or blank *served* is unknown, not a mismatch: it cannot be told apart
    from an in-process or older upstream that reports no model.
    """
    if not served or not served.strip():
        return True
    requested = configured or ""
    antigravity = any(
        model.strip().lower().startswith(_ANTIGRAVITY_PREFIX) for model in (requested, served)
    )
    return _canonical(requested, antigravity=antigravity) == _canonical(
        served, antigravity=antigravity
    )
