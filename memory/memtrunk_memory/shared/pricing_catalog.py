"""Memory's own price catalog: vendored default rates for the providers it can serve.

Memory prices three things: reservation upper bounds before a call, spend on endpoints that
do not report their own cost, and the rate sanity check that gates a paid agent report. It reads
prices from this table plus the manual overrides the gateway pushes (``GatewayPolicy``), never
from the gateway's pricing registry, so it needs nothing from the gateway to run.

The overrides win field by field over the defaults (a missing field falls to the default, then
0), exactly as the registry merges them. A pushed override never carries a ``needsPricing``
placeholder, so a zero-rate stub cannot shadow a default. A model nobody priced is unknown
(``None`` / 0.0): memory never writes a stub.

The gateway's pricing-catalog test pins ``DEFAULT_PRICING`` to the gateway registry's table
for every provider here, so a gateway price edit fails CI until this table follows it. The
same test pins the long-prompt tier and fast-mode tables.
"""

from __future__ import annotations

import re
from typing import Any

from .gateway_policy import PriceOverrides, current_policy

DEFAULT_PRICING: dict[str, dict[str, dict[str, float]]] = {
    "anthropic": {
        "claude-fable-5": {"input": 10.0, "output": 50.0, "cacheRead": 1.0, "cacheWrite": 12.5},
        "claude-fable-5-1": {"input": 10.0, "output": 50.0, "cacheRead": 0.25, "cacheWrite": 12.5},
        "claude-fable-5-2": {"input": 8.0, "output": 40.0, "cacheRead": 0.2, "cacheWrite": 10.0},
        "claude-sonnet-5": {"input": 2.0, "output": 10.0, "cacheRead": 0.2, "cacheWrite": 2.5},
        # Published cache read is 0.05x input for Sonnet 5.5, not the 0.1x of the other Sonnet rows.
        "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cacheRead": 0.1, "cacheWrite": 2.5},
        "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cacheRead": 0.2, "cacheWrite": 5.0},
        "claude-haiku-5-5": {"input": 0.1, "output": 0.5, "cacheRead": 0.01, "cacheWrite": 0.125},
        "claude-opus-4-8": {"input": 5.0, "output": 25.0, "cacheRead": 0.5, "cacheWrite": 6.25},
        "claude-opus-4-7": {"input": 5.0, "output": 25.0, "cacheRead": 0.5, "cacheWrite": 6.25},
        "claude-sonnet-4-7": {"input": 3.0, "output": 15.0, "cacheRead": 0.3, "cacheWrite": 3.75},
        "claude-opus-4-6": {"input": 5.0, "output": 25.0, "cacheRead": 0.5, "cacheWrite": 6.25},
        "claude-opus-4-6-20250219": {
            "input": 5.0,
            "output": 25.0,
            "cacheRead": 0.5,
            "cacheWrite": 6.25,
        },
        "claude-sonnet-4-6": {"input": 3.0, "output": 15.0, "cacheRead": 0.3, "cacheWrite": 3.75},
        "claude-sonnet-4-6-20250219": {
            "input": 3.0,
            "output": 15.0,
            "cacheRead": 0.3,
            "cacheWrite": 3.75,
        },
        "claude-opus-4-5": {"input": 5.0, "output": 25.0, "cacheRead": 0.5, "cacheWrite": 6.25},
        "claude-opus-4-5-20250514": {
            "input": 5.0,
            "output": 25.0,
            "cacheRead": 0.5,
            "cacheWrite": 6.25,
        },
        "claude-sonnet-4-5": {"input": 3.0, "output": 15.0, "cacheRead": 0.3, "cacheWrite": 3.75},
        "claude-sonnet-4-5-20250514": {
            "input": 3.0,
            "output": 15.0,
            "cacheRead": 0.3,
            "cacheWrite": 3.75,
        },
        "claude-haiku-4-5": {"input": 1.0, "output": 5.0, "cacheRead": 0.1, "cacheWrite": 1.25},
        "claude-haiku-4-5-20251001": {
            "input": 1.0,
            "output": 5.0,
            "cacheRead": 0.1,
            "cacheWrite": 1.25,
        },
    },
    "openai": {
        "gpt-5.6-sol": {"input": 4.0, "output": 20.0, "cacheRead": 0.4, "cacheWrite": 5.0},
        "gpt-5.6-terra": {"input": 2.0, "output": 12.0, "cacheRead": 0.2, "cacheWrite": 2.5},
        "gpt-5.6-luna": {"input": 0.2, "output": 1.2, "cacheRead": 0.02, "cacheWrite": 0.25},
        "gpt-5.4": {"input": 2.5, "output": 15.0, "cacheRead": 0, "cacheWrite": 0},
        "gpt-5.4-pro": {"input": 30.0, "output": 180.0, "cacheRead": 0, "cacheWrite": 0},
        "gpt-5.4-mini": {"input": 0.75, "output": 4.5, "cacheRead": 0, "cacheWrite": 0},
        "gpt-5.4-nano": {"input": 0.2, "output": 1.25, "cacheRead": 0, "cacheWrite": 0},
        "gpt-5.3-codex": {"input": 2.5, "output": 10.0, "cacheRead": 0, "cacheWrite": 0},
        "gpt-5.2": {"input": 1.75, "output": 14.0, "cacheRead": 0, "cacheWrite": 0},
        "gpt-4o": {"input": 2.5, "output": 10.0, "cacheRead": 0, "cacheWrite": 0},
        "gpt-4o-mini": {"input": 0.15, "output": 0.6, "cacheRead": 0, "cacheWrite": 0},
        "o3": {"input": 2.0, "output": 8.0, "cacheRead": 0, "cacheWrite": 0},
        "o3-pro": {"input": 20.0, "output": 80.0, "cacheRead": 0, "cacheWrite": 0},
        "o4-mini": {"input": 1.1, "output": 4.4, "cacheRead": 0, "cacheWrite": 0},
    },
    "gemini": {
        "gemini-4-argon": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-4-argon-high": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-4-argon-medium": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-4-argon-low": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.1-pro-preview": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.1-pro-high": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.1-pro-low": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.8-flash": {"input": 0.75, "output": 3.75, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.8-flash-high": {"input": 0.75, "output": 3.75, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.8-flash-medium": {"input": 0.75, "output": 3.75, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.8-flash-low": {"input": 0.75, "output": 3.75, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3-flash-preview": {"input": 0.5, "output": 3.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.1-flash-lite-preview": {
            "input": 0.25,
            "output": 1.5,
            "cacheRead": 0,
            "cacheWrite": 0,
        },
        "gemini-2.5-pro": {"input": 1.25, "output": 10.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-2.5-flash": {"input": 0.3, "output": 2.5, "cacheRead": 0, "cacheWrite": 0},
        "gemini-2.0-flash": {"input": 0.1, "output": 0.4, "cacheRead": 0, "cacheWrite": 0},
    },
    "antigravity": {
        "gemini-4-argon": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-4-argon-high": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-4-argon-medium": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-4-argon-low": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.1-pro-preview": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.1-pro-high": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.1-pro-low": {"input": 2.0, "output": 12.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.8-flash": {"input": 0.75, "output": 3.75, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.8-flash-high": {"input": 0.75, "output": 3.75, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.8-flash-medium": {"input": 0.75, "output": 3.75, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.8-flash-low": {"input": 0.75, "output": 3.75, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3-flash-preview": {"input": 0.5, "output": 3.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-3.1-flash-lite-preview": {
            "input": 0.25,
            "output": 1.5,
            "cacheRead": 0,
            "cacheWrite": 0,
        },
        "gemini-2.5-pro": {"input": 1.25, "output": 10.0, "cacheRead": 0, "cacheWrite": 0},
        "gemini-2.5-flash": {"input": 0.3, "output": 2.5, "cacheRead": 0, "cacheWrite": 0},
        "gemini-2.0-flash": {"input": 0.1, "output": 0.4, "cacheRead": 0, "cacheWrite": 0},
        "claude-opus-4-8": {"input": 5.0, "output": 25.0, "cacheRead": 0.5, "cacheWrite": 6.25},
        "claude-opus-4-6": {"input": 5.0, "output": 25.0, "cacheRead": 0.5, "cacheWrite": 6.25},
        "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cacheRead": 0.1, "cacheWrite": 2.5},
        "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cacheRead": 0.2, "cacheWrite": 5.0},
        "claude-sonnet-4-6": {"input": 3.0, "output": 15.0, "cacheRead": 0.3, "cacheWrite": 3.75},
        "claude-sonnet-4-5": {"input": 3.0, "output": 15.0, "cacheRead": 0.3, "cacheWrite": 3.75},
        "claude-haiku-4-5": {"input": 1.0, "output": 5.0, "cacheRead": 0.1, "cacheWrite": 1.25},
        "claude-opus-4-6-thinking": {
            "input": 5.0,
            "output": 25.0,
            "cacheRead": 0.5,
            "cacheWrite": 6.25,
        },
        "claude-sonnet-4-6-thinking": {
            "input": 3.0,
            "output": 15.0,
            "cacheRead": 0.3,
            "cacheWrite": 3.75,
        },
    },
}

PRICED_PROVIDERS: frozenset[str] = frozenset(DEFAULT_PRICING)

FAST_MODE_MULTIPLIER = 2.0
FAST_CAPABLE_MODELS = frozenset({"claude-opus-5-5", "claude-fable-5-2", "claude-opus-5"})
LONG_PROMPT_TIERS: dict[str, tuple[int, float]] = {"claude-haiku-5-5": (100_000, 5.0)}

_RATE_FIELDS = ("input", "output", "cacheRead", "cacheWrite")
_ANTIGRAVITY_EFFORT_SUFFIXES = ("-high", "-medium", "-low")
_NATIVE_OPENAI_REASONING = re.compile(r"^o[134](-|$)")


def _strip_bracket_suffix(model: str) -> str:
    """The base id of ``claude-opus-4-8[1m]``-style ids, or *model* unchanged.

    The suffix starts at the first ``[`` after the second-to-last ``]``. One final line feed after
    the closing ``]`` is allowed, and the base id holds no line feed."""
    body = model.removesuffix("\n")
    if not body.endswith("]"):
        return model
    start = body.find("[", body.rfind("]", 0, -1) + 1)
    return body[:start] if start >= 0 and "\n" not in body[:start] else model


def _lookup_fallbacks(provider: str, model: str) -> list[str]:
    """Bracket and own-provider prefix variants, then Antigravity tiered and effort-tier aliases."""
    if not model:
        return []
    stripped = _strip_bracket_suffix(model)
    fallbacks = [stripped if stripped != model else None]
    if (bare := model.removeprefix(f"{provider}/")) != model:
        bare_stripped = _strip_bracket_suffix(bare)
        fallbacks += [bare, bare_stripped if bare_stripped != bare else None]
    if provider == "antigravity":
        fallbacks += [
            candidate.removesuffix("-tiered") for candidate in [model, *fallbacks] if candidate
        ]
        fallbacks += [
            candidate.removesuffix(suffix)
            for candidate in [model, *fallbacks]
            for suffix in _ANTIGRAVITY_EFFORT_SUFFIXES
            if candidate and candidate.endswith(suffix)
        ]
    return list(
        dict.fromkeys(candidate for candidate in fallbacks if candidate and candidate != model)
    )


def get_effective_pricing(
    provider: str, model: str, *, overrides: PriceOverrides | None = None
) -> dict[str, Any] | None:
    """Per-million rates for *provider*/*model* (defaults merged with overrides), or None if unknown.

    Tries the exact id first, then each fallback, so ``claude-opus-4-8[1m]`` and
    ``antigravity/claude-sonnet-4-6`` both resolve. *overrides* defaults to the pushed policy's.
    """
    provider_overrides = (current_policy().priceOverrides if overrides is None else overrides).get(
        provider, {}
    )
    table = DEFAULT_PRICING.get(provider, {})
    defaults, override = table.get(model), provider_overrides.get(model)
    if not defaults and not override:
        for candidate in _lookup_fallbacks(provider, model):
            defaults, override = table.get(candidate), provider_overrides.get(candidate)
            if defaults or override:
                break
    if not defaults and not override:
        return None
    return {
        field: override[field] if override and field in override else (defaults or {}).get(field, 0)
        for field in _RATE_FIELDS
    } | {"source": "custom" if override else "default"}


def usage_multiplier(
    provider: str, model: str, *, prompt_tokens: int, speed: str | None = None
) -> float:
    """Factor on every cost component for one request, 1.0 for a plain request.

    A prompt over the model's ``LONG_PROMPT_TIERS`` threshold multiplies by the tier factor.
    *prompt_tokens* is input plus cache read plus cache write, output excluded, and a prompt of
    exactly the threshold stays on the base card. A *speed* of ``"fast"`` on a fast-capable
    model multiplies by ``FAST_MODE_MULTIPLIER``. Only the ``anthropic`` table has either rule.
    """
    if provider != "anthropic":
        return 1.0
    ids = (model, *_lookup_fallbacks(provider, model))
    multiplier = 1.0
    for candidate in ids:
        if (tier := LONG_PROMPT_TIERS.get(candidate)) is not None:
            multiplier = tier[1] if prompt_tokens > tier[0] else 1.0
            break
    if speed == "fast" and any(candidate in FAST_CAPABLE_MODELS for candidate in ids):
        multiplier *= FAST_MODE_MULTIPLIER
    return multiplier


def estimate_cost_with_registry(
    provider: str,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read: int = 0,
    cache_write: int = 0,
    *,
    speed: str | None = None,
) -> float:
    """USD for the token counts at the effective rates, 0.0 when the model has no price."""
    if not (pricing := get_effective_pricing(provider, model)):
        return 0.0
    multiplier = usage_multiplier(
        provider, model, prompt_tokens=input_tokens + cache_read + cache_write, speed=speed
    )
    return multiplier * (
        (input_tokens / 1_000_000) * pricing["input"]
        + (output_tokens / 1_000_000) * pricing["output"]
        + (cache_read / 1_000_000) * pricing["cacheRead"]
        + (cache_write / 1_000_000) * pricing["cacheWrite"]
    )


def loopback_pricing_provider(model: str | None) -> str:
    """The catalog provider an instance-gateway model id is billed under."""
    lowered = (model or "").lower()
    if lowered.startswith("gpt-") or _NATIVE_OPENAI_REASONING.match(lowered):
        return "openai"
    return "antigravity" if (model or "").startswith("antigravity/") else "anthropic"
