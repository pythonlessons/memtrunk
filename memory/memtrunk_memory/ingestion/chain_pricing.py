"""Read-only chain-max pricing lookup for pre-call reservation estimates.

A resolved summarizer chain can hold several LLM-capable candidates (a primary
plus fallbacks); pricing a reservation against only the configured default
under-estimates it whenever a pricier fallback actually ends up serving.
``chain_max_pricing`` returns whichever LLM-capable candidate's rates are
highest, so the reservation stays a genuine upper bound regardless of which
candidate in the chain actually serves.

``chain_max_pricing`` is side-effect-free: only the read-only ``get_effective_pricing``
catalog lookup. ``price_tokens`` falls back to ``estimate_cost_with_registry`` solely for the
configured default summarizer model, exactly as the earlier estimate did.
"""

from __future__ import annotations

from typing import Any

from ..shared.pricing_catalog import (
    estimate_cost_with_registry,
    get_effective_pricing,
    loopback_pricing_provider,
)
from ..shared.runtime_config import get_settings
from .summarizer import Summarizer
from .summarizer_resolution import _is_llm_summarizer


def _candidate_pricing(candidate: Summarizer) -> dict[str, Any] | None:
    """One candidate's effective rates, using the same model fallback
    ``ApiSummarizer`` itself applies (``self._model or
    settings.memory_summarizer_model``) — safe for a candidate that carries
    neither attribute, which defaults to both."""
    model = getattr(candidate, "_model", None) or get_settings().memory_summarizer_model
    provider = (
        loopback_pricing_provider(model)
        if getattr(candidate, "is_gateway", False)
        else getattr(candidate, "_provider", None) or "anthropic"
    )
    return get_effective_pricing(provider, model)


def chain_max_pricing(candidates: list[Summarizer]) -> dict[str, Any] | None:
    """The priciest LLM-capable candidate's rates across *candidates*, or
    ``None`` when none of them price (no LLM candidate in the chain, or none
    of the LLM candidates has a known rate yet). Ranked by input+output rate
    sum — token-count independent, so this is cheap enough to compute per
    reservation without needing its own cache beyond what a call site already
    keeps per user per tick."""
    priced = [
        pricing
        for candidate in candidates
        if _is_llm_summarizer(candidate) and (pricing := _candidate_pricing(candidate)) is not None
    ]
    if not priced:
        return None
    return max(priced, key=lambda pricing: pricing.get("input", 0.0) + pricing.get("output", 0.0))


def price_tokens(pricing: dict[str, Any] | None, *, input_tokens: int, output_tokens: int) -> float:
    """USD for the token counts at *pricing*'s per-million rates, or — when ``None`` — at the
    configured default summarizer model (the earlier reservation basis)."""
    if pricing is None:
        settings = get_settings()
        return estimate_cost_with_registry(
            loopback_pricing_provider(settings.memory_summarizer_model)
            if not settings.memory_summarizer_base_url.rstrip("/")
            else "anthropic",
            settings.memory_summarizer_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
    return float(input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000


__all__ = ["chain_max_pricing", "price_tokens"]
