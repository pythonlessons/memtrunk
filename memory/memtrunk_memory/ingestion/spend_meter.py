"""Operation-local, inline MemTrunk usage accounting; not provider invoice accounting."""

import re
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Any

from ..shared.pricing_catalog import get_effective_pricing, usage_multiplier

_MIN_COST_USD = 0.005
_MAX_TOKEN_COUNT = 2**31
_DATED_MODEL_SUFFIX = re.compile(r"-(?:[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2})$")
_RATE_FIELDS = ("input", "output", "cacheRead", "cacheWrite")


class SpendBasis(StrEnum):
    GATEWAY_REPORTED = "gateway_reported"
    PROVIDER_REPORTED_PRICED = "provider_reported_priced"
    NOT_BILLED = "not_billed"


@dataclass(slots=True)
class SpendMeter:
    attempts: int = 0
    unknown_attempts: int = 0
    known_subtotal: float = 0.0
    # Set by the one call site that learns which candidate served; None = no outcome observed,
    # so its caller keeps its own basis.
    served_llm: bool | None = None
    # Set when the owner of the meter added its attempts to the daily spend.
    settled: bool = False
    basis_attempts: Counter[SpendBasis] = field(default_factory=Counter)

    def begin_attempt(self) -> None:
        # Pending attempts stay unknown even if a POST is cancelled or its reply cannot be parsed.
        self.attempts += 1
        self.unknown_attempts += 1

    def record_known(self, cost: object, basis: SpendBasis) -> None:
        """Resolve one pending attempt; a non-finite, negative or non-numeric cost stays unknown."""
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            return
        try:
            cost = float(cost)
        except OverflowError:
            return
        if not isfinite(cost) or cost < 0 or not isfinite(self.known_subtotal + cost):
            return
        self.known_subtotal += cost
        self.unknown_attempts -= 1
        self.basis_attempts[basis] += 1

    def absorb(self, other: "SpendMeter") -> None:
        """Add the attempts that *other* counted, so a call that ran under its own meter is
        charged exactly as if it had run under this one."""
        self.attempts += other.attempts
        self.unknown_attempts += other.unknown_attempts
        self.known_subtotal += other.known_subtotal
        self.basis_attempts.update(other.basis_attempts)

    def charge(self, estimate: float, *, llm_served: bool) -> float:
        if not self.attempts:
            return estimate if llm_served else 0.0
        if self.unknown_attempts:
            return max(estimate, self.known_subtotal, _MIN_COST_USD)
        return max(self.known_subtotal, _MIN_COST_USD if llm_served else 0.0)


def snapshot_rates(provider: str | None, model: str) -> dict[str, float] | None:
    """Local catalog rates (USD per 1M tokens) for one attempt, or None when any is not a real price.

    A present all-zero entry is a price; an absent entry is not, so the registry's
    estimate helper (which returns 0 for both) cannot be used here.
    """
    if not provider or (pricing := get_effective_pricing(provider, model)) is None:
        return None
    rates: dict[str, float] = {}
    for name in _RATE_FIELDS:
        rate = pricing.get(name)
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            return None
        if not isfinite(rate) or rate < 0:
            return None
        rates[name] = float(rate)
    return rates


def _count(container: Mapping[str, Any], key: str, *, required: bool) -> int | None:
    if key not in container:
        return None if required else 0
    value = container[key]
    return value if type(value) is int and 0 <= value <= _MAX_TOKEN_COUNT else None


def _token_buckets(protocol: str, usage: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
    """(input, output, cache_read, cache_write) billed token buckets, or None when unsupported."""
    if protocol == "anthropic":
        counts = (
            _count(usage, "input_tokens", required=True),
            _count(usage, "output_tokens", required=True),
            _count(usage, "cache_read_input_tokens", required=False),
            _count(usage, "cache_creation_input_tokens", required=False),
        )
        if None in counts:
            return None
        breakdown = usage.get("cache_creation")
        if "cache_creation" in usage and (
            not isinstance(breakdown, dict)
            or _count(breakdown, "ephemeral_1h_input_tokens", required=False) != 0
        ):
            return None
        return counts  # type: ignore[return-value]
    if protocol == "openai":
        prompt = _count(usage, "prompt_tokens", required=True)
        completion = _count(usage, "completion_tokens", required=True)
        details = usage.get("prompt_tokens_details")
        if details is not None and not isinstance(details, dict):
            return None
        cached = _count(details or {}, "cached_tokens", required=False)
        if prompt is None or completion is None or cached is None or cached > prompt:
            return None
        return prompt - cached, completion, cached, 0
    return None


def provider_usage_cost(
    protocol: str, body: object, model: str, rates: Mapping[str, float]
) -> float | None:
    """USD cost of one external reply from its reported token usage at *rates*, or None if unsure.

    Provider-reported usage priced by the local catalog; never invoice truth. An upstream
    ``usage.cost`` is not read. *model* is the requested model: a reply naming another model
    (beyond a dated snapshot of it) is a remap this accounting cannot price. A long prompt and a
    fast reply (``usage.speed``) scale every component, as in the catalog estimate.
    """
    if not isinstance(body, dict) or not isinstance(usage := body.get("usage"), dict):
        return None
    if (reply_model := body.get("model")) is not None and (
        not isinstance(reply_model, str)
        or (reply_model != model and _DATED_MODEL_SUFFIX.sub("", reply_model) != model)
    ):
        return None
    if (buckets := _token_buckets(protocol, usage)) is None:
        return None
    input_tokens, _, cache_read, cache_write = buckets
    if rates["input"] > 0 and (
        (cache_read and not rates["cacheRead"]) or (cache_write and not rates["cacheWrite"])
    ):
        return None
    # The "anthropic" protocol is the "anthropic" provider; the other protocol has no multiplier.
    multiplier = usage_multiplier(
        protocol,
        model,
        prompt_tokens=input_tokens + cache_read + cache_write,
        speed=usage.get("speed"),
    )
    return (
        multiplier
        * sum(tokens * rates[name] for tokens, name in zip(buckets, _RATE_FIELDS, strict=True))
        / 1_000_000
    )


_ACTIVE_METER: ContextVar[SpendMeter | None] = ContextVar("memory_spend_meter", default=None)


def current_spend_meter() -> SpendMeter | None:
    return _ACTIVE_METER.get()


@contextmanager
def spend_meter_scope(meter: SpendMeter | None = None) -> Iterator[SpendMeter]:
    """Record the calls of this context into *meter*, or into a new meter.

    When an exception leaves the scope of a new meter, the enclosing meter takes its attempts,
    because the code that would charge the new meter does not run. The owner of a given *meter*
    charges it.
    """
    outer = _ACTIVE_METER.get() if meter is None else None
    meter = SpendMeter() if meter is None else meter
    token = _ACTIVE_METER.set(meter)
    try:
        yield meter
    except BaseException:
        if outer is not None:
            outer.absorb(meter)
        raise
    finally:
        _ACTIVE_METER.reset(token)


@dataclass(frozen=True, slots=True)
class SpendSummary:
    total_usd: float
    known: bool
    attempts: int


class _SimpleSpendMeter:
    __slots__ = ("_entries", "served_model")

    def __init__(self) -> None:
        self._entries: list[float | None] = []
        self.served_model: str | None = None

    def record(self, cost: float | None) -> None:
        self._entries.append(cost)

    def summary(self) -> SpendSummary:
        if not self._entries:
            return SpendSummary(total_usd=0.0, known=False, attempts=0)
        known = all(entry is not None for entry in self._entries)
        total = sum(entry for entry in self._entries if entry is not None)
        return SpendSummary(total_usd=total, known=known, attempts=len(self._entries))


_current_simple: ContextVar[_SimpleSpendMeter | None] = ContextVar("simple_spend_meter", default=None)


@contextmanager
def metered() -> Iterator[_SimpleSpendMeter]:
    meter = _SimpleSpendMeter()
    token = _current_simple.set(meter)
    try:
        yield meter
    finally:
        _current_simple.reset(token)


def current_simple_meter() -> _SimpleSpendMeter | None:
    return _current_simple.get()

def record(cost: float | None) -> None:
    if (meter := _current_simple.get()) is not None:
        meter.record(cost)


def record_served_model(model: Any) -> None:
    """Keep the model id the latest attempt's response body reported. A missing, blank or non-string
    value clears it, so an earlier attempt's id never stands for a later one. The body is
    third-party content: only a stripped string is kept, and callers compare it."""
    if (meter := _current_simple.get()) is not None:
        meter.served_model = (model.strip() if isinstance(model, str) else "") or None


_MIN_METERED_COST_USD = 0.005


def charge_amount(
    summary: SpendSummary | None,
    *,
    reservation: float,
    llm_served: bool,
    floor: float = _MIN_METERED_COST_USD,
) -> float | None:
    if summary is None or summary.attempts == 0:
        return max(reservation, floor) if llm_served else None
    if not summary.known:
        return max(reservation, summary.total_usd, floor)
    return max(summary.total_usd, floor) if summary.total_usd > 0 or llm_served else None
