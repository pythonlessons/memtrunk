"""The memory price catalog: long-prompt tier, fast multiplier, the Haiku 5.5 row and real usage.

The ``claude-haiku-5-5`` rates in these tests (0.10 input, 0.50 output, 0.01 cache read and
0.125 cache write, USD per million tokens) are unverified. No vendor page was checked. Every
expected value below is computed by hand from those four numbers, not read back from the code.
"""

from __future__ import annotations

import pytest

from memtrunk_memory.ingestion.spend_meter import provider_usage_cost, snapshot_rates
from memtrunk_memory.shared import gateway_policy, pricing_catalog
from memtrunk_memory.shared.pricing_catalog import (
    estimate_cost_with_registry,
    get_effective_pricing,
    usage_multiplier,
)

_HAIKU = "claude-haiku-5-5"
_HAIKU_RATES = {"input": 0.1, "output": 0.5, "cacheRead": 0.01, "cacheWrite": 0.125}
_OVERRIDE_RATES = {"input": 1.0, "output": 2.0, "cacheRead": 3.0, "cacheWrite": 4.0}


def _override(monkeypatch: pytest.MonkeyPatch, provider: str, model: str) -> None:
    policy = gateway_policy.GatewayPolicy(priceOverrides={provider: {model: _OVERRIDE_RATES}})
    monkeypatch.setattr(gateway_policy, "_cache", policy)


def test_haiku_row_holds_the_unverified_rates() -> None:
    assert get_effective_pricing("anthropic", _HAIKU) == _HAIKU_RATES | {"source": "default"}
    assert pricing_catalog.DEFAULT_PRICING["anthropic"][_HAIKU] == _HAIKU_RATES


def test_the_tier_and_fast_tables_hold_the_gateway_values() -> None:
    assert pricing_catalog.LONG_PROMPT_TIERS == {_HAIKU: (100_000, 5.0)}
    assert pricing_catalog.FAST_MODE_MULTIPLIER == 2.0
    assert pricing_catalog.FAST_CAPABLE_MODELS == {
        "claude-opus-5-5",
        "claude-fable-5-2",
        "claude-opus-5",
    }


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        pytest.param({"input_tokens": 100_000}, 0.01, id="input-at-threshold"),
        pytest.param({"input_tokens": 100_001}, 0.0500005, id="input-one-over"),
        pytest.param({"cache_read": 100_000}, 0.001, id="cache-read-at-threshold"),
        pytest.param({"cache_read": 100_001}, 0.00500005, id="cache-read-one-over"),
        pytest.param({"cache_write": 100_000}, 0.0125, id="cache-write-at-threshold"),
        pytest.param({"cache_write": 100_001}, 0.062500625, id="cache-write-one-over"),
        pytest.param(
            {"input_tokens": 1_000, "cache_read": 99_000, "cache_write": 1_001},
            0.006075625,
            id="three-buckets-sum-over",
        ),
        pytest.param(
            {"input_tokens": 1_000, "cache_read": 98_000, "cache_write": 1_000},
            0.001205,
            id="three-buckets-sum-at-threshold",
        ),
        pytest.param(
            {"input_tokens": 50_000, "output_tokens": 500_000},
            0.255,
            id="output-never-counts-toward-the-threshold",
        ),
        pytest.param(
            {"input_tokens": 100_000, "output_tokens": 2_000},
            0.011,
            id="research-case-at-threshold",
        ),
        pytest.param(
            {"input_tokens": 150_000, "output_tokens": 2_000}, 0.08, id="research-case-over"
        ),
        pytest.param({"output_tokens": 10_000_000}, 5.0, id="output-only"),
        pytest.param({}, 0.0, id="no-tokens"),
    ],
)
def test_haiku_long_prompt_tier_boundaries(tokens: dict[str, int], expected: float) -> None:
    assert estimate_cost_with_registry("anthropic", _HAIKU, **tokens) == pytest.approx(
        expected, rel=1e-9, abs=1e-12
    )


@pytest.mark.parametrize(
    "shape", [_HAIKU, f"{_HAIKU}[1m]", f"anthropic/{_HAIKU}", f"anthropic/{_HAIKU}[1m]"]
)
def test_the_tier_resolves_through_every_id_shape(shape: str) -> None:
    assert usage_multiplier("anthropic", shape, prompt_tokens=100_000) == 1.0
    assert usage_multiplier("anthropic", shape, prompt_tokens=100_001) == 5.0
    assert estimate_cost_with_registry("anthropic", shape, input_tokens=150_000) == pytest.approx(
        0.075
    )


def test_the_tier_scales_a_manual_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _override(monkeypatch, "anthropic", _HAIKU)
    base = estimate_cost_with_registry(
        "anthropic", _HAIKU, input_tokens=100_000, output_tokens=1_000
    )
    over = estimate_cost_with_registry(
        "anthropic", _HAIKU, input_tokens=100_001, output_tokens=1_000
    )
    assert base == pytest.approx(0.102)
    assert over == pytest.approx(0.510005)


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("anthropic", "claude-sonnet-5-5"),
        ("anthropic", "claude-opus-5-5"),
        ("anthropic", "claude-haiku-4-5"),
        ("anthropic", "claude-fable-5-2"),
        ("openai", _HAIKU),
        ("gemini", _HAIKU),
        ("antigravity", _HAIKU),
    ],
)
def test_no_other_model_or_provider_is_scaled(
    monkeypatch: pytest.MonkeyPatch, provider: str, model: str
) -> None:
    _override(monkeypatch, provider, model)
    assert usage_multiplier(provider, model, prompt_tokens=500_000) == 1.0
    linear = estimate_cost_with_registry(provider, model, input_tokens=100_000)
    assert estimate_cost_with_registry(provider, model, input_tokens=500_000) == pytest.approx(
        5 * linear
    )


@pytest.mark.parametrize("model", ["claude-haiku-9-9", "", "claude-haiku-5-5-20990101"])
def test_a_missing_row_prices_at_zero_even_over_the_tier(model: str) -> None:
    assert get_effective_pricing("anthropic", model) is None
    assert estimate_cost_with_registry("anthropic", model, input_tokens=500_000) == 0.0
    assert usage_multiplier("anthropic", model, prompt_tokens=500_000) == 1.0


def test_a_tier_without_a_row_prices_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = {k: v for k, v in pricing_catalog.DEFAULT_PRICING["anthropic"].items() if k != _HAIKU}
    monkeypatch.setitem(pricing_catalog.DEFAULT_PRICING, "anthropic", rows)
    assert estimate_cost_with_registry("anthropic", _HAIKU, input_tokens=500_000) == 0.0


@pytest.mark.parametrize(
    ("model", "expected_base"),
    [("claude-opus-5-5", 0.014), ("claude-fable-5-2", 0.028)],
)
def test_the_fast_multiplier_doubles_every_component(model: str, expected_base: float) -> None:
    tokens = {"input_tokens": 1_000, "output_tokens": 500}
    assert estimate_cost_with_registry("anthropic", model, **tokens) == pytest.approx(expected_base)
    assert estimate_cost_with_registry("anthropic", model, **tokens, speed=None) == pytest.approx(
        expected_base
    )
    assert estimate_cost_with_registry(
        "anthropic", model, **tokens, speed="standard"
    ) == pytest.approx(expected_base)
    assert estimate_cost_with_registry("anthropic", model, **tokens, speed="fast") == pytest.approx(
        2 * expected_base
    )


def test_the_fast_multiplier_covers_cache_components_and_an_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _override(monkeypatch, "anthropic", "claude-opus-5")
    tokens = {"input_tokens": 1_000, "output_tokens": 500, "cache_read": 2_000, "cache_write": 100}
    base = estimate_cost_with_registry("anthropic", "claude-opus-5", **tokens)
    assert base == pytest.approx(0.0084)
    assert estimate_cost_with_registry(
        "anthropic", "claude-opus-5", **tokens, speed="fast"
    ) == pytest.approx(0.0168)


@pytest.mark.parametrize(
    ("provider", "model"),
    [("anthropic", "claude-sonnet-5-5"), ("anthropic", _HAIKU), ("openai", "claude-opus-5-5")],
)
def test_fast_is_ignored_for_a_model_that_is_not_fast_capable(provider: str, model: str) -> None:
    assert usage_multiplier(provider, model, prompt_tokens=10, speed="fast") == 1.0


def test_tier_and_fast_multiply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pricing_catalog, "FAST_CAPABLE_MODELS", frozenset({_HAIKU}))
    assert usage_multiplier("anthropic", _HAIKU, prompt_tokens=100_001, speed="fast") == 10.0
    assert usage_multiplier("anthropic", _HAIKU, prompt_tokens=100_000, speed="fast") == 2.0


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        pytest.param({"input_tokens": -5}, -5e-7, id="negative-tokens-stay-linear"),
        pytest.param(
            {"input_tokens": 200_000, "cache_read": -150_000},
            0.0185,
            id="negatives-offset-the-prompt",
        ),
        pytest.param({"input_tokens": 10**15}, 5 * 10**8, id="huge-int"),
        pytest.param({"input_tokens": 100_000.5}, 0.05000025, id="float-tokens"),
    ],
)
def test_hostile_token_counts_do_not_raise(tokens: dict[str, float], expected: float) -> None:
    assert estimate_cost_with_registry("anthropic", _HAIKU, **tokens) == pytest.approx(expected)


def _anthropic_body(model: str = _HAIKU, **usage: object) -> dict[str, object]:
    return {"model": model, "usage": usage}


def _cost(body: object, model: str = _HAIKU, *, protocol: str = "anthropic") -> float | None:
    assert (rates := snapshot_rates("anthropic", model)) is not None
    return provider_usage_cost(protocol, body, model, rates)


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        pytest.param({"input_tokens": 100_000, "output_tokens": 2_000}, 0.011, id="at-threshold"),
        pytest.param({"input_tokens": 100_001, "output_tokens": 2_000}, 0.0550005, id="one-over"),
        pytest.param({"input_tokens": 150_000, "output_tokens": 2_000}, 0.08, id="research-case"),
        pytest.param(
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 99_000,
                "cache_creation_input_tokens": 1_001,
            },
            0.005575625,
            id="cache-buckets-count-toward-the-prompt",
        ),
        pytest.param(
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 99_000,
                "cache_creation_input_tokens": 1_000,
            },
            0.001115,
            id="cache-buckets-at-threshold",
        ),
        pytest.param(
            {"input_tokens": 50_000, "output_tokens": 500_000}, 0.255, id="output-excluded"
        ),
        pytest.param({"input_tokens": 0, "output_tokens": 0}, 0.0, id="zero-tokens"),
        pytest.param(
            {"input_tokens": 2**31, "output_tokens": 0}, 1073.741824, id="largest-accepted-count"
        ),
    ],
)
def test_provider_usage_cost_applies_the_long_prompt_tier(
    usage: dict[str, int], expected: float
) -> None:
    assert _cost(_anthropic_body(**usage)) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_provider_usage_cost_does_not_tier_the_openai_protocol() -> None:
    rates = {"input": 1.0, "output": 2.0, "cacheRead": 0.5, "cacheWrite": 0.0}
    usage = {
        "prompt_tokens": 150_000,
        "completion_tokens": 2_000,
        "prompt_tokens_details": {"cached_tokens": 50_000},
    }
    body = {"model": _HAIKU, "usage": usage}
    assert provider_usage_cost("openai", body, _HAIKU, rates) == pytest.approx(0.129)


@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        ("fast", 0.028),
        ("standard", 0.014),
        (None, 0.014),
        (["fast"], 0.014),
        ({"a": 1}, 0.014),
        (True, 0.014),
        (1, 0.014),
    ],
)
def test_provider_usage_cost_applies_the_fast_multiplier(speed: object, expected: float) -> None:
    model = "claude-opus-5-5"
    usage: dict[str, object] = {"input_tokens": 1_000, "output_tokens": 500, "speed": speed}
    assert _cost(_anthropic_body(model, **usage), model) == pytest.approx(expected)


def test_provider_usage_cost_without_a_speed_field_is_the_base_cost() -> None:
    model = "claude-opus-5-5"
    assert _cost(
        _anthropic_body(model, input_tokens=1_000, output_tokens=500), model
    ) == pytest.approx(0.014)


def test_provider_usage_cost_ignores_fast_for_haiku() -> None:
    assert _cost(
        _anthropic_body(input_tokens=1_000, output_tokens=0, speed="fast")
    ) == pytest.approx(0.0001)


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param({"input_tokens": -1, "output_tokens": 0}, id="negative"),
        pytest.param({"input_tokens": 2**31 + 1, "output_tokens": 0}, id="over-the-cap"),
        pytest.param({"input_tokens": 10**30, "output_tokens": 0}, id="huge"),
        pytest.param({"input_tokens": 100_000.0, "output_tokens": 0}, id="float"),
        pytest.param({"input_tokens": True, "output_tokens": 0}, id="bool"),
        pytest.param({"input_tokens": "100001", "output_tokens": 0}, id="string"),
        pytest.param(
            {"input_tokens": 1, "output_tokens": 0, "cache_read_input_tokens": -1},
            id="negative-cache",
        ),
        pytest.param({"input_tokens": 1}, id="missing-output"),
    ],
)
def test_provider_usage_cost_rejects_hostile_counts_as_unknown(usage: dict[str, object]) -> None:
    assert _cost(_anthropic_body(**usage)) is None


def test_snapshot_rates_prices_haiku_and_not_a_missing_model() -> None:
    assert snapshot_rates("anthropic", _HAIKU) == _HAIKU_RATES
    assert snapshot_rates("anthropic", "claude-haiku-9-9") is None
