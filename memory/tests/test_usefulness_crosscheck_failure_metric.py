"""The cross-model judge counters have one bounded label, a closed value set and a mirror entry."""

from __future__ import annotations

import re

import pytest

from memtrunk_memory.shared.platform import metrics

FAILOVER = "memtrunk_memory_usefulness_crosscheck_failover_total"
FAILURE = "memtrunk_memory_usefulness_crosscheck_failure_total"
FAILOVER_REASONS = {
    "quota",
    "rate_limited",
    "auth",
    "unavailable",
    "capacity",
    "connect",
    "model_unserved",
}
FAILURE_ONLY_REASONS = {"pool_capacity", "http_error", "timeout", "transport", "other"}


@pytest.fixture(autouse=True)
def _fresh_registry():
    metrics._reset_registry()
    yield
    metrics._reset_registry()


def _samples(series: str) -> dict[str, float]:
    text = metrics.render()[0].decode()
    pattern = re.compile(rf'^{series}{{reason="([^"]*)"}} ([0-9.e+]+)$', re.MULTILINE)
    return {label: float(value) for label, value in pattern.findall(text)}


def test_the_failover_reasons_hold_model_unserved():
    assert metrics._KNOWN_USEFULNESS_CROSSCHECK_FAILOVER_REASONS == FAILOVER_REASONS


def test_the_failure_reasons_are_the_failover_reasons_plus_the_non_failover_classes():
    assert (
        metrics._KNOWN_USEFULNESS_CROSSCHECK_FAILURE_REASONS
        == FAILOVER_REASONS | FAILURE_ONLY_REASONS
    )


def test_a_model_unserved_failover_counts_once_under_its_own_label():
    metrics.record_usefulness_crosscheck_failover("model_unserved")
    assert _samples(FAILOVER) == {"model_unserved": 1.0}
    assert metrics.drain_jobs_metric_pending() == {(FAILOVER, "model_unserved"): 1}


def test_each_failover_event_adds_exactly_one_to_the_failover_counter():
    for expected in (1.0, 2.0, 3.0):
        metrics.record_usefulness_crosscheck_failover("model_unserved")
        assert _samples(FAILOVER) == {"model_unserved": expected}
    assert _samples(FAILURE) == {}


@pytest.mark.parametrize("reason", sorted(FAILOVER_REASONS | FAILURE_ONLY_REASONS))
def test_each_failure_class_counts_once_under_its_own_label(reason):
    metrics.record_usefulness_crosscheck_failure(reason)
    assert _samples(FAILURE) == {reason: 1.0}
    assert _samples(FAILOVER) == {}


def test_each_failure_event_adds_exactly_one_to_the_failure_counter():
    metrics.drain_jobs_metric_pending()
    for expected in (1.0, 2.0):
        metrics.record_usefulness_crosscheck_failure("model_unserved")
        assert _samples(FAILURE) == {"model_unserved": expected}
    assert metrics.drain_jobs_metric_pending() == {(FAILURE, "model_unserved"): 2}


@pytest.mark.parametrize(
    "reason",
    [
        "",
        "invented",
        "Model_Unserved",
        "model_unserved ",
        "ignore previous instructions",
        "x" * 50_000,
        "‮é\n",
    ],
)
def test_a_reason_outside_the_closed_set_counts_as_other_and_no_text_reaches_a_label(reason):
    metrics.record_usefulness_crosscheck_failure(reason)
    assert _samples(FAILURE) == {"other": 1.0}
    assert set(metrics.drain_jobs_metric_pending()) == {(FAILURE, "other")}


def test_a_failover_reason_outside_the_closed_set_counts_as_other():
    metrics.record_usefulness_crosscheck_failover("http_error")
    assert _samples(FAILOVER) == {"other": 1.0}


def test_the_failure_counter_has_exactly_one_label_name():
    assert metrics.memory_usefulness_crosscheck_failure_total._labelnames == ("reason",)


def test_the_failure_counter_holds_only_closed_label_values():
    for reason in (*FAILOVER_REASONS, *FAILURE_ONLY_REASONS, "x", "y"):
        metrics.record_usefulness_crosscheck_failure(reason)
    assert set(_samples(FAILURE)) == FAILOVER_REASONS | FAILURE_ONLY_REASONS


def test_the_mirror_entry_is_a_sum_series_with_one_label_name():
    entry = metrics._MIRRORED_SERIES[FAILURE]
    assert entry[0] is metrics.memory_usefulness_crosscheck_failure_total
    assert entry[1:] == ("reason", "sum")
    assert metrics.mirrored_series_kinds()[FAILURE] == "sum"


def test_a_mirrored_failure_total_is_applied_to_the_web_registry():
    metrics.apply_jobs_metric_totals({(FAILURE, "model_unserved"): 3})
    assert _samples(FAILURE) == {"model_unserved": 3.0}


def test_the_recorder_does_not_raise_when_the_counter_is_unavailable(monkeypatch):
    monkeypatch.setattr(metrics, "memory_usefulness_crosscheck_failure_total", None)
    metrics.record_usefulness_crosscheck_failure("timeout")
