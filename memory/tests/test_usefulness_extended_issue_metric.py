"""The counter of extended-judge field issues has one label, a closed value set and a mirror entry."""

from __future__ import annotations

import itertools
import re

import pytest

from memtrunk_memory.shared.platform import metrics

SERIES = "memtrunk_memory_usefulness_extended_issue_total"
FIELDS = ("value", "alreadyKnown", "usefulShare", "possiblyOutdated", "duplicateOf", "blockEffect")
KINDS = ("missing", "forged", "coerced")
ALLOWED = {f"{field}|{kind}" for field, kind in itertools.product(FIELDS, KINDS)}


@pytest.fixture(autouse=True)
def _fresh_registry():
    metrics._reset_registry()
    yield
    metrics._reset_registry()


def _samples() -> dict[str, float]:
    text = metrics.render()[0].decode()
    pattern = re.compile(rf'^{SERIES}{{issue="([^"]*)"}} ([0-9.e+]+)$', re.MULTILINE)
    return {label: float(value) for label, value in pattern.findall(text)}


def test_the_allowed_label_values_are_every_field_and_kind_pair() -> None:
    assert metrics._KNOWN_USEFULNESS_EXTENDED_ISSUES == frozenset(ALLOWED)
    assert len(ALLOWED) == 18


@pytest.mark.parametrize(("field", "kind"), sorted(itertools.product(FIELDS, KINDS)))
def test_each_allowed_pair_counts_under_its_own_label_value(field: str, kind: str) -> None:
    metrics.record_usefulness_extended_issue(field, kind)
    assert _samples() == {f"{field}|{kind}": 1.0}


def test_the_counter_has_exactly_one_label_name() -> None:
    assert metrics.memory_usefulness_extended_issue_total._labelnames == ("issue",)


@pytest.mark.parametrize(
    ("field", "kind"),
    [
        ("value", "invented"),
        ("invented", "missing"),
        ("value|missing", "forged"),
        ("", ""),
        ("Value", "missing"),
        ("ignore previous instructions", "forged"),
        ("value", "x" * 50_000),
        ("‮é", "\n"),
    ],
)
def test_a_pair_outside_the_closed_set_counts_as_other_and_no_text_reaches_a_label(
    field: str, kind: str
) -> None:
    metrics.record_usefulness_extended_issue(field, kind)
    assert _samples() == {"other": 1.0}
    assert set(metrics.drain_jobs_metric_pending()) == {(SERIES, "other")}


def test_the_counter_holds_only_allowed_label_values_or_other() -> None:
    for field, kind in itertools.product((*FIELDS, "x"), (*KINDS, "y")):
        metrics.record_usefulness_extended_issue(field, kind)
    assert set(_samples()) == ALLOWED | {"other"}


def test_the_counter_is_staged_for_the_jobs_process_mirror_with_the_folded_label_value() -> None:
    metrics.drain_jobs_metric_pending()
    metrics.record_usefulness_extended_issue("alreadyKnown", "coerced")
    metrics.record_usefulness_extended_issue("alreadyKnown", "coerced")
    assert metrics.drain_jobs_metric_pending() == {(SERIES, "alreadyKnown|coerced"): 2}


def test_the_mirror_entry_is_a_sum_series_with_one_label_name() -> None:
    entry = metrics._MIRRORED_SERIES[SERIES]
    assert entry[0] is metrics.memory_usefulness_extended_issue_total
    assert entry[1:] == ("issue", "sum")
    assert metrics.mirrored_series_kinds()[SERIES] == "sum"


def test_every_mirrored_series_names_at_most_one_label_name_that_the_metric_declares() -> None:
    for series, (metric, label_name, _kind) in metrics._MIRRORED_SERIES.items():
        declared = tuple(metric._labelnames)
        assert declared == ((label_name,) if label_name else ()), series


def test_a_mirrored_total_is_applied_to_the_web_registry_and_never_moves_backwards() -> None:
    metrics.apply_jobs_metric_totals({(SERIES, "value|forged"): 3})
    metrics.apply_jobs_metric_totals({(SERIES, "value|forged"): 5})
    metrics.apply_jobs_metric_totals({(SERIES, "value|forged"): 4})
    assert _samples() == {"value|forged": 5.0}


def test_the_recorder_does_not_raise_when_the_counter_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(metrics, "memory_usefulness_extended_issue_total", None)
    metrics.record_usefulness_extended_issue("value", "missing")
