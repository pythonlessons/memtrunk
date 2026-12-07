"""A summarizer-unavailable release honours the server's own retry hint inside the fault window."""

from __future__ import annotations

import pytest

from memtrunk_memory.clients.llm_client import LLMBudgetExhausted, LLMRateLimited, raise_for_status
from memtrunk_memory.ingestion.consolidation import _fault_defer_sec, _unavailable_defer_sec
from memtrunk_memory.ingestion.summarizer import SummarizerUnavailableError, summarizer_error

GATE, CEILING = 60.0, 3600.0


def unavailable(**kwargs) -> SummarizerUnavailableError:
    return SummarizerUnavailableError("HTTP 429", status=429, **kwargs)


@pytest.mark.parametrize("deferrals", [0, 1, 4, 20])
def test_without_a_hint_the_ordinary_exponential_backoff_applies(deferrals):
    assert _unavailable_defer_sec(unavailable(), deferrals, GATE, CEILING) == _fault_defer_sec(
        deferrals, GATE, CEILING
    )


@pytest.mark.parametrize(
    ("hint", "expected"),
    [(0.0, GATE), (5.0, GATE), (600.0, 600.0), (3600.0, CEILING), (86_400.0, CEILING)],
)
def test_a_hint_is_clamped_to_the_same_window_as_every_fault_release(hint, expected):
    assert _unavailable_defer_sec(unavailable(retry_after_s=hint), 7, GATE, CEILING) == expected


def test_a_daily_gateway_cap_defers_to_the_reset_it_names():
    payload = '{"error": {"message": "Daily spend limit reached", "retry_after": 1800}}'
    with pytest.raises(LLMBudgetExhausted) as caught:
        raise_for_status(429, body=payload, headers={"retry-after": "1800"}, gateway=True)
    error = summarizer_error(caught.value)
    assert error.budget_exhausted and error.retry_after_s == 1800
    assert _unavailable_defer_sec(error, 0, GATE, CEILING) == 1800


def test_a_monthly_gateway_cap_names_no_reset_and_backs_off_normally():
    with pytest.raises(LLMBudgetExhausted) as caught:
        raise_for_status(429, body='{"error": {"message": "Monthly spend limit reached"}}', gateway=True)
    error = summarizer_error(caught.value)
    assert error.budget_exhausted and error.retry_after_s is None
    assert _unavailable_defer_sec(error, 3, GATE, CEILING) == _fault_defer_sec(3, GATE, CEILING)


def test_a_plain_rate_limit_is_not_a_budget_refusal():
    with pytest.raises(LLMRateLimited) as caught:
        raise_for_status(429, body="{}", headers={"retry-after": "90"})
    error = summarizer_error(caught.value)
    assert not error.budget_exhausted and error.retry_after_s == 90
    assert _unavailable_defer_sec(error, 0, GATE, CEILING) == 90
