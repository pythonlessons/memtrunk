"""Money failures are named by the error body, not by the status alone."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from memtrunk_memory.clients.llm_client import (
    LLMAuthRejected,
    LLMBudgetExhausted,
    LLMError,
    LLMPayloadRejected,
    LLMQuotaExhausted,
    LLMRateLimited,
    LLMUnavailable,
    quota_marker,
    raise_for_status,
)
from memtrunk_memory.ingestion import summarizer
from memtrunk_memory.ingestion.summarizer import (
    SummarizerPermanentError,
    SummarizerQuotaError,
    SummarizerTransientError,
    SummarizerUnavailableError,
    probe_api_summarizer,
)


def body(**error) -> str:
    return json.dumps({"error": error})


@pytest.mark.parametrize(
    ("status", "payload", "marker"),
    [
        (429, body(code="insufficient_quota"), "insufficient_quota"),
        (429, body(type="Billing_Error"), "billing_error"),
        (402, body(message="Your credit balance is too low"), "credit balance is too low"),
        (400, body(message="You have reached your specified workspace spend limit"), "spend limit"),
        (402, body(metadata={"limit_source": "openrouter_credits"}), "openrouter_credits"),
        (400, body(message="malformed payload: messages.0.content"), None),
        (429, body(message="Rate limit reached, usage limit per minute"), None),
        (429, body(message="Daily spend limit reached", retry_after=60), None),
        (500, body(code="insufficient_quota"), None),
        (429, "not json", None),
        (429, "[]", None),
        (429, None, None),
        (429, "[" * 100_000, None),
    ],
)
def test_quota_marker_is_a_fixed_token_never_body_text(status, payload, marker):
    assert quota_marker(status, payload) == marker


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (402, None, LLMQuotaExhausted),
        (429, body(code="credit_balance_exhausted"), LLMQuotaExhausted),
        (400, body(message="Your credit balance is too low to access the API"), LLMQuotaExhausted),
        (400, body(message="invalid schema"), LLMPayloadRejected),
        (400, None, LLMPayloadRejected),
        (429, body(message="slow down"), LLMRateLimited),
        (503, None, LLMUnavailable),
        (401, None, LLMAuthRejected),
    ],
)
def test_status_classification_uses_the_body_only_on_money_statuses(status, payload, expected):
    with pytest.raises(expected) as caught:
        raise_for_status(status, body=payload)
    assert type(caught.value) is expected
    assert caught.value.status == status


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (402, None, SummarizerQuotaError),
        (400, body(message="invalid schema"), SummarizerPermanentError),
        (429, body(message="slow down"), SummarizerUnavailableError),
        (503, None, SummarizerUnavailableError),
        (401, None, SummarizerTransientError),
        (404, None, SummarizerTransientError),
    ],
)
def test_the_summarizer_vocabulary_is_unchanged_over_the_client_error_set(
    status, payload, expected
):
    """Consolidation and the failover driver branch on these classes and an operator reads their
    names in lastError, so a client error reaches them under the summarizer's own name."""
    with pytest.raises(LLMError) as caught:
        raise_for_status(status, body=payload)
    translated = summarizer.summarizer_error(caught.value)
    assert type(translated) is expected
    assert translated.status == status


def test_a_gateway_spend_cap_is_a_typed_budget_refusal_with_its_retry_hint():
    payload = body(type="rate_limit_error", message="Daily spend limit reached", retry_after=3600)
    with pytest.raises(LLMBudgetExhausted) as caught:
        raise_for_status(429, body=payload, headers={"retry-after": "3600"}, gateway=True)
    assert caught.value.retry_after_s == 3600 and caught.value.status == 429
    translated = summarizer.summarizer_error(caught.value)
    assert type(translated) is SummarizerUnavailableError
    assert translated.budget_exhausted and translated.retry_after_s == 3600


def test_the_monthly_gateway_caps_carry_no_retry_hint():
    for message in ("Monthly spend limit reached", "Monthly token limit reached"):
        with pytest.raises(LLMBudgetExhausted) as caught:
            raise_for_status(429, body=body(message=message), gateway=True)
        assert caught.value.retry_after_s is None


def test_the_same_429_from_a_foreign_endpoint_is_only_a_rate_limit():
    """A foreign endpoint's refusal never names itself the gateway's spend cap."""
    with pytest.raises(LLMRateLimited) as caught:
        raise_for_status(429, body=body(message="Daily spend limit reached"), gateway=False)
    assert not isinstance(caught.value, LLMBudgetExhausted)


def test_a_quota_error_advances_the_chain_but_is_not_a_free_defer():
    assert issubclass(SummarizerQuotaError, SummarizerTransientError)
    assert not issubclass(SummarizerQuotaError, SummarizerUnavailableError)


def test_the_error_message_names_the_marker_never_the_body():
    secret = "synthetic-secret-echo"
    with pytest.raises(LLMQuotaExhausted) as caught:
        raise_for_status(
            400, body=body(message=f"credit balance is too low for {secret}")
        )
    assert secret not in str(caught.value)
    assert "credit balance is too low" in str(caught.value)


async def test_the_probe_names_which_money_condition_failed():
    with respx.mock() as wire:
        wire.post("https://synthetic.example.test/v1/messages").respond(
            402, json={"error": {"message": "insufficient balance"}}
        )
        ok, message = await probe_api_summarizer(
            base_url="https://synthetic.example.test", api_key="k", model="claude-opus-4-6"
        )
    assert not ok and message == "HTTP 402 (quota: insufficient balance)"
    with respx.mock() as wire:
        wire.post("https://synthetic.example.test/v1/messages").respond(500)
        assert await probe_api_summarizer(
            base_url="https://synthetic.example.test", api_key="k", model="claude-opus-4-6"
        ) == (False, "HTTP 500")


async def test_a_wire_402_is_a_quota_error_end_to_end(monkeypatch):
    candidate = summarizer.ApiSummarizer(
        base_url="https://synthetic.example.test", api_key="k", model="claude-opus-4-6"
    )
    with respx.mock() as wire:
        wire.post("https://synthetic.example.test/v1/messages").mock(
            return_value=httpx.Response(402, json={"error": {"message": "x"}})
        )
        with pytest.raises(SummarizerQuotaError):
            await candidate._post_once(
                httpx.AsyncClient(), "https://synthetic.example.test", "k", "claude-opus-4-6",
                "system", "prompt", 16,
            )
