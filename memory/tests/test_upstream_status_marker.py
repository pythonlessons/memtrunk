"""The client believes the gateway's upstream-status marker only for a strict call to the gateway."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from memtrunk_memory.clients.llm_client import (
    UNKNOWN_COST,
    LLMClient,
    LLMEndpoint,
    LLMInvalidResponse,
    LLMNoGeneration,
    LLMTransientError,
    LLMUpstreamStatus,
)
from memtrunk_memory.ingestion.summarizer import (
    ApiSummarizer,
    SummarizerTransientError,
    SummarizerUpstreamStatusError,
    reset_summarizer_for_testing,
)
from memtrunk_memory.shared.llm_vocab import (
    NO_GENERATION_HEADER,
    UPSTREAM_ERROR_STATUSES,
    UPSTREAM_STATUS_HEADER,
    upstream_error_status,
)
from tests.settings_support import reset_settings_caches

GATEWAY = "http://gateway.test"
FOREIGN = "https://provider.example.test"
MODEL = "claude-haiku-4-5"
MARKED = {UPSTREAM_STATUS_HEADER: "503"}


def _client(handler, *, base: str = GATEWAY, protocol: str = "anthropic") -> LLMClient:
    return LLMClient(
        LLMEndpoint(protocol, base, "synthetic-key", MODEL),
        gateway_url=GATEWAY,
        http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _answering(status: int, headers: dict[str, str] | None = None, body: Any = None):
    return lambda request: httpx.Response(status, json=body or {}, headers=headers)


async def _strict(llm: LLMClient):
    return await llm.complete("s", "p", max_tokens=1, single_attempt=True)


@pytest.mark.parametrize("status", sorted(UPSTREAM_ERROR_STATUSES))
def test_every_closed_set_status_is_honored(status):
    headers = {UPSTREAM_STATUS_HEADER: str(status)}
    assert upstream_error_status(trusted=True, status=502, headers=headers) == status


@pytest.mark.parametrize("response_status", [500, 502, 503, 504, 529, 599])
def test_any_5xx_response_may_carry_the_marker(response_status):
    assert upstream_error_status(trusted=True, status=response_status, headers=MARKED) == 503


@pytest.mark.parametrize("response_status", [200, 204, 301, 400, 401, 404, 429, 499])
def test_a_response_below_500_proves_nothing(response_status):
    assert upstream_error_status(trusted=True, status=response_status, headers=MARKED) is None


def test_an_untrusted_endpoint_proves_nothing():
    assert upstream_error_status(trusted=False, status=502, headers=MARKED) is None


def test_a_missing_header_proves_nothing():
    assert upstream_error_status(trusted=True, status=502, headers={}) is None


@pytest.mark.parametrize(
    "value",
    [
        "",
        "0",
        "200",
        "429",
        "499",
        "501",
        "505",
        "599",
        "999",
        "50",
        "5029",
        "0502",
        "+502",
        "-502",
        " 502",
        "502 ",
        "502\n",
        "5 02",
        "5.02",
        "5e2",
        "0x1f6",
        "1_00",
        "٥٠٢",
        "５０２",
        "²²²",
        "sixty",
    ],
)
def test_only_three_plain_ascii_digits_in_the_closed_set_are_honored(value):
    assert (
        upstream_error_status(trusted=True, status=502, headers={UPSTREAM_STATUS_HEADER: value})
        is None
    )


@pytest.mark.parametrize("digit", ["5", "9", "0"])
def test_a_huge_header_value_is_refused_without_a_digit_conversion_error(digit):
    result = upstream_error_status(
        trusted=True, status=502, headers={UPSTREAM_STATUS_HEADER: digit * 50_000}
    )
    assert result is None


async def test_a_huge_header_value_on_the_wire_is_an_ordinary_invalid_response():
    llm = _client(_answering(502, {UPSTREAM_STATUS_HEADER: "5" * 50_000}))
    with pytest.raises(LLMInvalidResponse) as caught:
        await _strict(llm)
    assert not isinstance(caught.value, LLMUpstreamStatus)
    assert caught.value.cost == UNKNOWN_COST


async def test_a_marked_strict_failure_raises_the_typed_status_error():
    with pytest.raises(LLMUpstreamStatus) as caught:
        await _strict(_client(_answering(502, MARKED)))
    assert (caught.value.status, caught.value.upstream_status) == (502, 503)
    assert caught.value.cost == UNKNOWN_COST
    assert isinstance(caught.value, LLMTransientError)


async def test_an_unmarked_strict_failure_stays_an_ordinary_invalid_response():
    with pytest.raises(LLMInvalidResponse) as caught:
        await _strict(_client(_answering(502)))
    assert not isinstance(caught.value, LLMUpstreamStatus)


async def test_a_marker_from_a_foreign_endpoint_proves_nothing():
    with pytest.raises(LLMInvalidResponse) as caught:
        await _strict(_client(_answering(502, MARKED), base=FOREIGN))
    assert not isinstance(caught.value, LLMUpstreamStatus)


async def test_a_marker_on_a_non_anthropic_protocol_proves_nothing():
    with pytest.raises(Exception) as caught:
        await _strict(_client(_answering(502, MARKED), protocol="openai"))
    assert not isinstance(caught.value, LLMUpstreamStatus)


async def test_a_marker_on_a_call_that_is_not_strict_is_not_believed():
    with pytest.raises(Exception) as caught:
        await _client(_answering(502, MARKED)).complete("s", "p", max_tokens=1)
    assert not isinstance(caught.value, LLMUpstreamStatus)


@pytest.mark.parametrize("status", [400, 404, 422])
async def test_a_marker_on_a_non_5xx_strict_response_is_not_believed(status):
    with pytest.raises(LLMInvalidResponse) as caught:
        await _strict(_client(_answering(status, MARKED)))
    assert not isinstance(caught.value, LLMUpstreamStatus)


async def test_a_no_generation_proof_wins_over_a_marker():
    headers = {NO_GENERATION_HEADER: "overloaded", UPSTREAM_STATUS_HEADER: "529"}
    with pytest.raises(LLMNoGeneration) as caught:
        await _strict(_client(_answering(529, headers)))
    assert caught.value.token == "overloaded"


@pytest.fixture
def summarizer(monkeypatch):
    monkeypatch.setenv("MEMORY_GATEWAY_URL", GATEWAY)
    reset_settings_caches()
    reset_summarizer_for_testing()
    yield ApiSummarizer(base_url=None, api_key="k", model=MODEL)
    reset_summarizer_for_testing()


async def _post_once(summarizer: ApiSummarizer, status: int, headers: dict[str, str] | None):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_answering(status, headers))
    ) as http:
        return await summarizer._post_once(
            http, GATEWAY, "k", MODEL, "system", "prompt", 16, single_attempt=True
        )


async def test_post_once_raises_the_summarizer_status_error_for_a_marked_failure(summarizer):
    with pytest.raises(SummarizerUpstreamStatusError) as caught:
        await _post_once(summarizer, 502, MARKED)
    assert (caught.value.status, caught.value.upstream_status) == (502, 503)
    assert isinstance(caught.value, SummarizerTransientError)


async def test_post_once_keeps_an_unmarked_failure_an_ordinary_transient_error(summarizer):
    with pytest.raises(SummarizerTransientError) as caught:
        await _post_once(summarizer, 502, None)
    assert not isinstance(caught.value, SummarizerUpstreamStatusError)
