"""A live call to the gateway believes the ``model_unserved`` proof and no other token."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from memtrunk_memory.clients.llm_client import (
    NOT_BILLED,
    LLMClient,
    LLMEndpoint,
    LLMNoGeneration,
    LLMNoGenerationTransient,
    LLMRateLimited,
    LLMTransientError,
    LLMUnavailable,
)
from memtrunk_memory.ingestion.spend_meter import spend_meter_scope
from memtrunk_memory.ingestion.summarizer import (
    ApiSummarizer,
    SummarizerNoGenerationTransientError,
    SummarizerTransientError,
    SummarizerUnavailableError,
    reset_summarizer_for_testing,
    summarizer_error,
)
from memtrunk_memory.ingestion.summarizer_resolution import _run_with_failover
from memtrunk_memory.shared.llm_vocab import (
    LIVE_NO_GENERATION_TOKENS,
    NO_GENERATION_HEADER,
    NO_GENERATION_TOKEN_STATUSES,
    no_generation_token,
)
from tests.settings_support import reset_settings_caches

GATEWAY = "http://gateway.test"
FOREIGN = "https://provider.example.test"
MODEL = "antigravity/claude-sonnet-4-6"
MARKED = {NO_GENERATION_HEADER: "model_unserved"}


def _client(handler, *, base: str = GATEWAY, protocol: str = "anthropic") -> LLMClient:
    return LLMClient(
        LLMEndpoint(protocol, base, "synthetic-key", MODEL),
        gateway_url=GATEWAY,
        http=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _answering(status: int, headers: dict[str, str] | None = None, body: Any = None):
    return lambda request: httpx.Response(status, json=body or {}, headers=headers)


async def _live(llm: LLMClient):
    return await llm.complete("s", "p", max_tokens=1)


def test_the_token_is_a_known_no_generation_token_paired_with_500_only():
    assert NO_GENERATION_TOKEN_STATUSES["model_unserved"] == frozenset({500})


def test_the_live_set_holds_exactly_the_one_token():
    assert LIVE_NO_GENERATION_TOKENS == frozenset({"model_unserved"})


@pytest.mark.parametrize("status", [200, 400, 401, 403, 404, 429, 499, 501, 502, 503, 504, 529])
def test_the_token_proves_nothing_on_a_status_other_than_500(status):
    assert no_generation_token(trusted=True, status=status, headers=MARKED) is None


def test_the_token_is_honored_on_a_trusted_500():
    assert no_generation_token(trusted=True, status=500, headers=MARKED) == "model_unserved"
    assert no_generation_token(trusted=False, status=500, headers=MARKED) is None


async def test_a_marked_live_500_raises_the_typed_transient_error():
    with pytest.raises(LLMNoGenerationTransient) as caught:
        await _live(_client(_answering(500, MARKED)))
    assert (caught.value.token, caught.value.status) == ("model_unserved", 500)
    assert caught.value.cost == NOT_BILLED
    assert isinstance(caught.value, LLMTransientError)
    assert not isinstance(caught.value, (LLMUnavailable, LLMNoGeneration))


async def test_the_body_text_never_reaches_the_error():
    body = {"error": {"message": "secret upstream detail sk-ant-leak"}}
    with pytest.raises(LLMNoGenerationTransient) as caught:
        await _live(_client(_answering(500, MARKED, body)))
    assert "sk-ant-leak" not in str(caught.value)


async def test_an_unmarked_live_500_behaves_as_before():
    with pytest.raises(LLMTransientError) as caught:
        await _live(_client(_answering(500)))
    assert type(caught.value) is LLMTransientError
    assert (caught.value.status, caught.value.cost) == (500, NOT_BILLED)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "MODEL_UNSERVED",
        "Model_Unserved",
        " model_unserved",
        "model_unserved ",
        "model_unserved\n",
        "model_unserved,model_unserved",
        "model-unserved",
        "model_unserved\x00",
        "made_up",
        "x" * 50_000,
        "model_unserved" * 5_000,
    ],
)
async def test_a_malformed_header_value_proves_nothing(value):
    with pytest.raises(LLMTransientError) as caught:
        await _live(_client(_answering(500, {NO_GENERATION_HEADER: value})))
    assert type(caught.value) is LLMTransientError


@pytest.mark.parametrize("token", ["rate_limited", "auth_rejected", "no_account", "pool_capacity"])
async def test_another_token_on_a_live_500_is_not_believed(token):
    with pytest.raises(LLMTransientError) as caught:
        await _live(_client(_answering(500, {NO_GENERATION_HEADER: token})))
    assert type(caught.value) is LLMTransientError


@pytest.mark.parametrize("status", [429, 502, 503, 504, 529])
async def test_the_token_on_another_live_status_keeps_the_status_classification(status):
    with pytest.raises(LLMTransientError) as caught:
        await _live(_client(_answering(status, MARKED)))
    assert not isinstance(caught.value, LLMNoGenerationTransient)
    assert (status == 429) is isinstance(caught.value, LLMRateLimited)


@pytest.mark.parametrize("token", ["overloaded", "pool_capacity"])
async def test_a_live_529_with_its_own_token_stays_an_ordinary_transient_error(token):
    with pytest.raises(LLMTransientError) as caught:
        await _live(_client(_answering(529, {NO_GENERATION_HEADER: token})))
    assert type(caught.value) is LLMTransientError


async def test_a_marker_from_a_foreign_endpoint_is_not_believed():
    with pytest.raises(LLMTransientError) as caught:
        await _live(_client(_answering(500, MARKED), base=FOREIGN))
    assert type(caught.value) is LLMTransientError


async def test_a_marker_on_the_openai_protocol_is_not_believed():
    with pytest.raises(LLMTransientError) as caught:
        await _live(_client(_answering(500, MARKED), protocol="openai"))
    assert type(caught.value) is LLMTransientError


async def test_a_marker_on_a_success_reply_is_ignored():
    body = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [{"type": "text", "text": "answer"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    completion = await _live(_client(_answering(200, MARKED, body)))
    assert completion.text == "answer"


async def test_a_strict_call_still_reads_the_token_as_a_no_generation_refusal():
    with pytest.raises(LLMNoGeneration) as caught:
        await _client(_answering(500, MARKED)).complete("s", "p", max_tokens=1, single_attempt=True)
    assert (caught.value.token, caught.value.status) == ("model_unserved", 500)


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
        return await summarizer._post_once(http, GATEWAY, "k", MODEL, "system", "prompt", 16)


def test_the_summarizer_error_keeps_the_token_and_status():
    translated = summarizer_error(LLMNoGenerationTransient("x", token="model_unserved", status=500))
    assert isinstance(translated, SummarizerNoGenerationTransientError)
    assert (translated.token, translated.status) == ("model_unserved", 500)


def test_the_summarizer_error_is_transient_and_neither_unavailable_nor_permanent():
    error = SummarizerNoGenerationTransientError("x", token="model_unserved", status=500)
    assert isinstance(error, SummarizerTransientError)
    assert not isinstance(error, SummarizerUnavailableError)


async def test_a_marked_live_post_raises_the_summarizer_error(summarizer):
    with pytest.raises(SummarizerNoGenerationTransientError) as caught:
        await _post_once(summarizer, 500, MARKED)
    assert (caught.value.token, caught.value.status) == ("model_unserved", 500)


async def test_an_unmarked_live_post_raises_the_plain_transient_error(summarizer):
    with pytest.raises(SummarizerTransientError) as caught:
        await _post_once(summarizer, 500, None)
    assert type(caught.value) is SummarizerTransientError


async def test_a_marked_live_post_is_a_known_zero_on_the_spend_meter(summarizer):
    with spend_meter_scope() as meter, pytest.raises(SummarizerNoGenerationTransientError):
        await _post_once(summarizer, 500, MARKED)
    assert (meter.attempts, meter.unknown_attempts, meter.known_subtotal) == (1, 0, 0.0)


async def test_an_unmarked_live_500_stays_an_unknown_cost_on_the_spend_meter(summarizer):
    with spend_meter_scope() as meter, pytest.raises(SummarizerTransientError):
        await _post_once(summarizer, 500, None)
    assert (meter.attempts, meter.unknown_attempts) == (1, 1)


async def test_the_failover_driver_advances_past_the_marked_candidate():
    calls: list[str] = []

    async def fn(candidate: str) -> str:
        calls.append(candidate)
        if candidate == "first":
            raise SummarizerNoGenerationTransientError("x", token="model_unserved", status=500)
        return "served"

    assert await _run_with_failover(["first", "second"], "digest", fn) == "served"
    assert calls == ["first", "second"]


async def test_the_failover_driver_raises_the_typed_error_when_every_candidate_is_marked():
    async def fn(candidate: str) -> str:
        raise SummarizerNoGenerationTransientError("x", token="model_unserved", status=500)

    with pytest.raises(SummarizerNoGenerationTransientError):
        await _run_with_failover(["first", "second"], "digest", fn)
