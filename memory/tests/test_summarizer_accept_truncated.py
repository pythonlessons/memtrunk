"""A reply cut off at the token cap passes the strict wire only when a caller asks for it."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from memtrunk_memory.ingestion.single_attempt import SummarizerSingleAttemptError
from memtrunk_memory.ingestion.summarizer import (
    ApiSummarizer,
    SummarizerTransientError,
    SummarizerTruncatedError,
    reset_summarizer_for_testing,
)
from memtrunk_memory.shared.llm_vocab import ACCEPT_TRUNCATED_HEADER
from tests.settings_support import reset_settings_caches

RELAY = "http://relay.internal.test:8090"
MODEL = "claude-haiku-4-5"
CUT_OFF = {"stop_reason": "max_tokens"}


@pytest.fixture(autouse=True)
def gateway(monkeypatch):
    monkeypatch.setenv("MEMORY_GATEWAY_URL", RELAY)
    reset_settings_caches()
    reset_summarizer_for_testing()
    yield
    reset_summarizer_for_testing()


def _reply(**change: Any) -> dict[str, Any]:
    return {
        "id": "msg-test",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "answer"}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    } | change


def _candidate() -> ApiSummarizer:
    return ApiSummarizer(base_url=None, api_key="k", model=MODEL)


class Gateway:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.seen: list[httpx.Request] = []
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        return httpx.Response(200, json=self.reply)

    @property
    def opted_in(self) -> bool:
        return any(ACCEPT_TRUNCATED_HEADER in request.headers for request in self.seen)


@pytest.fixture
async def cut_off_gateway():
    gateway = Gateway(_reply(**CUT_OFF))
    with patch(
        "memtrunk_memory.ingestion.summarizer.get_single_attempt_client",
        return_value=gateway.client,
    ):
        yield gateway
    await gateway.client.aclose()


async def _post_once(gateway: Gateway, **options: Any) -> tuple[str, bool]:
    return await _candidate()._post_once(
        gateway.client, RELAY, "k", MODEL, "system", "prompt", 16, single_attempt=True, **options
    )


async def test_a_strict_post_rejects_a_cut_off_reply_by_default(cut_off_gateway):
    with pytest.raises(SummarizerTransientError, match="Invalid single-attempt response"):
        await _post_once(cut_off_gateway)
    assert not cut_off_gateway.opted_in


async def test_a_strict_post_returns_a_cut_off_reply_marked_truncated_when_asked(cut_off_gateway):
    assert await _post_once(cut_off_gateway, accept_truncated=True) == ("answer", True)
    assert cut_off_gateway.seen[0].headers[ACCEPT_TRUNCATED_HEADER] == "1"


async def test_the_utility_call_rejects_a_cut_off_reply_and_never_asks_for_one(cut_off_gateway):
    """The agent report worker, the facts stage and the connection probe all use this call."""
    with pytest.raises(SummarizerSingleAttemptError):
        await _candidate().complete_single_attempt("system", "prompt", max_tokens=17)
    assert len(cut_off_gateway.seen) == 1 and not cut_off_gateway.opted_in


async def test_the_adjudication_call_rejects_a_cut_off_reply_and_never_asks_for_one(
    cut_off_gateway,
):
    """The adjudication call reaches the same strict wire and never sets the opt-in itself."""
    with pytest.raises(SummarizerSingleAttemptError):
        await _candidate().complete_adjudication(
            "system", "prompt", max_tokens=17, single_attempt=True
        )
    assert len(cut_off_gateway.seen) == 1 and not cut_off_gateway.opted_in


async def test_an_ordinary_reply_still_passes_both_calls_without_the_opt_in():
    gateway = Gateway(_reply())
    with patch(
        "memtrunk_memory.ingestion.summarizer.get_single_attempt_client",
        return_value=gateway.client,
    ):
        assert await _candidate().complete_single_attempt("s", "p", max_tokens=17) == "answer"
    assert not gateway.opted_in
    await gateway.client.aclose()


@pytest.fixture
def retry_enabled(monkeypatch):
    monkeypatch.setattr(
        "memtrunk_memory.ingestion.summarizer._truncation_retry_enabled", lambda: True
    )


async def test_a_truncated_call_below_the_retry_ceiling_retries_once_with_a_doubled_budget(
    retry_enabled,
):
    post = AsyncMock(side_effect=[("cut", True), ("whole", False)])
    summarizer = ApiSummarizer(base_url=None, api_key="k", model=MODEL, max_tokens=4096)
    with patch.object(ApiSummarizer, "_post_once", post):
        assert await summarizer._complete("system", "prompt") == "whole"
    assert [call.args[6] for call in post.await_args_list] == [4096, 8192]


async def test_a_truncated_call_at_the_retry_ceiling_is_not_retried(retry_enabled):
    post = AsyncMock(return_value=("cut", True))
    summarizer = ApiSummarizer(base_url=None, api_key="k", model=MODEL, max_tokens=16384)
    with patch.object(ApiSummarizer, "_post_once", post), pytest.raises(SummarizerTruncatedError):
        await summarizer._complete("system", "prompt")
    assert post.await_count == 1
