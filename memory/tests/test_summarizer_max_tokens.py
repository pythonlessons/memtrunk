"""The digest reply-size floor reaches `_complete`, and a floor at the retry ceiling skips the retry."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from memtrunk_memory.ingestion import summarizer
from memtrunk_memory.ingestion.summarizer import (
    ApiSummarizer,
    ExtractiveSummarizer,
    FakeSummarizer,
    SummarizerTruncatedError,
)

TURNS = [{"role": "user", "content": "We chose Postgres for the ledger."}]


def _api() -> ApiSummarizer:
    return ApiSummarizer(base_url=None, api_key="k", model="m", guard_base_url=False)


@pytest.fixture
def recorded_complete():
    """Replace `_complete` with a recorder and return the keyword arguments of each call."""
    calls: list[dict[str, Any]] = []

    async def _complete(_self, _system, _prompt, **kwargs):
        calls.append(kwargs)
        return "<digest></digest>"

    with (
        patch.object(ApiSummarizer, "_complete", _complete),
        patch.object(summarizer, "parse_digest_xml", return_value={"title": "t"}),
        patch.object(summarizer, "_digest_is_valid", return_value=True),
    ):
        yield calls


async def test_a_floor_reaches_the_single_digest_call(recorded_complete):
    await _api().digest_session(TURNS, max_tokens=9000)
    assert recorded_complete == [{"max_tokens": 9000}]


async def test_no_floor_leaves_the_call_without_the_keyword(recorded_complete):
    await _api().digest_session(TURNS)
    assert recorded_complete == [{}]


async def test_the_stricter_retry_keeps_the_floor():
    calls: list[dict[str, Any]] = []
    valid = iter([False, True])

    async def _complete(_self, _system, _prompt, **kwargs):
        calls.append(kwargs)
        return "<digest></digest>"

    with (
        patch.object(ApiSummarizer, "_complete", _complete),
        patch.object(summarizer, "parse_digest_xml", return_value={"title": "t"}),
        patch.object(summarizer, "_digest_is_valid", side_effect=lambda _d: next(valid)),
    ):
        await _api().digest_session(TURNS, max_tokens=9000)
    assert calls == [{"max_tokens": 9000}, {"max_tokens": 9000}]


async def test_every_chunk_of_a_large_session_keeps_the_floor(recorded_complete):
    chunks = [[TURNS[0]], [TURNS[0]], [TURNS[0]]]
    with patch.object(summarizer, "pack_digest_chunks", return_value=chunks):
        await _api().digest_session(TURNS, max_tokens=9000)
    assert recorded_complete == [{"max_tokens": 9000}] * 3


@pytest.mark.parametrize("provider", [ExtractiveSummarizer, FakeSummarizer])
async def test_the_other_providers_accept_the_floor_and_ignore_it(provider):
    assert await provider().digest_session(
        TURNS, max_tokens=9000
    ) == await provider().digest_session(TURNS)


def _complete_with(post_once: AsyncMock):
    return (
        patch.object(ApiSummarizer, "_endpoint", return_value=("http://relay.test", "k")),
        patch.object(ApiSummarizer, "_post_once", post_once),
        patch.object(summarizer, "get_http_client", return_value=object()),
    )


async def test_a_truncated_reply_is_retried_once_below_the_retry_ceiling():
    post_once = AsyncMock(side_effect=[("cut", True), ("whole", False)])
    endpoint, post, client = _complete_with(post_once)
    with endpoint, post, client:
        text = await _api()._complete("system", "prompt", max_tokens=4096)
    assert text == "whole"
    assert [call.args[6] for call in post_once.await_args_list] == [4096, 8192]


async def test_a_floor_at_the_retry_ceiling_skips_the_retry():
    post_once = AsyncMock(return_value=("cut", True))
    endpoint, post, client = _complete_with(post_once)
    with endpoint, post, client:
        with pytest.raises(SummarizerTruncatedError, match="truncated"):
            await _api()._complete(
                "system", "prompt", max_tokens=summarizer._TRUNCATION_RETRY_MAX_TOKENS
            )
    assert post_once.await_count == 1
