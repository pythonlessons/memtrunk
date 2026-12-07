"""The summarizer call log: ids and numbers only, and nothing recorded unless a collector is open."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
import respx

from memtrunk_memory.ingestion import summarizer
from memtrunk_memory.shared import llm_call_log

BASE = "https://synthetic.example.test"
MODEL = "claude-opus-4-6"
SECRET_TEXT = "private words of a reply"


def _reply(stop: str = "end_turn") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "content": [{"type": "text", "text": SECRET_TEXT}],
            "stop_reason": stop,
            "usage": {"input_tokens": 11, "output_tokens": 7, "cache_read_input_tokens": 2},
        },
    )


def _candidate() -> summarizer.ApiSummarizer:
    return summarizer.ApiSummarizer(base_url=BASE, api_key="k", model=MODEL)


async def _post(candidate: summarizer.ApiSummarizer, **options: int) -> tuple[str, bool]:
    async with httpx.AsyncClient() as client:
        return await candidate._post_once(
            client, BASE, "k", MODEL, "system words", "prompt words", 16, **options
        )


async def test_a_call_is_recorded_with_numbers_and_no_text() -> None:
    with respx.mock() as wire, llm_call_log.collect_calls() as calls:
        wire.post(f"{BASE}/v1/messages").mock(return_value=_reply())
        assert await _post(_candidate()) == (SECRET_TEXT, False)
    (call,) = calls
    assert (call.role, call.prompt_tokens, call.completion_tokens) == ("consolidation", 13, 7)
    assert (call.attempts, call.truncated, call.ok) == (1, False, True)
    assert call.ms >= 0.0
    assert set(call.as_row()) == {
        "role",
        "ms",
        "prompt_tokens",
        "completion_tokens",
        "attempts",
        "truncated",
        "ok",
    }
    assert SECRET_TEXT not in repr(call.as_row())


async def test_a_failed_call_is_recorded_as_not_ok() -> None:
    with respx.mock() as wire, llm_call_log.collect_calls() as calls:
        wire.post(f"{BASE}/v1/messages").mock(return_value=httpx.Response(500))
        with pytest.raises(summarizer.SummarizerTransientError):
            await _post(_candidate())
    (call,) = calls
    assert (call.ok, call.prompt_tokens, call.completion_tokens) == (False, 0, 0)


async def test_a_truncated_reply_and_its_retry_count_as_two_attempts() -> None:
    replies = [_reply("max_tokens"), _reply()]
    with respx.mock() as wire, llm_call_log.collect_calls() as calls:
        wire.post(f"{BASE}/v1/messages").mock(side_effect=replies)
        async with httpx.AsyncClient():
            assert await _candidate()._complete("system words", "prompt words") == SECRET_TEXT
    assert [(c.attempts, c.truncated) for c in calls] == [(1, True), (2, False)]


async def test_the_role_follows_the_entry_point() -> None:
    with respx.mock() as wire, llm_call_log.collect_calls() as calls:
        wire.post(f"{BASE}/v1/messages").mock(return_value=_reply())
        candidate = _candidate()
        await candidate.complete_adjudication("system words", "prompt words", max_tokens=16)
        await candidate.extract_facts(["one summary"])
        with llm_call_log.role("synthesis"):
            await candidate.extract_procedures(["one summary"])
    assert [c.role for c in calls] == ["adjudicator", "consolidation", "synthesis"]


async def test_summarize_session_records_the_synthesis_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    async def fake_digest(self: object, turns: object, **kwargs: object) -> dict[str, str]:
        seen.append(llm_call_log.current_role())
        return {"title": "", "summary": "text"}

    monkeypatch.setattr(summarizer.ApiSummarizer, "digest_session", fake_digest)
    await _candidate().summarize_session([])
    assert seen == ["synthesis"]
    assert llm_call_log.current_role() == "consolidation"


async def test_nothing_is_recorded_and_no_clock_runs_without_a_collector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse() -> float:
        raise AssertionError("the clock ran with no collector open")

    monkeypatch.setattr(llm_call_log, "time", SimpleNamespace(perf_counter=refuse))
    with respx.mock() as wire:
        wire.post(f"{BASE}/v1/messages").mock(return_value=_reply())
        assert await _post(_candidate()) == (SECRET_TEXT, False)
    assert llm_call_log.begin(1) is None


def test_a_nested_collector_shares_the_outer_list() -> None:
    with llm_call_log.collect_calls() as outer, llm_call_log.collect_calls() as inner:
        assert inner is outer
    with llm_call_log.collect_calls() as fresh:
        assert fresh == [] and fresh is not outer


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"usage": {"input_tokens": 3, "output_tokens": 4}}, (3, 4)),
        ({"usage": {"prompt_tokens": 5, "completion_tokens": 6}}, (5, 6)),
        ({"usage": {"input_tokens": "x", "output_tokens": None}}, (0, 0)),
        ({"usage": []}, (0, 0)),
        ({}, (0, 0)),
        (None, (0, 0)),
    ],
)
def test_the_token_counts_ignore_a_shapeless_body(body: object, expected: tuple[int, int]) -> None:
    assert llm_call_log.usage_tokens(body) == expected
