"""The QA runner against a current Claude model on the messages protocol.

Such a model refuses ``temperature``, thinks by default and counts the thinking tokens against
``max_tokens``. These tests cover the sampling setting, the request extras, a reply with a thinking
block, a reply with no answer text, the output limits, the preflight checks and the estimate. The
client tests use ``httpx.MockTransport``. The run tests use the local stub server of the suite.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _qa_cost,
    _qa_judge,
    _qa_llm,
    _qa_preflight,
    _qa_store,
    locomo_bench,
    longmemeval_bench,
    qa_bench,
)
from tests.qa_stub import AnthropicStub, reset_process_state  # noqa: E402

KEY = "sk-test-FAKE-0123456789abcdef"
READER, JUDGE = "stub-reader", "stub-judge"
BASE_ENV = {
    "MEMTRUNK_QA_BASE_URL": "https://a.test/v1",
    "MEMTRUNK_QA_API_KEY": KEY,
    "MEMTRUNK_QA_READER_MODEL": "r",
    "MEMTRUNK_QA_JUDGE_MODEL": "j",
}
THINKING_OFF = {"thinking": {"type": "disabled"}}


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setattr(consolidation, "limiter_for", lambda rpm: RateLimiter())
    yield
    os.environ.clear()
    os.environ.update(saved)
    reset_process_state()


@contextlib.contextmanager
def _endpoint(monkeypatch: pytest.MonkeyPatch, **options: Any) -> Iterator[AnthropicStub]:
    with AnthropicStub(known_key=KEY, **options) as stub:
        for name, value in {
            "MEMTRUNK_QA_BASE_URL": stub.url,
            "MEMTRUNK_QA_API_KEY": KEY,
            "MEMTRUNK_QA_READER_MODEL": READER,
            "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
            "MEMTRUNK_QA_PROTOCOL": "anthropic",
        }.items():
            monkeypatch.setenv(name, value)
        yield stub


async def _no_sleep(_seconds: float) -> None:
    return None


FAST: dict[str, Any] = {"sleep": _no_sleep}


async def _qa(*argv: str, **options: Any) -> int:
    reset_process_state()
    reset_settings_caches()
    reset_memory_engine_for_testing()
    return await qa_bench.amain(list(argv), **options)


def _dataset(tmp_path: Path, benchmark: str = "locomo") -> Path:
    data = (
        longmemeval_bench._SMOKE_QUESTIONS
        if benchmark == "longmemeval"
        else locomo_bench._SMOKE_SAMPLES
    )
    path = tmp_path / f"{benchmark}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run(out: Path, dataset: Path, *extra: str) -> list[str]:
    benchmark = "longmemeval" if dataset.name.startswith("longmemeval") else "locomo"
    base = ["--benchmark", benchmark, "--dataset", str(dataset), "--out", str(out), "--yes"]
    return [*base, "--rpm", "100000", *extra]


def _preflight(out: Path, *extra: str) -> list[str]:
    return ["--preflight", "--out", str(out), "--rpm", "100000", *extra]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(out: Path, stage: str) -> dict[str, Any]:
    return _qa_store.load_rows(out / f"{stage}.jsonl")


def _thinking(kinds: dict[str, int]) -> Callable[[str], int]:
    return lambda kind: kinds.get(kind, 0)


def _starving(kind: str, calls: int) -> Callable[[str], int]:
    """Thinking of 47 tokens for the first *calls* requests of *kind*, and none after that."""
    seen = itertools.count()
    return lambda name: 47 if name == kind and next(seen) < calls else 0


def _settings(**env: str) -> _qa_llm.QaSettings:
    return _qa_llm.load_settings({**BASE_ENV, **env})


# ─── the sampling setting ───────────────────────────────────────────────────


def _messages(
    content: list[dict[str, Any]], stop: str = "end_turn", **usage: Any
) -> dict[str, Any]:
    return {
        "model": "m",
        "content": content,
        "stop_reason": stop,
        "usage": {"input_tokens": 10, "output_tokens": 5, **usage},
    }


def _client(
    endpoint: _qa_llm.Endpoint, handler: Callable[[httpx.Request], httpx.Response], **options: Any
) -> _qa_llm.ChatClient:
    return _qa_llm.ChatClient(
        endpoint, transport=httpx.MockTransport(handler), sleep=_no_sleep, **options
    )


async def _body_of(endpoint: _qa_llm.Endpoint) -> dict[str, Any]:
    seen: list[dict[str, Any]] = []
    anthropic = endpoint.protocol == "anthropic"

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        reply = (
            _messages([{"type": "text", "text": "ok"}])
            if anthropic
            else {"choices": [{"message": {"content": "ok"}}]}
        ) | {"model": endpoint.model}
        return httpx.Response(200, json=reply)

    async with _client(endpoint, handler) as client:
        await client.complete("hello", max_tokens=9)
    return seen[0]


@pytest.mark.parametrize(
    ("protocol", "env", "sent"),
    [
        ("anthropic", {}, None),
        ("openai", {}, 0.0),
        ("anthropic", {"MEMTRUNK_QA_TEMPERATURE": "0.7"}, 0.7),
        ("anthropic", {"MEMTRUNK_QA_TEMPERATURE": "0"}, 0.0),
        ("openai", {"MEMTRUNK_QA_TEMPERATURE": "0.3"}, 0.3),
        ("openai", {"MEMTRUNK_QA_TEMPERATURE": "none"}, None),
        ("openai", {"MEMTRUNK_QA_TEMPERATURE": "NONE"}, None),
        ("openai", {"MEMTRUNK_QA_TEMPERATURE": " "}, 0.0),
    ],
)
async def test_the_default_sends_no_temperature_on_messages_and_the_setting_changes_it(
    protocol: str, env: dict[str, str], sent: float | None
) -> None:
    settings = _settings(MEMTRUNK_QA_PROTOCOL=protocol, **env)
    body = await _body_of(settings.reader)
    assert body.get("temperature") == sent
    assert ("temperature" in body) is (sent is not None)
    assert settings.reader.sent_temperature() == ("not sent" if sent is None else sent)


@pytest.mark.parametrize("value", ["hot", "-1", "nan", "inf", "0,5"])
def test_a_bad_temperature_is_refused_and_names_its_variable(value: str) -> None:
    with pytest.raises(_qa_llm.ConfigError, match="MEMTRUNK_QA_TEMPERATURE must be a number"):
        _settings(MEMTRUNK_QA_TEMPERATURE=value)
    with pytest.raises(_qa_llm.ConfigError, match="MEMTRUNK_QA_JUDGE_TEMPERATURE must be"):
        _settings(MEMTRUNK_QA_JUDGE_TEMPERATURE=value)


def test_the_judge_temperature_falls_back_to_the_reader_setting_and_can_differ() -> None:
    inherited = _settings(MEMTRUNK_QA_PROTOCOL="anthropic", MEMTRUNK_QA_TEMPERATURE="0.5")
    assert (inherited.reader.temperature, inherited.judge.temperature) == (0.5, 0.5)
    apart = _settings(
        MEMTRUNK_QA_PROTOCOL="anthropic",
        MEMTRUNK_QA_TEMPERATURE="0.5",
        MEMTRUNK_QA_JUDGE_TEMPERATURE="none",
    )
    assert (apart.reader.temperature, apart.judge.temperature) == (0.5, None)
    only_judge = _settings(MEMTRUNK_QA_JUDGE_TEMPERATURE="0.2", MEMTRUNK_QA_PROTOCOL="anthropic")
    assert (only_judge.reader.temperature, only_judge.judge.temperature) == (None, 0.2)
    other_protocol = _settings(
        MEMTRUNK_QA_JUDGE_PROTOCOL="openai", MEMTRUNK_QA_PROTOCOL="anthropic"
    )
    assert (other_protocol.reader.temperature, other_protocol.judge.temperature) == (None, 0.0)


# ─── the request extras ─────────────────────────────────────────────────────


async def test_the_request_extras_merge_into_the_body_of_each_request() -> None:
    extra = {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}
    settings = _settings(
        MEMTRUNK_QA_PROTOCOL="anthropic", MEMTRUNK_QA_REQUEST_EXTRA=json.dumps(extra)
    )
    body = await _body_of(settings.reader)
    assert body == {
        "model": "r",
        "max_tokens": 9,
        "messages": [{"role": "user", "content": "hello"}],
        **extra,
    }


@pytest.mark.parametrize("name", ["model", "messages", "max_tokens", "stream", "system", "tools"])
def test_a_field_that_the_runner_owns_is_refused_in_the_extras(name: str) -> None:
    with pytest.raises(_qa_llm.ConfigError) as caught:
        _settings(MEMTRUNK_QA_REQUEST_EXTRA=json.dumps({name: 1, "thinking": {}}))
    message = str(caught.value)
    assert message.startswith("MEMTRUNK_QA_REQUEST_EXTRA must not set " + name)
    assert "the runner owns model, messages, max_tokens, stream, system, tools" in message
    with pytest.raises(_qa_llm.ConfigError, match="MEMTRUNK_QA_JUDGE_REQUEST_EXTRA must not set"):
        _settings(MEMTRUNK_QA_JUDGE_REQUEST_EXTRA=json.dumps({name: 1}))


def test_a_temperature_in_the_extras_is_refused_and_points_to_its_setting() -> None:
    with pytest.raises(_qa_llm.ConfigError, match="use MEMTRUNK_QA_TEMPERATURE"):
        _settings(MEMTRUNK_QA_REQUEST_EXTRA='{"temperature": 0.1}')


@pytest.mark.parametrize("raw", ["{", "[1]", '"thinking"', "3", "null"])
def test_extras_that_are_not_a_json_object_are_refused(raw: str) -> None:
    with pytest.raises(_qa_llm.ConfigError, match="MEMTRUNK_QA_REQUEST_EXTRA"):
        _settings(MEMTRUNK_QA_REQUEST_EXTRA=raw)


def test_the_judge_inherits_the_extras_only_for_the_same_url_model_and_protocol() -> None:
    reader_extra = {"MEMTRUNK_QA_PROTOCOL": "anthropic", "MEMTRUNK_QA_REQUEST_EXTRA": '{"a": 1}'}
    same = _settings(**reader_extra, MEMTRUNK_QA_JUDGE_MODEL="r")
    assert same.judge.request_extra == {"a": 1}
    other_model = _settings(**reader_extra)
    assert other_model.judge.request_extra == {}
    other_url = _settings(
        **reader_extra,
        MEMTRUNK_QA_JUDGE_MODEL="r",
        MEMTRUNK_QA_JUDGE_BASE_URL="https://b.test/v1",
        MEMTRUNK_QA_JUDGE_API_KEY="b-key-123456",
    )
    assert other_url.judge.request_extra == {}
    other_protocol = _settings(
        **reader_extra, MEMTRUNK_QA_JUDGE_MODEL="r", MEMTRUNK_QA_JUDGE_PROTOCOL="openai"
    )
    assert other_protocol.judge.request_extra == {}
    own = _settings(
        **reader_extra, MEMTRUNK_QA_JUDGE_MODEL="r", MEMTRUNK_QA_JUDGE_REQUEST_EXTRA='{"b": 2}'
    )
    assert (own.reader.request_extra, own.judge.request_extra) == ({"a": 1}, {"b": 2})
    emptied = _settings(
        **reader_extra, MEMTRUNK_QA_JUDGE_MODEL="r", MEMTRUNK_QA_JUDGE_REQUEST_EXTRA="{}"
    )
    assert emptied.judge.request_extra == {}


# ─── a reply with thinking ──────────────────────────────────────────────────

THINKING = {"type": "thinking", "thinking": "hm", "signature": "s"}
ANSWER = {"type": "text", "text": "the answer"}


def _endpoint_of(protocol: str = "anthropic") -> _qa_llm.Endpoint:
    return _qa_llm.Endpoint("https://a.test/v1", "m", KEY, protocol)


async def _complete(
    reply: dict[str, Any], protocol: str = "anthropic", **options: Any
) -> _qa_llm.Reply:
    async with _client(
        _endpoint_of(protocol), lambda _r: httpx.Response(200, json=reply), **options
    ) as client:
        return await client.complete("p", max_tokens=40)


async def test_a_reply_with_a_thinking_block_and_a_text_block_gives_the_text() -> None:
    reply = await _complete(
        _messages(
            [THINKING, ANSWER, {"type": "text", "text": " more"}],
            output_tokens_details={"thinking_tokens": 3},
        )
    )
    assert (reply.text, reply.truncated, reply.thinking_tokens) == ("the answer more", False, 3)
    assert (reply.prompt_tokens, reply.completion_tokens, reply.discarded_tokens) == (10, 5, 0)


async def test_a_reply_that_does_not_report_thinking_tokens_leaves_them_unset() -> None:
    assert (await _complete(_messages([ANSWER]))).thinking_tokens is None
    odd = _messages([ANSWER], output_tokens_details={"thinking_tokens": "many"})
    assert (await _complete(odd)).thinking_tokens is None


async def test_a_reply_with_only_thinking_and_max_tokens_is_an_error_with_both_remedies() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            200, json=_messages([THINKING], "max_tokens", output_tokens=40, input_tokens=7)
        )

    async with _client(_endpoint_of(), handler, max_retries=2) as client:
        with pytest.raises(_qa_llm.EmptyReply) as caught:
            await client.complete("p", max_tokens=40)
    message = str(caught.value)
    assert "output limit of 40 tokens was reached before any answer text" in message
    assert "Raise the limit" in message and "MEMTRUNK_QA_JUDGE_MAX_TOKENS" in message
    assert "turn thinking off" in message and '{"thinking": {"type": "disabled"}}' in message
    assert message.startswith("3 attempts returned no answer text: ")
    assert len(calls) == 3 and caught.value.tokens == 3 * 47


async def test_an_empty_reply_is_retried_and_a_later_answer_reports_the_wasted_tokens() -> None:
    replies = iter(
        [
            _messages([THINKING], "max_tokens", output_tokens=40),
            _messages([ANSWER], output_tokens=9),
        ]
    )
    async with _client(
        _endpoint_of(), lambda _r: httpx.Response(200, json=next(replies))
    ) as client:
        reply = await client.complete("p", max_tokens=40)
    assert reply.text == "the answer" and reply.discarded_tokens == 50
    assert (reply.prompt_tokens, reply.completion_tokens) == (10, 9)


@pytest.mark.parametrize("content", [[], [{"type": "text", "text": "  "}], [THINKING]])
async def test_a_reply_with_no_text_and_another_stop_reason_is_an_error_of_its_own(
    content: list[dict[str, Any]],
) -> None:
    with pytest.raises(_qa_llm.EmptyReply, match=r"no answer text \(stop reason refusal\)"):
        await _complete(_messages(content, "refusal"), max_retries=0)


async def test_a_reply_with_text_and_max_tokens_is_kept_and_flagged() -> None:
    reply = await _complete(_messages([THINKING, ANSWER], "max_tokens"))
    assert reply.text == "the answer" and reply.truncated is True


@pytest.mark.parametrize(
    ("finish", "text", "outcome"),
    [("length", "cut", "flagged"), ("stop", "whole", "kept"), ("length", "", "error")],
)
async def test_an_openai_reply_cut_at_the_limit_is_flagged_and_an_empty_one_is_an_error(
    finish: str, text: str, outcome: str
) -> None:
    body = {"model": "m", "choices": [{"message": {"content": text}, "finish_reason": finish}]}
    if outcome == "error":
        with pytest.raises(_qa_llm.EmptyReply, match="output limit of 40 tokens"):
            await _complete(body, "openai", max_retries=0)
        return
    reply = await _complete(body, "openai")
    assert (reply.text, reply.truncated) == (text, outcome == "flagged")


async def test_empty_replies_in_a_row_stop_the_dispatch_with_the_remedies() -> None:
    reply = _messages([THINKING], "max_tokens", output_tokens=40)
    async with _client(
        _endpoint_of(), lambda _r: httpx.Response(200, json=reply), max_consecutive_failures=3
    ) as client:
        with pytest.raises(
            _qa_llm.EndpointUnavailable, match="3 attempts failed in a row"
        ) as caught:
            await client.complete("p", max_tokens=40)
    assert "Raise the limit" in str(caught.value)


# ─── the output limits ──────────────────────────────────────────────────────


def test_the_output_limits_default_to_1024_and_a_setting_changes_each() -> None:
    assert _qa_llm.output_limits({}) == (1024, 1024)
    env = {"MEMTRUNK_QA_READER_MAX_TOKENS": "300", "MEMTRUNK_QA_JUDGE_MAX_TOKENS": "2048"}
    assert _qa_llm.output_limits(env) == (300, 2048)
    for bad in ("0", "-5", "many", "1.5", "١٢"):
        with pytest.raises(_qa_llm.ConfigError, match="MEMTRUNK_QA_READER_MAX_TOKENS must be"):
            _qa_llm.output_limits({"MEMTRUNK_QA_READER_MAX_TOKENS": bad})


# ─── a run against a model that refuses temperature and thinks ───────────────


async def test_a_run_completes_against_a_model_that_refuses_temperature_and_thinks(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    with _endpoint(
        monkeypatch, reject_sampling=True, thinking=_thinking({"reader": 47, "judge": 20})
    ) as stub:
        assert await _qa(*_run(out, _dataset(tmp_path)), client_options=FAST) == 0
    assert stub.counts["reader"] == stub.counts["judge"] == 8
    assert (out / "DONE").exists()
    summary = _json(out / "summary.json")
    assert summary["complete"] is True and summary["errors"] == {"read": 0, "judge": 0}
    assert summary["usage"]["reader"]["thinking_tokens"] == 8 * 47
    assert summary["usage"]["judge"]["thinking_tokens"] == 8 * 20
    assert summary["usage"]["reader"]["truncated"] == summary["usage"]["judge"]["truncated"] == 0
    assert {r["thinking_tokens"] for r in _rows(out, "read").values()} == {47}
    assert {r["truncated"] for r in _rows(out, "judge").values()} == {False}
    assert all(r["answer"] for r in _rows(out, "read").values())


async def test_the_temperature_setting_reaches_the_endpoint(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_TEMPERATURE", "0")
    with _endpoint(monkeypatch, reject_sampling=True):
        assert await _qa(*_run(tmp_path / "run", _dataset(tmp_path)), client_options=FAST) == 1
    assert "`temperature` is deprecated for this model" in capsys.readouterr().err


async def test_the_manifest_states_for_each_role_the_protocol_sampling_extras_and_limit(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "300")
    monkeypatch.setenv("MEMTRUNK_QA_REQUEST_EXTRA", json.dumps(THINKING_OFF))
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_REQUEST_EXTRA", '{"output_config": {"effort": "low"}}')
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_TEMPERATURE", "0.25")
    with _endpoint(monkeypatch):
        argv = _run(out, _dataset(tmp_path), "--reader-max-tokens", "512", "--stages", "ingest")
        assert await _qa(*argv, client_options=FAST) == 0
    manifest = _json(out / "manifest.json")
    assert manifest["schema"] == qa_bench.MANIFEST_SCHEMA
    assert {k: manifest["reader"][k] for k in ("protocol", "temperature", "request_extra")} == {
        "protocol": "anthropic",
        "temperature": "not sent",
        "request_extra": THINKING_OFF,
    }
    assert manifest["reader"]["max_tokens"] == 512
    assert {k: manifest["judge"][k] for k in ("protocol", "temperature", "request_extra")} == {
        "protocol": "anthropic",
        "temperature": 0.25,
        "request_extra": {"output_config": {"effort": "low"}},
    }
    assert manifest["judge"]["max_tokens"] == 300


async def test_the_default_manifest_states_not_sent_empty_extras_and_the_default_limits(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    with _endpoint(monkeypatch):
        assert (
            await _qa(*_run(out, _dataset(tmp_path), "--stages", "ingest"), client_options=FAST)
            == 0
        )
    manifest = _json(out / "manifest.json")
    for role in ("reader", "judge"):
        assert manifest[role]["temperature"] == "not sent"
        assert manifest[role]["request_extra"] == {}
        assert manifest[role]["max_tokens"] == 1024


@pytest.mark.parametrize(
    ("name", "value", "differs"),
    [
        ("MEMTRUNK_QA_TEMPERATURE", "0.4", "'judge.temperature'"),
        ("MEMTRUNK_QA_JUDGE_TEMPERATURE", "0", "'judge.temperature'"),
        (
            "MEMTRUNK_QA_REQUEST_EXTRA",
            '{"output_config": {"effort": "low"}}',
            "'reader.request_extra'",
        ),
        ("MEMTRUNK_QA_JUDGE_REQUEST_EXTRA", '{"top_k": 5}', "'judge.request_extra'"),
        ("MEMTRUNK_QA_READER_MAX_TOKENS", "2000", "'reader.max_tokens'"),
        ("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "2000", "'judge.max_tokens'"),
    ],
)
async def test_resume_refuses_a_changed_sampling_value_request_extra_or_limit(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    value: str,
    differs: str,
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    with _endpoint(monkeypatch):
        assert await _qa(*_run(out, dataset, "--stages", "ingest"), client_options=FAST) == 0
        capsys.readouterr()
        monkeypatch.setenv(name, value)
        assert await _qa(*_run(out, dataset, "--resume"), client_options=FAST) == 1
        assert f"the setting {differs} differs from the stored run" in capsys.readouterr().err
        monkeypatch.delenv(name)
        assert await _qa(*_run(out, dataset, "--resume"), client_options=FAST) == 0


async def test_resume_refuses_a_changed_reader_limit_option(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    with _endpoint(monkeypatch):
        argv = _run(out, dataset, "--stages", "ingest")
        assert await _qa(*argv, "--reader-max-tokens", "900", client_options=FAST) == 0
        capsys.readouterr()
        assert await _qa(*_run(out, dataset, "--resume"), client_options=FAST) == 1
    assert "'reader.max_tokens' differs" in capsys.readouterr().err


# ─── a reply with no answer text in a run ────────────────────────────────────


async def test_a_judge_limit_that_thinking_starves_stops_the_run_and_records_no_verdict(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "40")
    with _endpoint(monkeypatch, thinking=_thinking({"judge": 47})) as stub:
        assert await _qa(*_run(out, _dataset(tmp_path)), client_options=FAST) == 1
    error = capsys.readouterr().err
    assert "8 attempts failed in a row" in error
    assert "output limit of 40 tokens was reached before any answer text" in error
    assert "MEMTRUNK_QA_JUDGE_MAX_TOKENS" in error and '"thinking": {"type": "disabled"}' in error
    assert stub.counts["reader"] == 8 and stub.counts["judge"] >= 8
    assert not (out / "judge.jsonl").exists() or not _rows(out, "judge")
    assert not (out / "DONE").exists() and not (out / "summary.json").exists()


async def test_the_remedy_of_the_message_works_when_thinking_is_turned_off_in_the_extras(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "40")
    monkeypatch.setenv("MEMTRUNK_QA_REQUEST_EXTRA", json.dumps(THINKING_OFF))
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_REQUEST_EXTRA", json.dumps(THINKING_OFF))
    with _endpoint(monkeypatch, thinking=_thinking({"judge": 47, "reader": 47})):
        assert await _qa(*_run(out, _dataset(tmp_path)), client_options=FAST) == 0
    assert _json(out / "summary.json")["usage"]["judge"]["thinking_tokens"] == 0


async def test_one_question_with_no_answer_text_becomes_an_error_record_and_a_resume_retries_it(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "40")
    with _endpoint(monkeypatch, thinking=_starving("judge", 6)) as stub:
        argv = _run(out, dataset, "--concurrency", "1")
        assert await _qa(*argv, client_options=FAST) == 1
        captured = capsys.readouterr()
        assert stub.counts["judge"] == 6 + 7
        failed = list(_rows(out, "errors").values())
        assert [(r["stage"], r["tokens"] > 0) for r in failed] == [("judge", True)]
        assert len(_rows(out, "judge")) == 7 and len(_rows(out, "read")) == 8
        assert not (out / "DONE").exists()
        summary = _json(out / "summary.json")
        assert summary["complete"] is False and summary["errors"] == {"read": 0, "judge": 1}
        assert summary["overall"]["questions"] == 7
        assert summary["usage"]["judge"]["discarded_tokens"] >= 6 * 40
        assert "incomplete: 1 of 8 questions" in summary["note"]
        assert "no answer text and is recorded as an error" in captured.err
        assert "incomplete: 1 of 8 questions" in captured.out
        assert (
            await _qa(*_run(out, dataset, "--resume", "--concurrency", "1"), client_options=FAST)
            == 0
        )
    assert (out / "DONE").exists()
    done = _json(out / "summary.json")
    assert done["complete"] is True and done["overall"]["questions"] == 8
    assert len(_rows(out, "errors")) == 1 and len(_rows(out, "judge")) == 8


async def test_a_question_that_got_no_answer_text_from_the_reader_is_not_judged(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_READER_MAX_TOKENS", "40")
    with _endpoint(monkeypatch, thinking=_starving("reader", 6)) as stub:
        assert (
            await _qa(*_run(out, _dataset(tmp_path), "--concurrency", "1"), client_options=FAST)
            == 1
        )
    assert stub.counts["judge"] == 7
    assert len(_rows(out, "read")) == 7 and len(_rows(out, "judge")) == 7
    assert [r["stage"] for r in _rows(out, "errors").values()] == ["read"]
    summary = _json(out / "summary.json")
    assert summary["errors"] == {"read": 1, "judge": 0} and summary["complete"] is False
    assert not (out / "DONE").exists()


async def test_an_answer_cut_at_the_limit_is_kept_flagged_and_counted(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_READER_MAX_TOKENS", "48")
    with _endpoint(monkeypatch, thinking=_thinking({"reader": 47})):
        assert await _qa(*_run(out, _dataset(tmp_path)), client_options=FAST) == 0
    reads = _rows(out, "read").values()
    assert all(r["truncated"] and r["answer"] for r in reads) and len(reads) == 8
    summary = _json(out / "summary.json")
    assert summary["usage"]["reader"]["truncated"] == 8 and summary["complete"] is True
    assert summary["overall"]["truncated_answers"] == 8
    first_lines = capsys.readouterr().out.splitlines()[:3]
    assert any("reader answers cut at the output limit (kept, judged): 8" in r for r in first_lines)


async def test_the_tokens_of_empty_replies_count_in_the_spent_total_of_a_resume(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "40")
    with _endpoint(monkeypatch, thinking=_starving("judge", 6)):
        await _qa(*_run(out, _dataset(tmp_path), "--concurrency", "1"), client_options=FAST)
    row_tokens = sum(
        r["prompt_tokens"] + r["completion_tokens"] + r["discarded_tokens"]
        for stage in ("read", "judge")
        for r in _rows(out, stage).values()
    )
    lost = sum(r["tokens"] for r in _rows(out, "errors").values())
    with _qa_store.RunDir(out) as run:
        assert lost > 0 and qa_bench._spent(run) == row_tokens + lost


# ─── the preflight ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("variable", "fix"),
    [
        ("MEMTRUNK_QA_TEMPERATURE", "set MEMTRUNK_QA_TEMPERATURE=none"),
        ("MEMTRUNK_QA_JUDGE_TEMPERATURE", "set MEMTRUNK_QA_JUDGE_TEMPERATURE=none"),
    ],
)
async def test_the_preflight_stops_on_a_refused_temperature_and_names_the_setting(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    variable: str,
    fix: str,
) -> None:
    monkeypatch.setenv(variable, "0")
    role = "judge" if "JUDGE" in variable else "reader"
    with _endpoint(monkeypatch, reject_sampling=True):
        assert await _qa(*_preflight(tmp_path / "run"), client_options=FAST) == 1
    line = next(
        row for row in capsys.readouterr().out.splitlines() if row.strip().startswith("STOP ")
    )
    assert f"request fields ({role})" in line
    assert "refuses the field temperature" in line and "temperature 0" in line and fix in line
    assert "to send no temperature" in line


async def test_the_preflight_stops_on_a_refused_extra_field_and_names_the_variable(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_REQUEST_EXTRA", '{"top_p": 0.5}')
    with _endpoint(monkeypatch, reject_sampling=True):
        assert await _qa(*_preflight(tmp_path / "run"), client_options=FAST) == 1
    line = next(
        row for row in capsys.readouterr().out.splitlines() if row.strip().startswith("STOP ")
    )
    assert (
        "refuses the field top_p" in line and "remove top_p from MEMTRUNK_QA_REQUEST_EXTRA" in line
    )


async def test_the_preflight_passes_with_the_default_fields_on_a_model_that_refuses_temperature(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _endpoint(monkeypatch, reject_sampling=True):
        assert await _qa(*_preflight(tmp_path / "run"), client_options=FAST) == 0
    out = capsys.readouterr().out
    assert "PASS  request fields (reader)" in out and "PASS  request fields (judge)" in out
    assert "temperature not sent, request extras {}" in out


async def test_the_preflight_stops_when_thinking_uses_up_the_judge_limit(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "40")
    with _endpoint(monkeypatch, thinking=_thinking({"reasoning": 47})) as stub:
        assert await _qa(*_preflight(tmp_path / "run"), client_options=FAST) == 1
    out = capsys.readouterr().out
    assert "PASS  thinking limit (reader)" in out
    line = next(row for row in out.splitlines() if row.strip().startswith("STOP "))
    assert "thinking limit (judge)" in line
    assert "output limit of 40 tokens was reached before any answer text" in line
    assert "Raise the limit" in line and "turn thinking off" in line
    assert stub.counts["reasoning"] == 1 + 6


async def test_the_second_remedy_of_the_thinking_stop_line_makes_the_preflight_pass(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "40")
    monkeypatch.setenv("MEMTRUNK_QA_REQUEST_EXTRA", json.dumps(THINKING_OFF))
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_REQUEST_EXTRA", json.dumps(THINKING_OFF))
    with _endpoint(monkeypatch, thinking=_thinking({"reasoning": 47})) as stub:
        assert await _qa(*_preflight(tmp_path / "run"), client_options=FAST) == 0
    assert stub.counts["reasoning"] == 2


async def test_the_preflight_writes_the_measured_ratio_overhead_and_thinking_share(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    with _endpoint(
        monkeypatch,
        extra_input_tokens=lambda kind, prompt: 35,
        thinking=_thinking({"reasoning": 47}),
    ):
        assert await _qa(*_preflight(out), client_options=FAST) == 0
    shown = capsys.readouterr().out
    assert "PASS  measured ratio (reader)" in shown and "characters for each prompt token" in shown
    measured = _json(out / "preflight.json")["measured"]
    assert measured["reader"]["chars_per_token"] == pytest.approx(4.0, abs=0.15)
    assert measured["reader"]["overhead_tokens"] == pytest.approx(35, abs=3)
    assert 0.5 < measured["reader"]["thinking_share"] < 1
    assert set(measured["judge"]) == {"thinking_share"}
    assert measured["judge"]["thinking_share"] > 0.4


async def test_the_json_preflight_report_carries_the_measurements(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(tmp_path / "run", "--json"), client_options=FAST) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["measured"]["reader"]["thinking_share"] == 0.0
    assert "chars_per_token" in report["measured"]["reader"]


async def test_a_preflight_for_other_request_fields_does_not_satisfy_require_preflight(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(out), client_options=FAST) == 0
        capsys.readouterr()
        assert await _qa(*_run(out, dataset, "--require-preflight", "--stages", "ingest")) == 0
        monkeypatch.setenv("MEMTRUNK_QA_REQUEST_EXTRA", json.dumps(THINKING_OFF))
        assert await _qa(*_run(out, dataset, "--require-preflight", "--resume")) == 1
    assert "request fields or output limits differ from the preflight" in capsys.readouterr().err


def _chat_with(reply: dict[str, Any]) -> _qa_llm.ChatClient:
    return _client(_endpoint_of(), lambda _r: httpx.Response(200, json=reply), max_retries=0)


async def test_a_call_like_a_summarizer_call_that_returns_only_thinking_is_a_stop_line() -> None:
    async with _chat_with(_messages([THINKING], "max_tokens", output_tokens=4096)) as probe:
        check = await _qa_preflight.check_summarizer_key(probe, "abc")
    assert check.passed is False and check.name == "summarizer reply"
    assert "output limit of 4096 tokens" in check.detail
    assert "no thinking setting" in check.detail and "turn thinking off" in check.detail
    assert "MEMTRUNK_QA_READER_MAX_TOKENS" not in check.detail
    assert "MEMTRUNK_QA_JUDGE_MAX_TOKENS" not in check.detail
    async with _chat_with(_messages([THINKING, ANSWER])) as probe:
        assert (await _qa_preflight.check_summarizer_key(probe, "abc")).passed is True


async def test_the_consolidation_stop_line_names_a_thinking_only_digest_as_a_possible_cause(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _endpoint(monkeypatch, thinking=_thinking({"digest": 20_000})):
        assert await _qa(*_preflight(tmp_path / "run", "--consolidate"), client_options=FAST) == 1
    line = next(
        row
        for row in capsys.readouterr().out.splitlines()
        if row.strip().startswith("STOP  consolidation")
    )
    assert "only a thinking block for a digest request" in line
    assert "turn thinking off" in line and "MEMTRUNK_QA_READER_MAX_TOKENS" not in line


# ─── the estimate ───────────────────────────────────────────────────────────


async def _estimate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *extra: str
) -> dict[str, Any]:
    argv = ["--benchmark", "locomo", "--dataset", str(_dataset(tmp_path)), "--estimate", "--json"]
    assert await qa_bench.amain([*argv, *extra]) == 0
    return json.loads(capsys.readouterr().out)


def _read_input(report: dict[str, Any]) -> list[int]:
    return report["stages"]["read"]["input_tokens"]


async def test_the_chars_per_token_option_sets_the_ratio_and_the_text_says_it_is_assumed(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    default = await _estimate(tmp_path, capsys)
    set_by_user = await _estimate(tmp_path, capsys, "--chars-per-token", "2.8")
    assert default["chars_per_token"]["reader"] == default["chars_per_token"]["judge"] == 4.0
    assert default["chars_per_token"]["source"].startswith("an assumption: run --preflight")
    assert set_by_user["chars_per_token"]["reader"] == 2.8
    assert "that you set with --chars-per-token" in set_by_user["chars_per_token"]["source"]
    low, high = _read_input(default), _read_input(set_by_user)
    assert low[0] < high[0] and low[1] < high[1]
    argv = ["--benchmark", "locomo", "--dataset", str(_dataset(tmp_path)), "--estimate"]
    assert await qa_bench.amain([*argv, "--chars-per-token", "2.8"]) == 0
    text = capsys.readouterr().out
    assert (
        "tokens: 2.8 characters for each token, for every role (an assumption that you set" in text
    )


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--chars-per-token", "0"),
        ("--chars-per-token", "-1"),
        ("--chars-per-token", "nan"),
        ("--thinking-output-share", "1"),
        ("--thinking-output-share", "-0.1"),
        ("--call-overhead-tokens", "-3"),
        ("--long-prompt-tokens", "0"),
        ("--price-in-long", "judge=-1"),
    ],
)
def test_a_bad_ratio_share_overhead_size_or_price_is_refused(
    option: str, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        qa_bench._parser().parse_args([option, value])
    error = capsys.readouterr().err
    assert f"argument {option}:" in error and "unrecognized" not in error


def _measured_run(tmp_path: Path, *, passed: bool = True, **reader: float | None) -> Path:
    out = tmp_path / "measured"
    out.mkdir()
    measured = {"reader": reader, "judge": {"thinking_share": 0.2}}
    record = {"passed": passed, "measured": measured}
    (out / "preflight.json").write_text(json.dumps(record), encoding="utf-8")
    return out


async def test_a_passed_preflight_in_the_run_directory_gives_the_ratio_and_the_overhead(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _measured_run(tmp_path, chars_per_token=2.5, overhead_tokens=35.4, thinking_share=0.55)
    measured = await _estimate(tmp_path, capsys, "--out", str(out))
    options = await _estimate(
        tmp_path, capsys, "--chars-per-token", "2.5", "--call-overhead-tokens", "35"
    )
    assert measured["stages"] == options["stages"]
    assert measured["chars_per_token"]["reader"] == measured["chars_per_token"]["judge"] == 2.5
    assert "measured by the preflight in --out" in measured["chars_per_token"]["source"]
    assert measured["call_overhead_tokens"] == {"reader": 35, "judge": 35}
    hint = next(n for n in measured["notes"] if "thinking" in n)
    assert "55%" in hint and "--thinking-output-share 0.55" in hint
    assert any("call overhead: 35 input tokens" in n for n in measured["notes"])
    assert measured["thinking_output_share"] == {"reader": 0.0, "judge": 0.0}


async def test_an_option_wins_over_the_measured_values(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _measured_run(tmp_path, chars_per_token=2.5, overhead_tokens=35.0)
    report = await _estimate(
        tmp_path, capsys, "--out", str(out), "--chars-per-token", "3", "--call-overhead-tokens", "0"
    )
    assert (
        report["chars_per_token"]["reader"] == 3.0 and report["call_overhead_tokens"]["reader"] == 0
    )
    assert "you set" in report["chars_per_token"]["source"]


async def test_a_preflight_that_did_not_pass_is_not_used_and_the_estimate_says_so(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _measured_run(tmp_path, passed=False, chars_per_token=2.5)
    report = await _estimate(tmp_path, capsys, "--out", str(out))
    assert report["chars_per_token"]["reader"] == 4.0
    assert any("did not pass" in n for n in report["notes"])


def _sized(**options: Any) -> list[_qa_cost.StageEstimate]:
    questions = [_qa_cost.QuestionSize(40, 8, 0, 10, _qa_cost.Range(10, 50))] * 2
    return _qa_cost.estimate(
        ingest_calls=0,
        questions=questions,
        reader_template_chars=400,
        judge_template_chars=800,
        reader_max_tokens=100,
        judge_output=_qa_cost.Range(1, 10),
        **options,
    )


def test_a_call_overhead_adds_the_same_input_tokens_to_every_call() -> None:
    plain = {s.stage: s for s in _sized()}
    padded = {
        s.stage: s
        for s in _sized(
            basis=_qa_cost.Basis(
                _qa_cost.Sizing(call_overhead=35), _qa_cost.Sizing(call_overhead=7)
            )
        )
    }
    assert padded["read"].input == _qa_cost.Range(
        plain["read"].input.low + 70, plain["read"].input.high + 70
    )
    assert padded["judge"].input == _qa_cost.Range(
        plain["judge"].input.low + 14, plain["judge"].input.high + 14
    )
    assert padded["read"].output == plain["read"].output


def test_a_thinking_share_raises_the_output_up_to_the_output_limit() -> None:
    basis = _qa_cost.Basis(_qa_cost.Sizing(thinking_share=0.5), _qa_cost.Sizing(thinking_share=0.5))
    rows = {s.stage: s for s in _sized(basis=basis, judge_max_tokens=15)}
    assert rows["read"].output == _qa_cost.Range(2 * 4, 2 * 100)
    assert rows["judge"].output == _qa_cost.Range(2 * 2, 2 * 15)
    assert _qa_cost.Sizing(thinking_share=0.9).thinking(30, 100) == 100
    assert _qa_cost.Sizing().thinking(30, 100) == 30
    assert _qa_cost.Sizing(thinking_share=0.75).thinking(5) == 20


def test_calls_above_the_long_prompt_size_are_counted_for_each_end_of_the_range() -> None:
    plain = {s.stage: s for s in _sized()}["read"]
    assert plain.long_calls == _qa_cost.Range(0, 0)
    middle = (plain.input.low + plain.input.high) // 4
    rows = {s.stage: s for s in _sized(basis=_qa_cost.Basis(long_prompt_tokens=middle))}
    assert rows["read"].long_calls == _qa_cost.Range(0, 2)
    assert rows["read"].long_input == _qa_cost.Range(0, plain.input.high)
    assert rows["read"].long_output == _qa_cost.Range(0, plain.output.high)
    below = {s.stage: s for s in _sized(basis=_qa_cost.Basis(long_prompt_tokens=10))}["read"]
    assert below.long_calls == _qa_cost.Range(2, 2) and below.long_input == plain.input


def test_a_long_price_replaces_the_price_of_the_calls_above_the_size() -> None:
    basis = _qa_cost.Basis(long_prompt_tokens=10)
    row = {s.stage: s for s in _sized(basis=basis)}["read"]
    prices = {"reader": (1.0, 2.0)}
    flat = _qa_cost.stage_cost(row, prices)
    long = _qa_cost.stage_cost(row, prices, {"reader": (5.0, 10.0)})
    assert flat is not None and long is not None
    assert long[0] == pytest.approx(flat[0] * 5) and long[1] == pytest.approx(flat[1] * 5)
    only_input = _qa_cost.stage_cost(row, prices, {"reader": (5.0, None)})
    assert only_input is not None
    expected = (row.input.low * 5.0 + row.output.low * 2.0) / 1_000_000
    assert only_input[0] == pytest.approx(expected)
    assert _qa_cost.stage_cost(row, prices, {"judge": (5.0, 5.0)}) == flat


async def test_the_long_prompt_estimate_warns_when_no_long_price_is_set(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = ["--benchmark", "locomo", "--dataset", str(_dataset(tmp_path)), "--estimate"]
    prices = ["--price-in", "0.1", "--price-out", "0.5"]
    assert await qa_bench.amain([*dataset, *prices, "--long-prompt-tokens", "100"]) == 0
    text = capsys.readouterr().out
    assert "long prompts: calls estimated above 100 input tokens (low case to high case):" in text
    assert "read: " in text and "calls above 100 input tokens" in text
    assert "warning: a long price is missing for judge, reader (--price-in-long" in text
    assert await qa_bench.amain([*dataset, *prices, "--long-prompt-tokens", "100000"]) == 0
    text = capsys.readouterr().out
    assert (
        "no call is estimated above 100,000 input tokens" in text and "warning: no long" not in text
    )
    assert await qa_bench.amain([*dataset, *prices]) == 0
    assert "long prompts" not in capsys.readouterr().out


async def test_long_prices_set_for_each_role_remove_the_warning_and_change_the_cost(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["--price-in", "0.1", "--price-out", "0.5", "--long-prompt-tokens", "100"]
    without = await _estimate(tmp_path, capsys, *base)
    both = await _estimate(
        tmp_path, capsys, *base, "--price-in-long", "0.5", "--price-out-long", "2.5"
    )
    one_role = await _estimate(
        tmp_path, capsys, *base, "--price-in-long", "reader=0.5", "--price-out-long", "reader=2.5"
    )
    assert any(w.startswith("warning: a long price is missing") for w in without["warnings"])
    assert not any(w.startswith("warning: a long price is missing") for w in both["warnings"])
    assert any("judge" in w and w.startswith("warning") for w in one_role["warnings"])
    assert both["cost"][1] > without["cost"][1] and both["cost"][0] >= without["cost"][0]
    assert one_role["cost_by_role"]["reader"] == both["cost_by_role"]["reader"]
    assert one_role["cost_by_role"]["judge"] == without["cost_by_role"]["judge"]


async def test_the_thinking_share_option_raises_the_output_of_the_estimate(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = await _estimate(tmp_path, capsys)
    thinking = await _estimate(tmp_path, capsys, "--thinking-output-share", "0.5")
    assert (
        thinking["stages"]["judge"]["output_tokens"][1]
        >= 2 * plain["stages"]["judge"]["output_tokens"][1] - 8
    )
    assert (
        thinking["stages"]["read"]["output_tokens"][0] > plain["stages"]["read"]["output_tokens"][0]
    )
    assert thinking["thinking_output_share"] == {"reader": 0.5, "judge": 0.5}


def test_the_consolidated_estimate_uses_the_ratio_of_the_reader_and_the_thinking_share() -> None:
    sessions = [_qa_cost.SessionSize(40_000, 100)]
    plain = _qa_cost.consolidation(sessions, cases=1)[0]
    basis = _qa_cost.Basis(_qa_cost.Sizing(2.0, 30, 0.5))
    fine = _qa_cost.consolidation(sessions, cases=1, basis=basis)[0]
    assert fine.input.low == 840 + 30 + 40_000 // 2
    assert plain.input.low == 840 + 10_000
    assert fine.output == _qa_cost.Range(800, 4_096)
    assert plain.output == _qa_cost.Range(400, 4_096)


# ─── a judge reply that is cut or refused ─────────────────────────────────────


def _judge_client(reply: dict[str, Any], calls: list[int] | None = None, **options: Any):
    def handler(_request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(1)
        return httpx.Response(200, json=reply)

    return _client(_endpoint_of(), handler, whole_reply=True, **options)


async def test_a_judge_reply_cut_at_the_limit_is_retried_then_an_error_that_names_the_setting() -> (
    None
):
    calls: list[int] = []
    cut = _messages([ANSWER], "max_tokens", output_tokens=40, input_tokens=7)
    async with _judge_client(cut, calls, max_retries=2) as client:
        with pytest.raises(_qa_llm.EmptyReply) as caught:
            await client.complete("p", max_tokens=40)
    message = str(caught.value)
    assert message.startswith("3 attempts returned no usable reply: the judge reply was cut")
    assert (
        "MEMTRUNK_QA_JUDGE_MAX_TOKENS" in message and "MEMTRUNK_QA_JUDGE_REQUEST_EXTRA" in message
    )
    assert len(calls) == 3 and caught.value.tokens == 3 * 47 and caught.value.retryable is True


async def test_a_judge_reply_cut_once_is_retried_and_a_whole_reply_follows() -> None:
    replies = iter([_messages([ANSWER], "max_tokens"), _messages([ANSWER], output_tokens=3)])
    async with _client(
        _endpoint_of(), lambda _r: httpx.Response(200, json=next(replies)), whole_reply=True
    ) as client:
        reply = await client.complete("p", max_tokens=40)
    assert reply.truncated is False and reply.discarded_tokens == 15


async def test_a_judge_refusal_with_text_is_an_error_and_is_not_retried() -> None:
    calls: list[int] = []
    async with _judge_client(_messages([ANSWER], "refusal"), calls) as client:
        with pytest.raises(
            _qa_llm.EmptyReply, match="1 attempt returned no usable reply"
        ) as caught:
            await client.complete("p", max_tokens=40)
    assert len(calls) == 1 and caught.value.retryable is False
    assert "the judge refused to answer" in str(caught.value)


async def test_a_reader_client_keeps_a_refusal_that_has_text_and_marks_it() -> None:
    reply = await _complete(_messages([ANSWER], "refusal"))
    assert reply.text == "the answer" and reply.refused is True
    assert (await _complete(_messages([ANSWER]))).refused is False


async def test_a_refusal_with_no_content_is_not_retried_and_counts_toward_the_stop() -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=_messages([], "refusal"))

    async with _client(_endpoint_of(), handler, max_consecutive_failures=2) as client:
        with pytest.raises(_qa_llm.EmptyReply, match="1 attempt returned no answer text"):
            await client.complete("p", max_tokens=40)
        assert len(calls) == 1
        with pytest.raises(_qa_llm.EndpointUnavailable, match="2 attempts failed in a row"):
            await client.complete("p", max_tokens=40)
    assert len(calls) == 2


@pytest.mark.parametrize("benchmark", ["locomo", "longmemeval"])
async def test_a_cut_judge_reply_gives_an_error_record_and_no_verdict_row(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    benchmark: str,
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path, benchmark)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "48")
    with _endpoint(
        monkeypatch, thinking=_starving("judge", 6), replies={"judge": "yes it is correct"}
    ):
        assert await _qa(*_run(out, dataset, "--concurrency", "1"), client_options=FAST) == 1
    questions = len(_rows(out, "read"))
    assert [r["stage"] for r in _rows(out, "errors").values()] == ["judge"]
    assert len(_rows(out, "judge")) == questions - 1
    assert all(r["truncated"] is False for r in _rows(out, "judge").values())
    summary = _json(out / "summary.json")
    assert summary["complete"] is False and summary["overall"]["questions"] == questions - 1
    assert "was cut at the output limit of 48 tokens" in capsys.readouterr().err
    assert not (out / "DONE").exists()


async def test_every_cut_judge_reply_stops_the_run_and_names_the_judge_limit(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "48")
    with _endpoint(monkeypatch, thinking=_thinking({"judge": 47})):
        assert await _qa(*_run(out, _dataset(tmp_path)), client_options=FAST) == 1
    error = capsys.readouterr().err
    assert "8 attempts failed in a row" in error and "MEMTRUNK_QA_JUDGE_MAX_TOKENS" in error
    assert not _rows(out, "judge") if (out / "judge.jsonl").exists() else True
    assert not (out / "DONE").exists() and not (out / "summary.json").exists()


async def test_the_summary_of_an_incomplete_run_says_partial_until_a_resume_completes_it(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "48")
    with _endpoint(monkeypatch, thinking=_starving("judge", 6)):
        argv = _run(out, dataset, "--concurrency", "1")
        assert await _qa(*argv, client_options=FAST) == 1
        first = capsys.readouterr().out.splitlines()[0]
        assert first.endswith(" PARTIAL")
        assert _json(out / "summary.json")["overall"]["partial"] is True
        assert (
            await _qa(*_run(out, dataset, "--resume", "--concurrency", "1"), client_options=FAST)
            == 0
        )
    assert "PARTIAL" not in capsys.readouterr().out
    assert _json(out / "summary.json")["overall"]["partial"] is False


# ─── a key in the request extras ──────────────────────────────────────────────

JUDGE_KEY = "sk-test-FAKE-judge-9876543210"
HEADER_VALUE = "route-value-123456"
SEPARATE_JUDGE = {
    "MEMTRUNK_QA_JUDGE_BASE_URL": "https://b.test/v1",
    "MEMTRUNK_QA_JUDGE_API_KEY": JUDGE_KEY,
}


@pytest.mark.parametrize(
    ("variable", "value", "env"),
    [
        ("MEMTRUNK_QA_REQUEST_EXTRA", {"metadata": {"user_id": KEY}}, {}),
        ("MEMTRUNK_QA_REQUEST_EXTRA", {"metadata": {"ids": ["a", f"prefix-{KEY}-suffix"]}}, {}),
        ("MEMTRUNK_QA_REQUEST_EXTRA", {KEY: 1}, {}),
        ("MEMTRUNK_QA_REQUEST_EXTRA", {"metadata": {"u": JUDGE_KEY}}, SEPARATE_JUDGE),
        ("MEMTRUNK_QA_JUDGE_REQUEST_EXTRA", {"metadata": {"u": KEY}}, SEPARATE_JUDGE),
        ("MEMTRUNK_QA_JUDGE_REQUEST_EXTRA", {"metadata": {"u": JUDGE_KEY}}, SEPARATE_JUDGE),
        (
            "MEMTRUNK_QA_REQUEST_EXTRA",
            {"metadata": {"route": HEADER_VALUE}},
            {"MEMTRUNK_QA_EXTRA_HEADERS": json.dumps({"X-Route": HEADER_VALUE})},
        ),
    ],
)
def test_request_extras_that_hold_a_key_or_a_header_value_are_refused_without_printing_it(
    variable: str, value: dict[str, Any], env: dict[str, str]
) -> None:
    with pytest.raises(_qa_llm.ConfigError) as caught:
        _settings(**{variable: json.dumps(value)}, **env)
    message = str(caught.value)
    assert message.startswith(variable) and "holds an API key or a header value" in message
    for secret in (KEY, JUDGE_KEY, HEADER_VALUE):
        assert secret not in message


def test_request_extras_without_a_secret_are_accepted_next_to_short_header_values() -> None:
    extra = {"metadata": {"label": "run-1"}, "thinking": {"type": "disabled"}}
    settings = _settings(
        MEMTRUNK_QA_REQUEST_EXTRA=json.dumps(extra),
        MEMTRUNK_QA_EXTRA_HEADERS=json.dumps({"X-Mode": "a"}),
    )
    assert settings.reader.request_extra == extra


# ─── an ambiguous verdict ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "ambiguous"),
    [
        ("yes", False),
        ("No", False),
        ("Yes.", False),
        ("Yes, correct", False),
        ("Yes, it is correct", True),
        ("yesterday", True),
        ("Not yes", True),
        ("no", False),
        ("No. I would not say yes here.", True),
        ("yes and no", True),
        ("The response is correct overall", True),
        ("No, he said so yesterday", True),
        ("", False),
    ],
)
def test_a_reply_that_is_no_bare_verdict_is_flagged_and_the_score_keeps_the_upstream_rule(
    text: str, ambiguous: bool
) -> None:
    assert _qa_judge.is_ambiguous_verdict(text) is ambiguous
    assert _qa_judge.parse_lme_verdict("No. I would not say yes here.") is True


async def test_a_judge_that_reasons_gets_flagged_rows_and_a_count_with_advice(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    talk = "No. The response is wrong, and I would not say yes here."
    with _endpoint(monkeypatch, replies={"judge": talk}):
        assert await _qa(*_run(out, _dataset(tmp_path, "longmemeval")), client_options=FAST) == 0
    rows = _rows(out, "judge").values()
    assert len(rows) == 7 and all(r["ambiguous"] and r["correct"] for r in rows)
    assert _json(out / "summary.json")["overall"]["judge_ambiguous"] == 7
    first_lines = "\n".join(capsys.readouterr().out.splitlines()[:4])
    assert "judge replies that are no bare verdict (scored by the upstream rule): 7" in first_lines
    assert "MEMTRUNK_QA_JUDGE_MAX_TOKENS=10" in first_lines
    assert "MEMTRUNK_QA_JUDGE_REQUEST_EXTRA" in first_lines


async def test_a_bare_judge_verdict_has_no_flag_and_the_summary_prints_no_advice(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    with _endpoint(monkeypatch, replies={"judge": "yes"}):
        assert await _qa(*_run(out, _dataset(tmp_path, "longmemeval")), client_options=FAST) == 0
    assert {r["ambiguous"] for r in _rows(out, "judge").values()} == {False}
    assert _json(out / "summary.json")["overall"]["judge_ambiguous"] == 0
    assert "bare verdict" not in capsys.readouterr().out


async def test_the_locomo_judge_json_reply_is_never_flagged(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    reply = '{"reasoning": "the response names the gold date", "label": "CORRECT"}'
    with _endpoint(monkeypatch, replies={"judge": reply}):
        assert await _qa(*_run(out, _dataset(tmp_path)), client_options=FAST) == 0
    assert _json(out / "summary.json")["overall"]["judge_ambiguous"] == 0


async def test_the_preflight_warns_when_the_judge_reply_is_no_bare_verdict(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    talk = "No. I would not say yes here."
    with _endpoint(monkeypatch, replies={"verdict": talk}) as stub:
        assert await _qa(*_preflight(tmp_path / "run"), client_options=FAST) == 0
    out = capsys.readouterr().out
    line = next(row for row in out.splitlines() if row.strip().startswith("WARN"))
    assert "bare verdict (judge)" in line and "MEMTRUNK_QA_JUDGE_MAX_TOKENS=10" in line
    assert "MEMTRUNK_QA_JUDGE_REQUEST_EXTRA" in line and "result: PASS" in out
    assert stub.counts["verdict"] == 1


async def test_the_preflight_passes_a_bare_judge_verdict_and_skips_the_probe_for_locomo(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _endpoint(monkeypatch) as stub:
        assert await _qa(*_preflight(tmp_path / "a"), client_options=FAST) == 0
        assert "PASS  bare verdict (judge)" in capsys.readouterr().out
        assert (
            await _qa(*_preflight(tmp_path / "b", "--benchmark", "locomo"), client_options=FAST)
            == 0
        )
    assert "bare verdict" not in capsys.readouterr().out and stub.counts["verdict"] == 1


# ─── the preflight limits and advice ──────────────────────────────────────────


async def test_the_route_probe_uses_the_larger_of_1024_and_the_limit_of_the_run(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _endpoint(monkeypatch, thinking=_thinking({"preflight": 2000})):
        assert await _qa(*_preflight(tmp_path / "a"), client_options=FAST) == 1
        assert "STOP  route (reader)" in capsys.readouterr().out
        monkeypatch.setenv("MEMTRUNK_QA_READER_MAX_TOKENS", "4096")
        monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "4096")
        assert await _qa(*_preflight(tmp_path / "b"), client_options=FAST) == 0


# ─── the order of the keys of the extras ──────────────────────────────────────


async def test_the_same_extras_in_another_key_order_need_no_new_preflight_and_resume(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    first = '{"metadata": {"a": 1, "b": 2}, "thinking": {"type": "disabled"}}'
    second = '{"thinking": {"type": "disabled"}, "metadata": {"b": 2, "a": 1}}'
    monkeypatch.setenv("MEMTRUNK_QA_REQUEST_EXTRA", first)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_REQUEST_EXTRA", first)
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(out), client_options=FAST) == 0
        argv = _run(out, dataset, "--require-preflight", "--stages", "ingest")
        assert await _qa(*argv, client_options=FAST) == 0
        monkeypatch.setenv("MEMTRUNK_QA_REQUEST_EXTRA", second)
        monkeypatch.setenv("MEMTRUNK_QA_JUDGE_REQUEST_EXTRA", second)
        assert await _qa(*argv, "--resume", client_options=FAST) == 0
    assert list(_settings(MEMTRUNK_QA_REQUEST_EXTRA=second).reader.request_extra) == [
        "metadata",
        "thinking",
    ]
    manifest = _json(out / "manifest.json")
    assert list(manifest["reader"]["request_extra"]["metadata"]) == ["a", "b"]


# ─── the limit-10 advice, reader refusals and owned request fields ───────────


async def test_a_judge_that_reasons_in_text_at_a_limit_of_10_is_an_error_with_the_advice(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MAX_TOKENS", "10")
    talk = "No. The response does not contain the answer, so it is wrong."
    with _endpoint(monkeypatch, replies={"judge": talk}):
        assert await _qa(*_run(out, _dataset(tmp_path, "longmemeval")), client_options=FAST) == 1
    error = capsys.readouterr().err
    assert "8 attempts failed in a row" in error and "cut at the output limit of 10 tokens" in error
    assert "At a limit of 10 the judge must answer with one word." in error
    assert "use a judge that answers bare" in error and "overall.judge_ambiguous" in error
    assert not (out / "judge.jsonl").exists() or not _rows(out, "judge")


async def test_the_advice_to_set_a_limit_of_10_says_that_the_judge_must_answer_bare(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    talk = "No. I would not say yes here."
    with _endpoint(monkeypatch, replies={"judge": talk, "verdict": talk}):
        assert await _qa(*_preflight(tmp_path / "a"), client_options=FAST) == 0
        warn = next(r for r in capsys.readouterr().out.splitlines() if r.strip().startswith("WARN"))
        assert "must answer with one word" in warn
        out = tmp_path / "b"
        assert await _qa(*_run(out, _dataset(tmp_path, "longmemeval")), client_options=FAST) == 0
    first_lines = " ".join(capsys.readouterr().out.splitlines()[:4])
    assert "MEMTRUNK_QA_JUDGE_MAX_TOKENS=10" in first_lines
    assert "At that limit the judge must answer with one word." in first_lines


async def test_a_reader_refusal_with_text_is_judged_and_marked_and_counted(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    with _endpoint(
        monkeypatch, stops={"reader": "refusal"}, replies={"reader": "I cannot help with that."}
    ):
        assert await _qa(*_run(out, _dataset(tmp_path)), client_options=FAST) == 0
    assert {r["refused"] for r in _rows(out, "read").values()} == {True}
    assert {r["refused"] for r in _rows(out, "judge").values()} == {False}
    summary = _json(out / "summary.json")
    assert summary["overall"]["refused_answers"] == 8 and summary["overall"]["questions"] == 8
    first_lines = capsys.readouterr().out.splitlines()[:3]
    assert any(
        "reader answers with the stop reason refusal (kept, judged): 8" in r for r in first_lines
    )


def test_a_key_below_the_scrub_floor_does_not_refuse_unrelated_extras() -> None:
    extra = {"metadata": {"label": "abcdef", "n": "ab"}}
    settings = _settings(MEMTRUNK_QA_API_KEY="ab", MEMTRUNK_QA_REQUEST_EXTRA=json.dumps(extra))
    assert settings.reader.request_extra == extra
    with pytest.raises(_qa_llm.ConfigError, match="holds an API key"):
        _settings(
            MEMTRUNK_QA_API_KEY="abcdef", MEMTRUNK_QA_REQUEST_EXTRA=json.dumps({"m": "xabcdefx"})
        )


@pytest.mark.parametrize("name", ["max_completion_tokens", "n"])
def test_the_openai_protocol_refuses_the_owned_fields_of_that_route_and_messages_does_not(
    name: str,
) -> None:
    raw = json.dumps({name: 1})
    with pytest.raises(_qa_llm.ConfigError) as caught:
        _settings(MEMTRUNK_QA_REQUEST_EXTRA=raw)
    assert f"must not set {name}" in str(caught.value) and "max_completion_tokens" in str(
        caught.value
    )
    settings = _settings(MEMTRUNK_QA_REQUEST_EXTRA=raw, MEMTRUNK_QA_PROTOCOL="anthropic")
    assert settings.reader.request_extra == {name: 1}


async def test_preflight_json_stores_the_warning_of_the_bare_verdict_probe(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    talk = "No. I would not say yes here."
    with _endpoint(monkeypatch, replies={"verdict": talk}):
        assert await _qa(*_preflight(tmp_path / "a"), client_options=FAST) == 0
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(tmp_path / "b"), client_options=FAST) == 0
    warned = {
        c["name"]: c["warn"]
        for c in _json(tmp_path / "a" / "preflight.json")["checks"]
        if c["warn"]
    }
    assert warned == {"bare verdict": True}
    assert not any(c["warn"] for c in _json(tmp_path / "b" / "preflight.json")["checks"])
