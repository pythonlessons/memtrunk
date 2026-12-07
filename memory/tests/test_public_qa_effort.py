"""The effort options of the public QA runner: ``--reader-effort`` and ``--judge-effort``.

An option puts ``output_config.effort`` into the request body of one role. Unset, the field is not
sent. The tests run offline: the chat endpoint is ``httpx.MockTransport`` that records each body.
No test makes a network call.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_arms, _qa_llm, _qa_preflight, qa_bench  # noqa: E402
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.test_public_qa_hook import manifest_of  # noqa: E402
from tests.test_public_qa_runner import (  # noqa: E402
    BASE_URL,
    JUDGE,
    KEY,
    READER,
    _locomo_file,
    _qa,
    _real_args,
)

BASE_ENV = {
    "MEMTRUNK_QA_BASE_URL": BASE_URL,
    "MEMTRUNK_QA_API_KEY": KEY,
    "MEMTRUNK_QA_READER_MODEL": READER,
    "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
    "MEMTRUNK_QA_PROTOCOL": "anthropic",
}
LEVELS = ("low", "medium", "high", "xhigh", "max")
OPTIONS = ("--max-chars", "8000")


@pytest.fixture
def anthropic_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    for name, value in BASE_ENV.items():
        monkeypatch.setenv(name, value)
    yield
    os.environ.clear()
    os.environ.update(saved)
    reset_process_state()


class Messages:
    """A messages endpoint that answers each request and keeps the body of each request."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        text = '{"label": "CORRECT"}' if body["model"] == JUDGE else "an answer"
        usage = {"input_tokens": 80, "output_tokens": 20}
        reply = {
            "model": body["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": usage,
        }
        return httpx.Response(200, json=reply)

    def of(self, model: str) -> list[dict[str, Any]]:
        return [body for body in self.bodies if body["model"] == model]


def _settings(
    reader_effort: str | None = None, judge_effort: str | None = None, **env: str
) -> _qa_llm.QaSettings:
    return _qa_llm.load_settings(
        {**BASE_ENV, **env}, reader_effort=reader_effort, judge_effort=judge_effort
    )


async def _body_of(endpoint: _qa_llm.Endpoint) -> bytes:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        reply = {
            "model": endpoint.model,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return httpx.Response(200, json=reply)

    async with _qa_llm.ChatClient(endpoint, transport=httpx.MockTransport(handler)) as client:
        await client.complete("hello", max_tokens=9)
    return seen[0]


async def _bodies(settings: _qa_llm.QaSettings) -> tuple[dict[str, Any], dict[str, Any]]:
    return json.loads(await _body_of(settings.reader)), json.loads(await _body_of(settings.judge))


def _without_effort(block: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in block.items() if name != "effort"}


async def _run(tmp_path: Path, out: str, messages: Messages, *extra: str) -> int:
    argv = _real_args(tmp_path / out, _locomo_file(tmp_path), *OPTIONS, *extra)
    return await _qa(*argv, client_options={"transport": httpx.MockTransport(messages)})


# --- the request body -------------------------------------------------------------------------


async def test_the_default_request_is_byte_identical_to_a_request_with_no_effort_code() -> None:
    settings = _settings()
    expected = httpx.Request(
        "POST",
        "https://a.test",
        json={"model": READER, "max_tokens": 9, "messages": [{"role": "user", "content": "hello"}]},
    ).content
    assert await _body_of(settings.reader) == expected
    assert settings.reader.effort is None and settings.judge.effort is None


@pytest.mark.parametrize("level", LEVELS)
async def test_a_reader_effort_puts_the_level_in_the_reader_body_only(level: str) -> None:
    settings = _settings(reader_effort=level)
    reader, judge = await _bodies(settings)
    assert reader["output_config"] == {"effort": level}
    assert "output_config" not in judge
    assert reader.keys() - {"output_config"} == judge.keys()


@pytest.mark.parametrize("level", LEVELS)
async def test_a_judge_effort_puts_the_level_in_the_judge_body_only(level: str) -> None:
    settings = _settings(judge_effort=level)
    reader, judge = await _bodies(settings)
    assert judge["output_config"] == {"effort": level}
    assert "output_config" not in reader


async def test_each_role_gets_its_own_level() -> None:
    settings = _settings(reader_effort="max", judge_effort="low")
    reader, judge = await _bodies(settings)
    assert (reader["output_config"], judge["output_config"]) == (
        {"effort": "max"},
        {"effort": "low"},
    )


async def test_the_effort_merges_with_the_request_extras_and_keeps_their_keys() -> None:
    extra = {"thinking": {"type": "adaptive"}, "output_config": {"format": {"type": "text"}}}
    settings = _settings(reader_effort="high", MEMTRUNK_QA_REQUEST_EXTRA=json.dumps(extra))
    body = json.loads(await _body_of(settings.reader))
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"format": {"type": "text"}, "effort": "high"}
    assert dict(settings.reader.request_extra) == extra


async def test_the_effort_merges_with_extras_that_have_no_output_config() -> None:
    extra = {"thinking": {"type": "disabled"}}
    settings = _settings(judge_effort="low", MEMTRUNK_QA_JUDGE_REQUEST_EXTRA=json.dumps(extra))
    body = json.loads(await _body_of(settings.judge))
    assert body["thinking"] == {"type": "disabled"} and body["output_config"] == {"effort": "low"}


def test_an_effort_in_the_extras_alone_is_still_sent_as_before() -> None:
    extra = {"output_config": {"effort": "low"}}
    settings = _settings(MEMTRUNK_QA_REQUEST_EXTRA=json.dumps(extra))
    assert settings.reader.effort is None
    assert dict(settings.reader.request_extra) == extra


# --- refusals ---------------------------------------------------------------------------------


def test_an_effort_that_the_extras_already_set_is_refused_and_names_both() -> None:
    extra = json.dumps({"output_config": {"effort": "low"}})
    with pytest.raises(_qa_llm.ConfigError) as caught:
        _settings(reader_effort="max", MEMTRUNK_QA_REQUEST_EXTRA=extra)
    message = str(caught.value)
    assert "--reader-effort" in message and "MEMTRUNK_QA_REQUEST_EXTRA" in message
    assert "output_config.effort" in message
    with pytest.raises(
        _qa_llm.ConfigError, match="--judge-effort.*MEMTRUNK_QA_JUDGE_REQUEST_EXTRA"
    ):
        _settings(judge_effort="max", MEMTRUNK_QA_JUDGE_REQUEST_EXTRA=extra)


def test_the_judge_that_inherits_extras_with_an_effort_refuses_its_own_option() -> None:
    extra = json.dumps({"output_config": {"effort": "low"}})
    same = {"MEMTRUNK_QA_JUDGE_MODEL": READER, "MEMTRUNK_QA_REQUEST_EXTRA": extra}
    with pytest.raises(_qa_llm.ConfigError, match="--judge-effort"):
        _settings(judge_effort="max", **same)
    assert _settings(**same).judge.effort is None


def test_an_output_config_that_is_not_an_object_is_refused_with_an_effort() -> None:
    extra = json.dumps({"output_config": "low"})
    with pytest.raises(_qa_llm.ConfigError, match="output_config.*JSON object"):
        _settings(reader_effort="low", MEMTRUNK_QA_REQUEST_EXTRA=extra)


@pytest.mark.parametrize(
    ("env", "option"),
    [
        ({"MEMTRUNK_QA_PROTOCOL": "openai"}, "--reader-effort"),
        ({"MEMTRUNK_QA_JUDGE_PROTOCOL": "openai"}, "--judge-effort"),
    ],
)
def test_the_openai_protocol_refuses_an_effort(env: dict[str, str], option: str) -> None:
    kwargs = {"reader_effort" if option == "--reader-effort" else "judge_effort": "high"}
    with pytest.raises(_qa_llm.ConfigError) as caught:
        _settings(**kwargs, **env)
    message = str(caught.value)
    assert option in message and "anthropic protocol" in message and "openai" in message


def test_an_unset_effort_is_accepted_on_the_openai_protocol() -> None:
    settings = _settings(MEMTRUNK_QA_PROTOCOL="openai")
    assert settings.reader.effort is None


def test_the_option_takes_one_of_the_five_levels_and_defaults_to_none(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = qa_bench._parser()
    unset = parser.parse_args([])
    assert (unset.reader_effort, unset.judge_effort) == (None, None)
    for level in LEVELS:
        args = parser.parse_args(["--reader-effort", level, "--judge-effort", level])
        assert (args.reader_effort, args.judge_effort) == (level, level)
    assert _qa_llm.EFFORT_LEVELS == LEVELS
    with pytest.raises(SystemExit):
        parser.parse_args(["--reader-effort", "extreme"])
    capsys.readouterr()


def test_the_help_says_what_the_level_means_and_that_unset_is_the_model_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        qa_bench._parser().parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "--reader-effort" in text and "--judge-effort" in text
    assert "output_config.effort" in text
    assert "not sent" in text and "default of the model" in text
    assert "--reader-prompt, --reader-effort, --judge-effort and the manifest settings" in text


async def test_an_effort_with_smoke_is_refused(
    tmp_path: Path, anthropic_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "--benchmark",
        "locomo",
        "--smoke",
        "--out",
        str(tmp_path / "s"),
        "--reader-effort",
        "low",
    ]
    with pytest.raises(SystemExit):
        await _qa(*argv)
    assert "--smoke" in capsys.readouterr().err


# --- a run ------------------------------------------------------------------------------------


async def test_a_run_sends_the_effort_to_the_reader_only_and_records_it(
    tmp_path: Path, anthropic_env: None
) -> None:
    messages = Messages()
    assert await _run(tmp_path, "run", messages, "--reader-effort", "max") == 0
    assert messages.of(READER) and messages.of(JUDGE)
    assert all(b["output_config"] == {"effort": "max"} for b in messages.of(READER))
    assert all("output_config" not in b for b in messages.of(JUDGE))
    manifest = manifest_of(tmp_path / "run")
    assert manifest["reader"]["effort"] == "max" and "effort" not in manifest["judge"]
    assert manifest["reader"]["request_extra"] == {}


async def test_a_run_sends_the_judge_effort_to_the_judge_only_and_records_it(
    tmp_path: Path, anthropic_env: None
) -> None:
    messages = Messages()
    assert await _run(tmp_path, "run", messages, "--judge-effort", "xhigh") == 0
    assert all("output_config" not in b for b in messages.of(READER))
    assert all(b["output_config"] == {"effort": "xhigh"} for b in messages.of(JUDGE))
    manifest = manifest_of(tmp_path / "run")
    assert manifest["judge"]["effort"] == "xhigh" and "effort" not in manifest["reader"]


async def test_a_default_run_sends_no_output_config_and_the_manifest_has_no_effort_key(
    tmp_path: Path, anthropic_env: None
) -> None:
    messages = Messages()
    assert await _run(tmp_path, "run", messages) == 0
    assert all("output_config" not in body for body in messages.bodies)
    manifest = manifest_of(tmp_path / "run")
    assert all("effort" not in manifest[role] for role in ("reader", "judge"))


async def test_a_run_refuses_the_effort_on_the_openai_protocol_and_sends_nothing(
    tmp_path: Path,
    anthropic_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "openai")
    messages = Messages()
    assert await _run(tmp_path, "run", messages, "--reader-effort", "low") == 1
    assert not messages.bodies
    assert "anthropic protocol" in capsys.readouterr().err


async def test_resume_refuses_a_changed_effort(
    tmp_path: Path, anthropic_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _run(tmp_path, "run", Messages(), "--reader-effort", "low") == 0
    capsys.readouterr()
    assert await _run(tmp_path, "run", Messages(), "--resume", "--reader-effort", "max") == 1
    assert "'reader.effort' differs" in capsys.readouterr().err
    assert await _run(tmp_path, "run", Messages(), "--resume") == 1
    assert "'reader.effort' differs" in capsys.readouterr().err


# --- --from-run -------------------------------------------------------------------------------


async def test_from_run_takes_a_copy_that_differs_in_the_effort_of_either_role(
    tmp_path: Path, anthropic_env: None
) -> None:
    assert await _run(tmp_path, "source", Messages()) == 0
    argv = _real_args(tmp_path / "copy", _locomo_file(tmp_path), *OPTIONS)
    argv += [
        "--from-run",
        str(tmp_path / "source"),
        "--reader-effort",
        "high",
        "--judge-effort",
        "low",
    ]
    assert await _qa(*argv, client_options={"transport": httpx.MockTransport(Messages())}) == 0
    old, new = manifest_of(tmp_path / "source"), manifest_of(tmp_path / "copy")
    assert (new["reader"]["effort"], new["judge"]["effort"]) == ("high", "low")
    for role in ("reader", "judge"):
        assert _without_effort(old[role]) == _without_effort(new[role])


async def test_from_run_still_refuses_a_changed_request_extra(
    tmp_path: Path,
    anthropic_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert await _run(tmp_path, "source", Messages()) == 0
    monkeypatch.setenv("MEMTRUNK_QA_REQUEST_EXTRA", '{"thinking": {"type": "disabled"}}')
    argv = _real_args(tmp_path / "copy", _locomo_file(tmp_path), *OPTIONS)
    argv += ["--from-run", str(tmp_path / "source"), "--reader-effort", "high"]
    capsys.readouterr()
    assert await _qa(*argv, client_options={"transport": httpx.MockTransport(Messages())}) == 1
    assert "'reader.request_extra' differs" in capsys.readouterr().err


def test_the_allowed_fields_of_a_from_run_hold_the_effort_of_each_role() -> None:
    assert _qa_arms.ALLOWED_READER_FIELDS == frozenset(
        {"prompt_version", "prompt_sha256", "effort"}
    )
    assert _qa_arms.ALLOWED_JUDGE_FIELDS == frozenset({"effort"})
    assert set(_qa_arms.ALLOWED_FIELDS) == {"settings", "reader", "judge"}


# --- the preflight ----------------------------------------------------------------------------


def _fingerprint(settings: _qa_llm.QaSettings) -> str:
    return _qa_preflight.endpoint_fingerprint(
        settings, b"k" * 32, consolidate=False, limits=(1024, 1024)
    )


def test_the_fingerprint_of_an_endpoint_without_an_effort_is_the_one_of_before() -> None:
    settings = _settings()
    material = [
        [
            role,
            endpoint.base_url,
            endpoint.model,
            endpoint.protocol,
            endpoint.auth_style,
            endpoint.api_key,
            [],
            endpoint.temperature,
            endpoint.request_extra,
        ]
        for role, endpoint in (("reader", settings.reader), ("judge", settings.judge))
    ]
    text = json.dumps([material, False, (1024, 1024)], sort_keys=True)
    assert (
        _fingerprint(settings)
        == hmac.new(b"k" * 32, text.encode(), hashlib.sha256).hexdigest()[:16]
    )


def test_an_effort_changes_the_fingerprint_of_the_endpoints() -> None:
    plain = _fingerprint(_settings())
    prints = {_fingerprint(_settings(reader_effort=level)) for level in LEVELS}
    prints |= {_fingerprint(_settings(judge_effort=level)) for level in LEVELS}
    assert plain not in prints and len(prints) == 2 * len(LEVELS)


def test_the_request_fields_line_of_the_preflight_shows_the_effort_only_when_set() -> None:
    plain, with_effort = _settings().reader, _settings(reader_effort="max").reader
    assert "effort" not in _qa_preflight.request_fields(plain)
    assert _qa_preflight.request_fields(with_effort).endswith(", effort max")
