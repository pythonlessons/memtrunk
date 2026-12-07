"""The preflight of the public QA runner: the checks, the report, the run-directory record and the
``--require-preflight`` gate. The endpoint is a local stub of the Anthropic messages route on a
port above 18500 of 127.0.0.1, or an ``httpx.MockTransport``. No test sleeps and none reaches a
real endpoint."""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from memtrunk_memory.ingestion import consolidation, summarizer, summarizer_resolution
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.shared import gateway_policy, knob_store
from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_llm, _qa_preflight, locomo_bench, qa_bench  # noqa: E402
from tests.qa_stub import AnthropicStub, reset_process_state  # noqa: E402

KEY = "sk-test-FAKE-0123456789abcdef"
HEADER_VALUE = "hv-SECRET-value-12345"
READER, JUDGE = "stub-reader", "stub-judge"
LIMITS = (1024, 1024)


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


async def _qa(*argv: str, **options: Any) -> int:
    reset_settings_caches()
    knob_store.reset_for_testing()
    gateway_policy.reset_for_testing()
    summarizer.reset_summarizer_for_testing()
    reset_memory_engine_for_testing()
    return await qa_bench.amain(list(argv), **options)


def _preflight(out: Path, *extra: str) -> list[str]:
    return ["--preflight", "--out", str(out), "--rpm", "100000", *extra]


def _run(out: Path, dataset: Path, *extra: str) -> list[str]:
    return [
        "--benchmark",
        "locomo",
        "--dataset",
        str(dataset),
        "--out",
        str(out),
        "--yes",
        "--rpm",
        "100000",
        *extra,
    ]


def _dataset(tmp_path: Path) -> Path:
    path = tmp_path / "locomo.json"
    path.write_text(json.dumps(locomo_bench._SMOKE_SAMPLES), encoding="utf-8")
    return path


def _record(out: Path) -> dict[str, Any]:
    return json.loads((out / "preflight.json").read_text(encoding="utf-8"))


def _manifest(out: Path) -> dict[str, Any]:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def _tree(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file())


NO_SLEEP: dict[str, Any] = {"max_retries": 0}


async def test_a_clean_endpoint_passes_every_check_and_the_run_directory_keeps_the_verdict(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_EXTRA_HEADERS", json.dumps({"x-trace": HEADER_VALUE}))
    with _endpoint(monkeypatch) as stub:
        host = stub.url.split("//")[1].split("/")[0]
        assert await _qa(*_preflight(out)) == 0
        captured = capsys.readouterr()
        assert stub.counts["preflight"] == 6 and stub.counts["reasoning"] == 2
        assert stub.counts["verdict"] == 1 and sum(stub.counts.values()) == 9
        assert stub.header_values.count(HEADER_VALUE) == 9
    text = captured.out
    for line in (
        "PASS  route (reader)",
        "PASS  request fields (reader)",
        "PASS  served model (reader)",
        "PASS  thinking limit (reader)",
        "PASS  repeat (reader)",
        "PASS  linearity (reader)",
        "PASS  overhead (reader)",
        "PASS  measured ratio (reader)",
        "PASS  bare verdict (judge)",
        "PASS  route (judge)",
        "PASS  thinking limit (judge)",
        "PASS  served model (judge)",
    ):
        assert line in text
    assert "STOP " not in text and text.rstrip().endswith("result: PASS")
    assert "what this preflight cannot prove:" in text
    for sentence in ("no later prompt gets added context", "stores no request text", "echoes"):
        assert sentence in text
    record = _record(out)
    assert record["passed"] is True and record["consolidation"] is False
    assert re.fullmatch(r"[0-9a-f]{16}", record["endpoint_fingerprint"])
    assert {c["name"] for c in record["checks"]} >= {"route", "repeat", "linearity", "overhead"}
    blob = _tree(out) + (captured.out + captured.err).encode()
    for secret in (KEY, HEADER_VALUE, host, "127.0.0.1"):
        assert secret.encode() not in blob
    assert out.joinpath("resume.key").stat().st_mode & 0o777 == 0o600


async def test_the_judge_gets_the_full_checks_only_when_its_endpoint_is_separate(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _endpoint(monkeypatch) as stub, AnthropicStub(known_key="judge-key-123456") as apart:
        monkeypatch.setenv("MEMTRUNK_QA_JUDGE_BASE_URL", apart.url)
        monkeypatch.setenv("MEMTRUNK_QA_JUDGE_API_KEY", "judge-key-123456")
        assert await _qa(*_preflight(tmp_path / "run")) == 0
        assert stub.counts["preflight"] == 5 and apart.counts["preflight"] == 5
    assert "PASS  linearity (judge)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("options", "stopped"),
    [
        ({"fail": lambda kind, n: 401}, "route (reader)"),
        ({"served_model": lambda kind, model: "a-cheaper-model"}, "served model (reader)"),
        ({"extra_input_tokens": lambda kind, prompt: 300}, "overhead (reader)"),
        (
            {"extra_input_tokens": lambda kind, prompt: 300 if prompt.count("alpha ") == 10 else 0},
            "linearity (reader)",
        ),
    ],
    ids=["route", "served-model", "fixed-overhead", "injected-block"],
)
async def test_each_stop_condition_stops_the_preflight_and_is_named(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: dict[str, Any],
    stopped: str,
) -> None:
    out = tmp_path / "run"
    with _endpoint(monkeypatch, **options):
        assert await _qa(*_preflight(out), client_options=NO_SLEEP) == 1
    text = capsys.readouterr().out
    assert f"STOP  {stopped}" in text and "result: STOP" in text
    assert _record(out)["passed"] is False
    assert KEY not in text and KEY.encode() not in _tree(out)


async def test_two_identical_prompts_that_cost_different_tokens_stop_the_repeat_check(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[int] = []

    def extra(kind: str, prompt: str) -> int:
        calls.append(1)
        return 10 * len(calls)

    with _endpoint(monkeypatch, extra_input_tokens=extra):
        assert await _qa(*_preflight(tmp_path / "run")) == 1
    assert re.search(
        r"STOP  repeat \(reader\): two identical prompts cost \d+ and \d+", capsys.readouterr().out
    )


async def test_a_reply_without_token_usage_stops_the_preflight(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setenv("MEMTRUNK_QA_API_KEY", KEY)
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", JUDGE)
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "anthropic")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(
            200, json={"model": body["model"], "content": [{"type": "text", "text": "OK"}]}
        )

    options = {"transport": httpx.MockTransport(handler)}
    assert await _qa(*_preflight(tmp_path / "run"), client_options=options) == 1
    assert "STOP  usage (reader): the reply reports no token usage" in capsys.readouterr().out


async def test_an_openai_route_that_echoes_the_model_passes_with_a_recorded_only_note(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name, value in {
        "MEMTRUNK_QA_BASE_URL": "https://gateway.test/v1",
        "MEMTRUNK_QA_API_KEY": KEY,
        "MEMTRUNK_QA_READER_MODEL": READER,
        "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
    }.items():
        monkeypatch.setenv(name, value)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        prompt = json.loads(request.content)["messages"][0]["content"]
        usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": 1}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "OK"}}], "usage": usage}
        )

    options = {"transport": httpx.MockTransport(handler)}
    assert await _qa(*_preflight(tmp_path / "run"), client_options=options) == 0
    assert "the reply names no model: recorded only, not proven" in capsys.readouterr().out


@pytest.mark.parametrize("served", ["stub-reader0", "stub-reader-mini"])
async def test_a_served_name_that_only_extends_the_requested_name_stops_the_preflight(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    served: str,
) -> None:
    with _endpoint(monkeypatch, served_model=lambda kind, model: served):
        assert await _qa(*_preflight(tmp_path / "run")) == 1
    assert f"the reply names model '{served}', not '{READER}'" in capsys.readouterr().out


async def test_an_openai_route_that_names_the_model_is_called_an_echo_and_not_proof(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name, value in {
        "MEMTRUNK_QA_BASE_URL": "https://gateway.test/v1",
        "MEMTRUNK_QA_API_KEY": KEY,
        "MEMTRUNK_QA_READER_MODEL": READER,
        "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
    }.items():
        monkeypatch.setenv(name, value)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        usage = {"prompt_tokens": len(body["messages"][0]["content"]) // 4, "completion_tokens": 1}
        reply = {
            "model": body["model"],
            "choices": [{"message": {"content": "OK"}}],
            "usage": usage,
        }
        return httpx.Response(200, json=reply)

    options = {"transport": httpx.MockTransport(handler)}
    assert await _qa(*_preflight(tmp_path / "run"), client_options=options) == 0
    assert "an echo, not proof" in capsys.readouterr().out


async def test_the_json_report_carries_the_details_and_the_limits(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(tmp_path / "run", "--json")) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is True and report["calls"] == 9
    assert all(check["detail"] for check in report["checks"])
    assert len(report["cannot_prove"]) >= 6


def test_the_line_fit_recovers_a_straight_line_and_the_fingerprint_is_keyed() -> None:
    slope, intercept = _qa_preflight.fit_line([(100, 30), (200, 55), (400, 105)])
    assert slope == pytest.approx(0.25) and intercept == pytest.approx(5)
    settings = _qa_llm.load_settings(
        {
            "MEMTRUNK_QA_BASE_URL": "https://a.test/v1",
            "MEMTRUNK_QA_API_KEY": KEY,
            "MEMTRUNK_QA_READER_MODEL": "r",
            "MEMTRUNK_QA_JUDGE_MODEL": "j",
        }
    )

    def fingerprint(
        *, key: bytes = b"k" * 32, consolidate: bool = False, limits: tuple[int, int] = LIMITS
    ) -> str:
        return _qa_preflight.endpoint_fingerprint(
            settings, key, consolidate=consolidate, limits=limits
        )

    first = fingerprint()
    assert first == fingerprint()
    others = {
        fingerprint(key=b"z" * 32),
        fingerprint(consolidate=True),
        fingerprint(limits=(512, 1024)),
        fingerprint(limits=(1024, 512)),
    }
    assert first not in others and len(others) == 4
    for url in ("https://a.test/v1", KEY):
        assert url not in first


# ─── the consolidation step ─────────────────────────────────────────────────


async def test_the_consolidation_step_puts_one_session_through_the_summarizer(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    with _endpoint(monkeypatch) as stub:
        assert await _qa(*_preflight(out, "--consolidate")) == 0
        assert stub.counts["digest"] == 1 and stub.auth["digest"] == {"x-api-key": 1}
        assert stub.auth["preflight"] == {"bearer": 6, "x-api-key": 1}
    text = capsys.readouterr().out
    assert "PASS  summarizer key header (summarizer): the route accepts x-api-key" in text
    assert "PASS  consolidation (summarizer): an LLM digest exists" in text
    assert "token counts are not visible" in text
    assert _record(out)["consolidation"] is True
    assert KEY.encode() not in _tree(out)


async def test_a_failing_summarizer_stops_the_consolidation_step(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fail: Callable[[str, int], int | None] = lambda kind, n: 500 if kind == "digest" else None  # noqa: E731
    with _endpoint(monkeypatch, fail=fail):
        assert await _qa(*_preflight(tmp_path / "run", "--consolidate")) == 1
    assert "STOP  consolidation (summarizer)" in capsys.readouterr().out


async def test_an_extractive_fallback_stops_the_consolidation_step(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(summarizer_resolution, "get_summarizer", summarizer.ExtractiveSummarizer)
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(tmp_path / "run", "--consolidate")) == 1
    assert "extractive fallback" in capsys.readouterr().out


# ─── the gate and the manifest ──────────────────────────────────────────────


async def test_a_run_without_a_preflight_records_that_and_refuses_when_one_is_required(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = _dataset(tmp_path)
    with _endpoint(monkeypatch):
        assert await _qa(*_run(tmp_path / "plain", dataset, "--require-preflight")) == 1
        error = capsys.readouterr().err
        assert "--require-preflight: this run directory holds no preflight result" in error
        assert not (tmp_path / "plain" / "ingest.jsonl").exists()
        assert await _qa(*_run(tmp_path / "free", dataset)) == 0
    assert _manifest(tmp_path / "free")["preflight"] == {"passed": False}


async def test_a_passed_preflight_is_recorded_in_the_manifest_and_unlocks_the_run(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(out)) == 0
        assert await _qa(*_run(out, dataset, "--require-preflight")) == 0
    block = _manifest(out)["preflight"]
    assert block == {
        "passed": True,
        "endpoint_fingerprint": _record(out)["endpoint_fingerprint"],
        "consolidation_checked": False,
    }
    assert KEY not in json.dumps(_manifest(out))


async def test_a_stopped_preflight_does_not_unlock_the_run(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    with _endpoint(monkeypatch, served_model=lambda kind, model: "other"):
        assert await _qa(*_preflight(out)) == 1
        capsys.readouterr()
        assert (
            await _qa(*_run(out, dataset, "--require-preflight", "--warn-on-model-mismatch")) == 1
        )
    assert "the preflight of this run directory stopped" in capsys.readouterr().err


@pytest.mark.parametrize(
    "change",
    [
        ("MEMTRUNK_QA_READER_MODEL", "another-model"),
        ("MEMTRUNK_QA_API_KEY", "sk-another-key-0123456789"),
        ("MEMTRUNK_QA_EXTRA_HEADERS", '{"x-new": "new-value-123"}'),
        ("MEMTRUNK_QA_AUTH_STYLE", "x-api-key"),
    ],
    ids=["model", "key", "headers", "auth-style"],
)
async def test_an_endpoint_that_differs_from_the_preflight_is_refused(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: tuple[str, str],
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(out)) == 0
        monkeypatch.setenv(*change)
        capsys.readouterr()
        assert await _qa(*_run(out, dataset, "--require-preflight")) == 1
    error = capsys.readouterr().err
    assert "differ from the preflight" in error and "another-model" not in error


async def test_a_consolidated_run_needs_a_preflight_that_covered_consolidation(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(out)) == 0
        capsys.readouterr()
        argv = _run(out, dataset, "--require-preflight", "--consolidate")
        assert await _qa(*argv) == 1
        assert "differ from the preflight" in capsys.readouterr().err
        assert await _qa(*_preflight(out, "--consolidate")) == 0
        assert await _qa(*argv) == 0
    assert _manifest(out)["preflight"]["consolidation_checked"] is True


async def test_two_run_directories_keep_two_fingerprints_for_one_endpoint(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _endpoint(monkeypatch):
        for name in ("one", "two"):
            assert await _qa(*_preflight(tmp_path / name)) == 0
    assert (
        _record(tmp_path / "one")["endpoint_fingerprint"]
        != _record(tmp_path / "two")["endpoint_fingerprint"]
    )


async def test_resume_does_not_depend_on_the_preflight_file_unless_it_is_required(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, dataset = tmp_path / "run", _dataset(tmp_path)
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(out)) == 0
        assert await _qa(*_run(out, dataset, "--stages", "ingest")) == 0
        (out / "preflight.json").write_text('{"passed": false}', encoding="utf-8")
        assert await _qa(*_run(out, dataset, "--resume")) == 0
        assert await _qa(*_run(out, dataset, "--resume", "--require-preflight")) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["--preflight"],
        ["--preflight", "--smoke", "--out", "x"],
        ["--preflight", "--benchmark", "locomo"],
    ],
)
async def test_the_preflight_needs_an_out_directory_and_a_real_endpoint(
    qa_env: None, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        await _qa(*argv)
    assert (
        stopped.value.code == 2
        and "--preflight needs --out and no --smoke" in capsys.readouterr().err
    )


async def test_a_smoke_run_cannot_require_a_preflight(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "--benchmark",
        "locomo",
        "--smoke",
        "--out",
        str(tmp_path / "run"),
        "--require-preflight",
    ]
    assert await _qa(*argv) == 1
    assert "needs a real run" in capsys.readouterr().err


async def test_a_route_that_refuses_x_api_key_stops_the_consolidated_preflight_with_a_clear_message(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    with _endpoint(monkeypatch, reject_auth=frozenset({"x-api-key"})) as stub:
        assert await _qa(*_preflight(out, "--consolidate"), client_options=NO_SLEEP) == 1
        assert stub.counts["digest"] == 0
    text = capsys.readouterr().out
    assert "PASS  route (reader)" in text
    assert re.search(
        r"STOP  summarizer key header \(summarizer\): the call with the key in the x-api-key "
        r"header failed, and the memory package sends its summarizer key only there, with no "
        r"extra header: HTTP 401",
        text,
    )
    assert "consolidation (summarizer)" not in text and KEY not in text
    assert _record(out)["passed"] is False


async def test_a_plain_preflight_does_not_probe_the_summarizer_key_header(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _endpoint(monkeypatch, reject_auth=frozenset({"x-api-key"})):
        assert await _qa(*_preflight(tmp_path / "run")) == 0


async def test_a_consolidated_preflight_warns_about_the_spend_cap_of_the_largest_case(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = _dataset(tmp_path)
    with _endpoint(monkeypatch):
        assert await _qa(*_preflight(tmp_path / "plain", "--consolidate")) == 0
        assert "spend cap not checked: pass --benchmark and --dataset" in capsys.readouterr().out
        argv = _preflight(tmp_path / "with", "--consolidate", "--benchmark", "locomo")
        assert await _qa(*argv, "--dataset", str(dataset)) == 0
    text = capsys.readouterr().out
    assert "warnings:" in text and "note: the largest case has 2 sessions" in text
    assert "result: PASS" in text
