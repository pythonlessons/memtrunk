"""The run controls of the public QA runner: the stratified subset, the token ceiling and the options
that ``run_qa.sh`` passes through. The chat endpoint runs over ``httpx.MockTransport``, and no test
sleeps."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

import memtrunk_benchmarks  # noqa: E402
from memtrunk_benchmarks import _qa_llm, _qa_store, longmemeval_bench, qa_bench  # noqa: E402
from tests.qa_stub import AnthropicStub, reset_process_state  # noqa: E402

KEY = "sk-test-FAKE-0123456789abcdef"
READER, JUDGE = "reader-model", "judge-model"
RUN_QA = Path(memtrunk_benchmarks.__file__).parent / "run_qa.sh"


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    yield
    os.environ.clear()
    os.environ.update(saved)
    reset_process_state()


@pytest.fixture
def endpoint(qa_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "MEMTRUNK_QA_BASE_URL": "https://qa.example.test/v1",
        "MEMTRUNK_QA_API_KEY": KEY,
        "MEMTRUNK_QA_READER_MODEL": READER,
        "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
    }.items():
        monkeypatch.setenv(name, value)


async def _qa(*argv: str, **options: Any) -> int:
    reset_process_state()
    reset_settings_caches()
    reset_memory_engine_for_testing()
    return await qa_bench.amain(list(argv), **options)


class Chat:
    """An OpenAI-compatible endpoint that reports 100 tokens for each call and counts the calls."""

    def __init__(self) -> None:
        self.calls = Counter[str]()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls[body["model"]] += 1
        text = '{"label": "CORRECT"}' if body["model"] == JUDGE else "an answer"
        usage = {"prompt_tokens": 80, "completion_tokens": 20}
        reply = {
            "model": body["model"],
            "choices": [{"message": {"content": text}}],
            "usage": usage,
        }
        return httpx.Response(200, json=reply)


def _options(chat: Chat) -> dict[str, Any]:
    return {"transport": httpx.MockTransport(chat)}


def _lme_file(tmp_path: Path, copies: int) -> Path:
    """The seven smoke questions of LongMemEval, each type once, repeated *copies* times."""
    entries = []
    for copy_number in range(copies):
        for entry in longmemeval_bench._SMOKE_QUESTIONS:
            clone = copy.deepcopy(entry)
            name = entry["question_id"].removesuffix("_abs")
            clone["question_id"] = f"{name}-{copy_number}" + (
                "_abs" if entry["question_id"].endswith("_abs") else ""
            )
            entries.append(clone)
    path = tmp_path / "lme.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def _lme_args(out: Path | None, dataset: Path, *extra: str) -> list[str]:
    base = ["--benchmark", "longmemeval", "--dataset", str(dataset), "--yes", "--rpm", "100000"]
    return [*base, *(["--out", str(out)] if out else []), *extra]


def _selection(out: Path) -> dict[str, Any]:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))["selection"]


# ─── the stratified subset ──────────────────────────────────────────────────


def _plan(path: Path, **options: Any) -> qa_bench.Plan:
    spec = qa_bench.SPECS["longmemeval"]
    arguments = {
        "smoke": False,
        "dataset": path,
        "include_adversarial": False,
        "limit": None,
        "seed": 0,
        "sample_per_type": None,
    }
    return qa_bench.load_plan(spec, **(arguments | options))


def test_the_sample_takes_up_to_n_questions_of_every_type_and_all_of_a_small_type(
    tmp_path: Path,
) -> None:
    path = _lme_file(tmp_path, 4)
    plan = _plan(path, sample_per_type=2)
    per_bucket = Counter(item.bucket for item in plan.items)
    assert per_bucket == {name: 2 for name in longmemeval_bench.QUESTION_TYPES}
    assert plan.selection["rule"] == "per-bucket" and plan.selection["selected"] == 14
    assert plan.selection["available"] == 28 and plan.selection["by_bucket"]["abstention"] == [2, 4]
    everything = _plan(path, sample_per_type=9)
    assert len(everything.items) == 28 and everything.selection["by_bucket"]["multi-session"] == [
        4,
        4,
    ]


def test_the_sample_is_deterministic_for_a_seed_and_independent_of_dataset_order(
    tmp_path: Path,
) -> None:
    path = _lme_file(tmp_path, 6)
    first = _plan(path, sample_per_type=2, seed=7)
    again = _plan(path, sample_per_type=2, seed=7)
    assert [i.id for i in first.items] == [i.id for i in again.items]
    assert first.selection["question_ids_sha256"] == again.selection["question_ids_sha256"]
    other = _plan(path, sample_per_type=2, seed=8)
    assert other.selection["question_ids_sha256"] != first.selection["question_ids_sha256"]
    reversed_path = tmp_path / "reversed.json"
    reversed_path.write_text(
        json.dumps(list(reversed(json.loads(path.read_text(encoding="utf-8"))))), encoding="utf-8"
    )
    flipped = _plan(reversed_path, sample_per_type=2, seed=7)
    assert {i.id for i in flipped.items} == {i.id for i in first.items}
    assert flipped.selection["question_ids_sha256"] == first.selection["question_ids_sha256"]


def test_a_plan_without_a_sample_says_all_and_a_limit_says_limit(tmp_path: Path) -> None:
    path = _lme_file(tmp_path, 2)
    assert _plan(path).selection["rule"] == "all" and _plan(path).selection["seed"] is None
    limited = _plan(path, limit=5, seed=3)
    assert limited.selection["rule"] == "limit" and limited.selection["selected"] == 5


async def test_the_run_ingests_only_the_cases_of_the_sample_and_says_it_is_a_subset(
    tmp_path: Path, endpoint: None, capsys: pytest.CaptureFixture[str]
) -> None:
    path, out, chat = _lme_file(tmp_path, 3), tmp_path / "run", Chat()
    assert (
        await _qa(*_lme_args(out, path, "--sample-per-type", "1"), client_options=_options(chat))
        == 0
    )
    assert len(_qa_store.load_rows(out / "ingest.jsonl")) == 7 and chat.calls[READER] == 7
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["subset"]["per_bucket"] == 1 and summary["subset"]["selected"] == 7
    assert (
        summary["subset"]["available"] == 21
        and "not the whole benchmark" in summary["subset"]["note"]
    )
    text = capsys.readouterr().out
    assert "subset: up to 1 questions of each type (seed 0), 7 of 21 questions" in text
    selection = _selection(out)
    assert selection["question_ids_sha256"] == summary["subset"]["question_ids_sha256"]
    assert len(selection["question_ids_sha256"]) == 64


async def test_resume_refuses_a_changed_rule_a_changed_seed_and_a_removed_sample(
    tmp_path: Path, endpoint: None, capsys: pytest.CaptureFixture[str]
) -> None:
    path, out, chat = _lme_file(tmp_path, 3), tmp_path / "run", Chat()
    options = _options(chat)
    assert (
        await _qa(
            *_lme_args(out, path, "--sample-per-type", "2", "--stages", "ingest"),
            client_options=options,
        )
        == 0
    )
    capsys.readouterr()
    for extra in (
        ["--sample-per-type", "1"],
        ["--sample-per-type", "2", "--seed", "5"],
        [],
        ["--limit", "4"],
    ):
        assert await _qa(*_lme_args(out, path, "--resume", *extra), client_options=options) == 1
        assert re.search(r"the setting 'selection\.\w+' differs", capsys.readouterr().err)
    assert (
        await _qa(
            *_lme_args(out, path, "--resume", "--sample-per-type", "2"), client_options=options
        )
        == 0
    )


async def test_a_sample_and_a_limit_exclude_each_other(
    tmp_path: Path, endpoint: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        await _qa(
            *_lme_args(
                tmp_path / "run", _lme_file(tmp_path, 1), "--sample-per-type", "1", "--limit", "2"
            )
        )
    assert "use --limit or --sample-per-type, not both" in capsys.readouterr().err


# ─── the token ceiling ──────────────────────────────────────────────────────


async def test_the_ceiling_stops_the_dispatch_cleanly_and_a_resume_continues(
    tmp_path: Path, endpoint: None, capsys: pytest.CaptureFixture[str]
) -> None:
    path, out, chat = _lme_file(tmp_path, 1), tmp_path / "run", Chat()
    options = _options(chat)
    base = _lme_args(out, path, "--concurrency", "1")
    assert await _qa(*base, "--max-total-tokens", "350", client_options=options) == 1
    error = capsys.readouterr().err
    assert (
        "read: the token ceiling is reached: 400 tokens recorded against a ceiling of 350" in error
    )
    assert "3 questions were not started" in error and "--resume" in error
    assert "does not count the consolidation" not in error
    assert chat.calls[READER] == 4 and len(_qa_store.load_rows(out / "read.jsonl")) == 4
    assert not (out / "DONE").exists() and not (out / "judge.jsonl").exists()
    assert await _qa(*base, "--resume", "--max-total-tokens", "100000", client_options=options) == 0
    assert chat.calls[READER] == 7 and chat.calls[JUDGE] == 7 and (out / "DONE").exists()


async def test_the_ceiling_counts_every_stage_and_every_earlier_run(
    tmp_path: Path, endpoint: None, capsys: pytest.CaptureFixture[str]
) -> None:
    path, out, chat = _lme_file(tmp_path, 1), tmp_path / "run", Chat()
    options = _options(chat)
    base = _lme_args(out, path, "--concurrency", "1")
    assert await _qa(*base, "--stages", "ingest,recall,read", client_options=options) == 0
    assert (
        await _qa(
            *base,
            "--resume",
            "--stages",
            "judge",
            "--max-total-tokens",
            "1000",
            client_options=options,
        )
        == 1
    )
    error = capsys.readouterr().err
    assert "judge: the token ceiling is reached: 1,000 tokens recorded" in error
    assert chat.calls[JUDGE] == 3
    assert (
        await _qa(
            *base,
            "--resume",
            "--stages",
            "judge",
            "--max-total-tokens",
            "1000",
            client_options=options,
        )
        == 1
    )
    assert chat.calls[JUDGE] == 3
    assert "judge: the token ceiling is reached" in capsys.readouterr().err


async def test_a_ceiling_that_is_never_reached_changes_nothing_and_none_is_no_limit(
    tmp_path: Path, endpoint: None
) -> None:
    path, chat = _lme_file(tmp_path, 1), Chat()
    for name, extra in (("a", []), ("b", ["--max-total-tokens", "1000000"])):
        assert (
            await _qa(*_lme_args(tmp_path / name, path, *extra), client_options=_options(chat)) == 0
        )
    assert (tmp_path / "a" / "summary.json").read_bytes() == (
        tmp_path / "b" / "summary.json"
    ).read_bytes()


async def test_a_resume_may_raise_the_ceiling_without_a_manifest_refusal(
    tmp_path: Path, endpoint: None
) -> None:
    path, out, chat = _lme_file(tmp_path, 1), tmp_path / "run", Chat()
    base = _lme_args(out, path, "--concurrency", "1")
    assert await _qa(*base, "--max-total-tokens", "200", client_options=_options(chat)) == 1
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["throughput"]["max_total_tokens"] == 200
    assert (
        await _qa(*base, "--resume", "--max-total-tokens", "900", client_options=_options(chat))
        == 1
    )
    assert await _qa(*base, "--resume", client_options=_options(chat)) == 0


async def test_each_launch_records_its_ceiling_and_a_changed_or_dropped_one_is_said(
    tmp_path: Path, endpoint: None, capsys: pytest.CaptureFixture[str]
) -> None:
    path, out, chat = _lme_file(tmp_path, 1), tmp_path / "run", Chat()
    base = _lme_args(out, path, "--concurrency", "1")
    assert await _qa(*base, "--max-total-tokens", "200", client_options=_options(chat)) == 1
    assert "token ceiling changes" not in capsys.readouterr().err
    resume = [*base, "--resume"]
    assert await _qa(*resume, "--max-total-tokens", "900", client_options=_options(chat)) == 1
    assert "the token ceiling changes from 200 to 900 on resume" in capsys.readouterr().err
    assert await _qa(*resume, "--max-total-tokens", "900", client_options=_options(chat)) == 1
    assert "token ceiling changes" not in capsys.readouterr().err
    assert await _qa(*resume, client_options=_options(chat)) == 0
    assert "the token ceiling changes from 900 to no ceiling on resume" in capsys.readouterr().err
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["throughput"]["ceiling_history"] == [200, 900, 900, None]


async def test_the_ceiling_note_for_a_consolidated_run_names_what_it_cannot_count(
    qa_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with AnthropicStub(known_key=KEY) as stub:
        for name, value in {
            "MEMTRUNK_QA_BASE_URL": stub.url,
            "MEMTRUNK_QA_API_KEY": KEY,
            "MEMTRUNK_QA_READER_MODEL": READER,
            "MEMTRUNK_QA_JUDGE_MODEL": JUDGE,
            "MEMTRUNK_QA_PROTOCOL": "anthropic",
        }.items():
            monkeypatch.setenv(name, value)
        argv = _lme_args(
            tmp_path / "run", _lme_file(tmp_path, 1), "--consolidate", "--concurrency", "1"
        )
        assert await _qa(*argv, "--max-total-tokens", "300") == 1
    error = capsys.readouterr().err
    assert "--max-total-tokens does not count the consolidation calls" in error
    assert (
        "The ceiling does not count the consolidation calls: use a limit on the key too." in error
    )


# ─── the smoke summary and run_qa.sh ────────────────────────────────────────


async def test_the_raw_smoke_summary_is_still_byte_identical_on_two_runs(
    tmp_path: Path, qa_env: None
) -> None:
    for benchmark in ("longmemeval", "locomo"):
        outs = [tmp_path / f"{benchmark}-{n}" for n in (1, 2)]
        for out in outs:
            assert await _qa("--benchmark", benchmark, "--smoke", "--out", str(out)) == 0
        assert (outs[0] / "summary.json").read_bytes() == (outs[1] / "summary.json").read_bytes()
        summary = json.loads((outs[0] / "summary.json").read_text(encoding="utf-8"))
        assert "subset" not in summary and summary["smoke"] is True


@pytest.mark.parametrize("option", ["--preflight", "--estimate", "--grid", "--from-run"])
def test_run_qa_refuses_the_options_that_run_no_stage(tmp_path: Path, option: str) -> None:
    run_dir = tmp_path / "run"
    result = subprocess.run(
        ["bash", str(RUN_QA), str(run_dir), "--benchmark", "locomo", "--smoke", option],
        env={k: v for k, v in os.environ.items() if not k.startswith("MEMTRUNK_QA_")},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 2 and f"{option} runs no stage" in result.stderr
    assert not (run_dir / "run_qa.log").exists() and not (run_dir / "DONE").exists()


def test_run_qa_passes_the_new_options_to_every_stage(tmp_path: Path) -> None:
    run_dir, log = tmp_path / "run", tmp_path / "stub.log"
    stub = tmp_path / "stub-python"
    stub.write_text('#!/usr/bin/env bash\necho "$*" >> "${QA_STUB_LOG}"\n', encoding="utf-8")
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMTRUNK_QA_")}
    env |= {"MEMTRUNK_QA_PYTHON": str(stub), "QA_STUB_LOG": str(log), "MEMTRUNK_QA_DETACHED": "1"}
    options = [
        "--consolidate",
        "--sample-per-type",
        "3",
        "--max-total-tokens",
        "99",
        "--require-preflight",
    ]
    result = subprocess.run(
        ["bash", str(RUN_QA), str(run_dir), "--benchmark", "locomo", "--smoke", *options],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5 and all(" ".join(options) in line for line in lines)
    assert (run_dir / "DONE").exists()


def test_the_qa_llm_module_still_has_no_option_for_a_key_on_the_command_line() -> None:
    assert not [o for o in qa_bench._parser()._option_string_actions if "key" in o or "header" in o]
    assert _qa_llm.EXTRA_HEADERS_NAME == "EXTRA_HEADERS"


def test_run_qa_makes_the_runner_refuse_a_shortened_from_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMTRUNK_QA_")}
    env |= {"MEMTRUNK_QA_PYTHON": sys.executable, "MEMTRUNK_QA_DETACHED": "1"}
    result = subprocess.run(
        ["bash", str(RUN_QA), str(run_dir), "--benchmark", "locomo", "--smoke", "--from", "x"],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode != 0 and not (run_dir / "DONE").exists()
    log = (
        (run_dir / "run_qa.log").read_text(encoding="utf-8")
        if (run_dir / "run_qa.log").exists()
        else ""
    )
    assert "run them directly (MEMTRUNK_QA_VIA_SHELL is set)" in result.stderr + log
