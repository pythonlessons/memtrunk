"""The public question-answer runner: stages, resume, the chat client, the judge and the metrics.

``memtrunk_benchmarks`` lives beside ``memory/`` in the repository root and is installed with it
(``uv pip install -e ..`` from ``memory/``); a ``memory/`` lifted out on its own skips this file.
No test reaches a real endpoint. The chat client runs over ``httpx.MockTransport`` and no test
sleeps: each client gets a fake clock and a fake sleep.
"""

from __future__ import annotations

import ast
import dataclasses
import getpass
import hashlib
import json
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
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
from memtrunk_benchmarks import (  # noqa: E402
    _qa_cost,
    _qa_judge,
    _qa_llm,
    _qa_store,
    locomo_bench,
    qa_bench,
)

KEY = "sk-test-FAKE-0123456789abcdef"
BASE_URL = "https://qa.example.test/v1"
READER, JUDGE = "reader-model", "judge-model"
LME_PINS = {
    "default": "fba020ba3d57982efdc9a937c1c01f897b789a608c7f88e60244121f6505e5bc",
    "temporal-reasoning": "8d33a5fdd83afeeb4592454a965eab43d1fcb2dedc042d1d3892f4254be6c273",
    "knowledge-update": "183a9b3a6197ec620940f610cdc1207201ec98c1113dd633ea685cfc322fafac",
    "single-session-preference": "741ee3bcbea7ff5e8ed359acef61d2f8ded3de021bbcff6ee13de455f2e2aa9b",
    "abstention": "5c0b365a1e1d06db36377c735432b56e122ca3c428f89faf61d43a0d5a7e050b",
}
QA_MODULES = (
    "_qa_arms",
    "_qa_consolidate",
    "_qa_cost",
    "_qa_hook",
    "_qa_judge",
    "_qa_llm",
    "_qa_preflight",
    "_qa_render",
    "_qa_selection",
    "_qa_stages",
    "_qa_store",
)
READER_PIN = "bfa67e118369a505bf9b8ee6020e9c98174eecd4255f9dd41eb0498ab763621e"
MEM0_PIN = "62395dd312a631dfd9355026a0b69cc936018274c3198b6365b5c2a5c9bca9e0"


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Offline recall and a clean QA environment. The runner sets MEMORY_* variables itself."""
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def endpoint_env(qa_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_BASE_URL", BASE_URL)
    monkeypatch.setenv("MEMTRUNK_QA_API_KEY", KEY)
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", JUDGE)


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail any socket connection and any use of a real httpx transport. Mock transports pass."""
    attempts: list[str] = []

    def refuse(*args: Any, **kwargs: Any) -> Any:
        attempts.append("network")
        raise AssertionError("the test reached for the network")

    async def refuse_async(*args: Any, **kwargs: Any) -> Any:
        refuse()

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse_async)
    return attempts


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Stub:
    """A chat endpoint. It records each prompt by role and can fail on a chosen reader call."""

    def __init__(
        self,
        *,
        fail_reader_call: int | None = None,
        protocol: str = "openai",
        auth: str = "bearer",
    ) -> None:
        self.prompts: dict[str, list[str]] = {READER: [], JUDGE: []}
        self.fail_reader_call = fail_reader_call
        self.protocol, self.auth = protocol, auth
        self.served: dict[str, str] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        anthropic = self.protocol == "anthropic"
        assert request.url.path == ("/v1/messages" if anthropic else "/v1/chat/completions")
        if self.auth == "bearer":
            assert request.headers["Authorization"] == f"Bearer {KEY}"
            assert "x-api-key" not in request.headers
        else:
            assert request.headers["x-api-key"] == KEY and "Authorization" not in request.headers
        assert ("anthropic-version" in request.headers) is anthropic
        body = json.loads(request.content)
        assert body.get("temperature") == (None if anthropic else 0)
        model, prompt = body["model"], body["messages"][0]["content"]
        if model == READER and len(self.prompts[READER]) + 1 == self.fail_reader_call:
            self.fail_reader_call = None
            return httpx.Response(400, json={"error": {"message": "stub refuses this call"}})
        self.prompts[model].append(prompt)
        text = f"an answer of {len(prompt)} characters"
        if model == JUDGE:
            text = json.dumps({"label": "CORRECT" if len(prompt) % 2 == 0 else "WRONG"})
        reply = _chat_reply(
            self.protocol, text, len(prompt.split()), 3, self.served.get(model, model)
        )
        return httpx.Response(200, json=reply)


def _chat_reply(
    protocol: str, text: str, prompt_tokens: int, completion_tokens: int, model: str = "m"
) -> dict:
    if protocol == "anthropic":
        return {
            "type": "message",
            "model": model,
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens},
        }
    return {
        "model": model,
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


@pytest.fixture(params=["openai", "anthropic"])
def protocol(request: pytest.FixtureRequest) -> str:
    return request.param


def _fresh_engine() -> None:
    reset_settings_caches()
    reset_memory_engine_for_testing()


async def _qa(*argv: str, **options: Any) -> int:
    _fresh_engine()
    return await qa_bench.amain(list(argv), **options)


def _smoke_args(out: Path, benchmark: str, *extra: str) -> list[str]:
    return ["--benchmark", benchmark, "--smoke", "--out", str(out), *extra]


def _locomo_file(tmp_path: Path) -> Path:
    path = tmp_path / "locomo.json"
    path.write_text(json.dumps(locomo_bench._SMOKE_SAMPLES), encoding="utf-8")
    return path


def _real_args(out: Path, dataset: Path, *extra: str) -> list[str]:
    return ["--benchmark", "locomo", "--dataset", str(dataset), "--out", str(out), "--yes", *extra]


def _client_options(stub: Stub, clock: FakeTime) -> dict[str, Any]:
    return {"transport": httpx.MockTransport(stub), "sleep": clock.sleep, "clock": clock.clock}


def _summary(run: Path) -> dict[str, Any]:
    return json.loads((run / "summary.json").read_text(encoding="utf-8"))


async def test_the_network_guard_catches_a_real_transport(no_network: list[str]) -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(AssertionError, match="reached for the network"):
            await client.get("http://127.0.0.1:9/")
    with pytest.raises(AssertionError, match="reached for the network"):
        socket.create_connection(("127.0.0.1", 9))
    assert no_network == ["network", "network"]


# ─── the smoke run ──────────────────────────────────────────────────────────


async def test_qa_smoke_is_offline_and_deterministic(
    tmp_path: Path, qa_env: None, no_network: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    for benchmark, questions in (("longmemeval", 7), ("locomo", 8)):
        outs = [tmp_path / f"{benchmark}-{n}" for n in (1, 2)]
        for out in outs:
            assert await _qa(*_smoke_args(out, benchmark)) == 0
            assert (out / "DONE").exists()
        first, second = (_summary(out) for out in outs)
        assert first == second
        assert (outs[0] / "summary.json").read_bytes() == (outs[1] / "summary.json").read_bytes()
        assert first["smoke"] is True and first["overall"]["questions"] == questions
        assert "not accuracy numbers" in first["note"]
        stages = {p.stem for p in outs[0].glob("*.jsonl")}
        assert stages == {"ingest", "recall", "read", "judge"}
    assert no_network == []
    assert "judge replies not parsed" in capsys.readouterr().out


async def test_a_smoke_run_without_out_leaves_no_run_directory(
    qa_env: None,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    assert await _qa("--benchmark", "locomo", "--smoke") == 0
    assert "locomo (smoke)" in capsys.readouterr().out
    assert not list(tmp_path.glob("memtrunk-qa-*"))


async def test_out_is_required_unless_the_run_is_an_estimate_or_a_smoke_run(
    qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        await qa_bench.amain(["--benchmark", "locomo", "--dataset", str(_locomo_file(tmp_path))])
    assert stopped.value.code == 2 and "--out is required" in capsys.readouterr().err


async def test_the_smoke_summary_reports_totals_categories_and_counts(
    tmp_path: Path, qa_env: None
) -> None:
    assert await _qa(*_smoke_args(tmp_path / "lme", "longmemeval")) == 0
    summary = _summary(tmp_path / "lme")
    assert list(summary["by_question_type"]) == list(qa_bench.longmemeval_bench.QUESTION_TYPES)
    assert all(block["questions"] == 1 for block in summary["by_question_type"].values())
    assert summary["overall"]["accuracy"] == round(summary["overall"]["correct"] / 7, 4)
    assert summary["usage"]["reader"]["calls"] == summary["usage"]["judge"]["calls"] == 7
    assert await _qa(*_smoke_args(tmp_path / "loc", "locomo")) == 0
    locomo = _summary(tmp_path / "loc")
    assert locomo["metric_labels"]["token_f1"] == (
        "token F1 (MemTrunk implementation of the standard definition)"
    )
    assert locomo["metric_labels"]["llm_judge_accuracy"].startswith(
        "LLM judge accuracy (Mem0 harness prompt, commit "
    )
    assert {"questions", "correct", "llm_judge_accuracy", "token_f1"} <= locomo["overall"].keys()
    assert locomo["excluded"] == {"adversarial": 2}


async def test_locomo_adversarial_category_is_excluded_by_default(
    tmp_path: Path, qa_env: None
) -> None:
    spec = qa_bench.SPECS["locomo"]
    options = {"smoke": True, "dataset": None, "limit": None, "seed": 0}
    default = qa_bench.load_plan(spec, include_adversarial=False, **options)
    included = qa_bench.load_plan(spec, include_adversarial=True, **options)
    assert len(default.items) == 8 and default.excluded == 2
    assert "adversarial" not in {item.bucket for item in default.items}
    assert len(included.items) == 10 and included.excluded == 0
    adversarial = [item for item in included.items if item.bucket == "adversarial"]
    assert len(adversarial) == 2
    assert {item.gold for item in adversarial} == {_qa_judge.ADVERSARIAL_GOLD}
    assert await _qa(*_smoke_args(tmp_path / "off", "locomo")) == 0
    assert "adversarial" not in _summary(tmp_path / "off")["by_category"]
    assert await _qa(*_smoke_args(tmp_path / "on", "locomo", "--include-adversarial")) == 0
    assert _summary(tmp_path / "on")["by_category"]["adversarial"]["questions"] == 2
    assert _summary(tmp_path / "on")["excluded"] == {"adversarial": 0}


def test_longmemeval_abstention_uses_the_abstention_template(tmp_path: Path) -> None:
    entries = [
        {
            "question_id": f"q{n}{'_abs' if abstain else ''}",
            "question_type": kind,
            "question": f"question {n}?",
            "answer": f"gold {n}",
            "question_date": "2023/05/30 (Tue) 23:40",
            "haystack_session_ids": ["s1"],
            "haystack_dates": ["2023/05/20 (Sat) 02:21"],
            "haystack_sessions": [[{"role": "user", "content": "hello"}]],
            "answer_session_ids": ["s1"],
        }
        for n, (kind, abstain) in enumerate(
            [
                ("single-session-user", True),
                ("single-session-user", False),
                ("temporal-reasoning", False),
                ("knowledge-update", False),
                ("single-session-preference", False),
            ]
        )
    ]
    path = tmp_path / "lme.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    spec = qa_bench.SPECS["longmemeval"]
    plan = qa_bench.load_plan(
        spec, smoke=False, dataset=path, include_adversarial=False, limit=None, seed=0
    )
    abstention, *others = plan.items
    assert abstention.bucket == "abstention" and abstention.gold == "gold 0"
    assert abstention.date == "2023/05/30 (Tue) 23:40"
    prompt = spec.judge_prompt(abstention, "I cannot tell.")
    assert prompt == _qa_judge.LME_TEMPLATES["abstention"].format(
        "question 0?", "gold 0", "I cannot tell."
    )
    assert prompt.startswith("I will give you an unanswerable question")
    for item, key in zip(
        others, ("default", "temporal-reasoning", "knowledge-update", "single-session-preference")
    ):
        assert spec.judge_prompt(item, "r") == _qa_judge.LME_TEMPLATES[key].format(
            item.question, item.gold, "r"
        )
        assert "unanswerable" not in spec.judge_prompt(item, "r")


def test_the_reader_gets_the_question_the_date_and_the_recalled_memories() -> None:
    item = qa_bench.Item("id#0", "case", "bucket", "What is it?", "gold", "2023/05/30 (Tue) 23:40")
    memories = [
        {"session": "s1", "content": "[when] user: first"},
        {"session": "s2", "content": "[x] a: b"},
    ]
    prompt = qa_bench.reader_prompt(item, memories)
    assert "Question date: 2023/05/30 (Tue) 23:40\nQuestion: What is it?" in prompt
    assert prompt.endswith("Recalled memories:\n[when] user: first\n[x] a: b\n\nAnswer:")
    undated = qa_bench.reader_prompt(dataclasses.replace(item, date=None), [])
    assert "Question date" not in undated and "(no memory was recalled)" in undated


# ─── the run directory, rows and resume ─────────────────────────────────────


def test_each_row_is_one_write_then_flush_and_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    monkeypatch.setattr(os, "fsync", synced.append)
    with _qa_store.RunDir(tmp_path / "run") as run:
        for n in range(3):
            run.append("read", {"id": f"q{n}", "answer": "é"})
            on_disk = (tmp_path / "run" / "read.jsonl").read_bytes()
            assert on_disk.endswith(b"\n") and on_disk.count(b"\n") == n + 1
        assert len(synced) == 3
        assert list(run.rows("read")) == ["q0", "q1", "q2"]


async def test_resume_skips_completed_rows(tmp_path: Path, endpoint_env: None) -> None:
    dataset, interrupted, whole = _locomo_file(tmp_path), tmp_path / "a", tmp_path / "b"
    clock = FakeTime()
    first = Stub(fail_reader_call=4)
    options = {"--concurrency": "1"}
    flat = [part for pair in options.items() for part in pair]
    assert (
        await _qa(
            *_real_args(interrupted, dataset, *flat), client_options=_client_options(first, clock)
        )
        == 1
    )
    assert len(_qa_store.load_rows(interrupted / "read.jsonl")) == 3
    assert not (interrupted / "DONE").exists()
    assert len(_qa_store.load_rows(interrupted / "ingest.jsonl")) == 2

    second = Stub()
    resumed = ["--resume", *flat]
    ingested = _qa_store.load_rows(interrupted / "ingest.jsonl")
    assert (
        await _qa(
            *_real_args(interrupted, dataset, *resumed),
            client_options=_client_options(second, clock),
        )
        == 0
    )
    assert _qa_store.load_rows(interrupted / "ingest.jsonl") == ingested
    assert len(second.prompts[READER]) == 5 and len(second.prompts[JUDGE]) == 8
    assert not set(first.prompts[READER]) & set(second.prompts[READER])
    assert len(set(first.prompts[READER] + second.prompts[READER])) == 8
    assert (interrupted / "DONE").exists()

    third = Stub()
    assert (
        await _qa(*_real_args(whole, dataset, *flat), client_options=_client_options(third, clock))
        == 0
    )
    assert _summary(interrupted) == _summary(whole)

    again = Stub()
    assert (
        await _qa(
            *_real_args(interrupted, dataset, *resumed),
            client_options=_client_options(again, clock),
        )
        == 0
    )
    assert again.prompts == {READER: [], JUDGE: []}


async def test_a_run_directory_with_a_run_needs_resume(tmp_path: Path, qa_env: None) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    assert await _qa(*_smoke_args(out, "locomo")) == 1
    assert await _qa(*_smoke_args(out, "locomo", "--resume")) == 0
    assert await _qa(*_smoke_args(out, "locomo", "--resume", "--k", "5")) == 1


async def test_resume_stops_when_a_setting_differs(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--stages", "ingest")) == 0
    capsys.readouterr()
    assert await _qa(*_smoke_args(out, "locomo", "--resume", "--seed", "9")) == 1
    assert "'settings.seed' differs" in capsys.readouterr().err


async def test_a_locomo_run_records_that_it_holds_image_captions(
    tmp_path: Path, qa_env: None
) -> None:
    for benchmark, expected in (("locomo", True), ("longmemeval", None)):
        out = tmp_path / benchmark
        assert await _qa(*_smoke_args(out, benchmark, "--stages", "ingest")) == 0
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["settings"].get("captions") is expected


async def test_resume_refuses_a_run_made_before_image_captions(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--stages", "ingest")) == 0
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["settings"]["captions"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    capsys.readouterr()
    assert await _qa(*_smoke_args(out, "locomo", "--resume")) == 1
    error = capsys.readouterr().err
    assert "has no image captions" in error and "ingest the dataset again" in error
    manifest["settings"]["captions"] = True
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert await _qa(*_smoke_args(out, "locomo", "--resume")) == 0


async def _damaged_run(tmp_path: Path) -> Path:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    return out


async def test_corrupt_row_stops_the_run(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = await _damaged_run(tmp_path)
    path = out / "read.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[2] = lines[2][: len(lines[2]) // 2]
    damaged = "\n".join(lines) + "\n"
    path.write_text(damaged, encoding="utf-8")
    capsys.readouterr()
    assert await _qa(*_smoke_args(out, "locomo", "--resume")) == 1
    error = capsys.readouterr().err
    assert path.name in error and "line 3" in error and "not valid JSON" in error
    assert path.read_text(encoding="utf-8") == damaged


async def test_truncated_last_row_stops_the_run(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = await _damaged_run(tmp_path)
    path = out / "judge.jsonl"
    text = path.read_text(encoding="utf-8")
    count = text.count("\n")
    path.write_text(text[:-1], encoding="utf-8")
    capsys.readouterr()
    assert await _qa(*_smoke_args(out, "locomo", "--resume")) == 1
    error = capsys.readouterr().err
    assert path.name in error and f"line {count}" in error and "no newline" in error
    assert path.read_text(encoding="utf-8") == text[:-1]


def test_a_repeated_or_shapeless_row_stops_the_run(tmp_path: Path) -> None:
    path = tmp_path / "read.jsonl"
    path.write_text('{"id":"a"}\n{"id":"a"}\n', encoding="utf-8")
    with pytest.raises(_qa_store.StoreError, match=r"read.jsonl line 2: the id appears twice"):
        _qa_store.load_rows(path)
    path.write_text('{"id":"a"}\n[1]\n', encoding="utf-8")
    with pytest.raises(_qa_store.StoreError, match=r"line 2: a row must be an object"):
        _qa_store.load_rows(path)
    path.write_text('{"id":"a"}\n\n', encoding="utf-8")
    with pytest.raises(_qa_store.StoreError, match=r"line 2: the line is not valid JSON"):
        _qa_store.load_rows(path)


def test_two_runs_cannot_share_a_run_directory(tmp_path: Path) -> None:
    with _qa_store.RunDir(tmp_path / "run"):
        with pytest.raises(_qa_store.StoreError, match="another run holds"):
            _qa_store.RunDir(tmp_path / "run").__enter__()


# ─── the estimate ───────────────────────────────────────────────────────────


async def test_estimate_makes_no_network_call(
    qa_env: None, no_network: list[str], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert await qa_bench.amain(["--benchmark", "longmemeval", "--smoke", "--estimate"]) == 0
    text = capsys.readouterr().out
    for stage in ("ingest", "recall", "read", "judge"):
        assert f"\n{stage} " in text
    assert "no price given" in text
    priced = ["--price-in", "reader=1", "--price-out", "reader=2", "--price-in", "judge=3"]
    argv = ["--benchmark", "locomo", "--smoke", "--estimate", "--json", *priced]
    assert await qa_bench.amain([*argv, "--price-out", "judge=4"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cost"][0] > 0 and report["stages"]["read"]["cost"][1] > 0
    assert (
        report["stages"]["ingest"]["llm_calls"] == 0 and report["stages"]["read"]["llm_calls"] == 8
    )
    assert await qa_bench.amain([*argv]) == 0
    assert json.loads(capsys.readouterr().out)["cost"] is None
    assert no_network == [] and list(tmp_path.iterdir()) == []


def test_the_estimate_formula() -> None:
    sizes = [_qa_cost.QuestionSize(40, 8, 0, 10, _qa_cost.Range(10, 50))] * 2
    rows = {
        e.stage: e
        for e in _qa_cost.estimate(
            ingest_calls=9,
            questions=sizes,
            reader_template_chars=400,
            judge_template_chars=800,
            reader_max_tokens=100,
            judge_output=_qa_cost.Range(1, 10),
        )
    }
    assert rows["ingest"].memory_calls == 9 and rows["recall"].memory_calls == 2
    assert rows["read"].input == _qa_cost.Range(2 * (110 + 100), 2 * (110 + 500))
    assert rows["read"].output == _qa_cost.Range(2 * 2, 2 * 100)
    assert rows["judge"].input == _qa_cost.Range(2 * (212 + 2), 2 * (212 + 100))
    assert rows["judge"].output == _qa_cost.Range(2, 20)
    cost = _qa_cost.stage_cost(rows["read"], {"reader": (1.0, 2.0), "judge": (None, None)})
    assert cost == pytest.approx((0.000_428, 0.001_62))
    assert _qa_cost.stage_cost(rows["judge"], {"reader": (1.0, 2.0)}) is None


async def test_a_real_run_prints_the_estimate_and_needs_yes(
    tmp_path: Path,
    endpoint_env: None,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, stub = _locomo_file(tmp_path), Stub()
    argv = ["--benchmark", "locomo", "--dataset", str(dataset), "--out", str(tmp_path / "run")]
    options = _client_options(stub, FakeTime())
    assert await _qa(*argv, client_options=options) == 1
    error = capsys.readouterr().err
    assert "estimate" in error and "--yes" in error and "MEMTRUNK_QA_ASSUME_YES" in error
    assert not (tmp_path / "run" / "ingest.jsonl").exists() and stub.prompts == {
        READER: [],
        JUDGE: [],
    }
    monkeypatch.setenv("MEMTRUNK_QA_ASSUME_YES", "1")
    assert await _qa(*argv, "--limit", "2", client_options=options) == 0
    assert len(stub.prompts[READER]) == 2


# ─── the endpoint, the key and the manifest ─────────────────────────────────


def _tree_bytes(root: Path) -> Iterator[tuple[Path, bytes]]:
    for path in root.rglob("*"):
        if path.is_file():
            yield path, path.read_bytes()


async def test_api_key_never_written(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset, out = _locomo_file(tmp_path), tmp_path / "run"
    assert (
        await _qa(*_real_args(out, dataset), client_options=_client_options(Stub(), FakeTime()))
        == 0
    )
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err
    files = list(_tree_bytes(out))
    assert any(path.name == "manifest.json" for path, _ in files)
    assert [path for path, data in files if KEY.encode() in data] == []
    assert KEY not in repr(_qa_llm.load_settings(os.environ))
    assert not [o for o in qa_bench._parser()._option_string_actions if "key" in o]

    echoing = httpx.MockTransport(
        lambda request: httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}})
    )
    failing = tmp_path / "failing"
    assert await _qa(*_real_args(failing, dataset), client_options={"transport": echoing}) == 1
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err and "[redacted]" in captured.err
    assert [p for p, data in _tree_bytes(failing) if KEY.encode() in data] == []


def _key_file(tmp_path: Path, mode: int) -> Path:
    path = tmp_path / "key"
    path.write_text(f"{KEY}\n", encoding="utf-8")
    path.chmod(mode)
    return path


def _file_env(tmp_path: Path, mode: int) -> dict[str, str]:
    return {
        "MEMTRUNK_QA_BASE_URL": BASE_URL,
        "MEMTRUNK_QA_API_KEY_FILE": str(_key_file(tmp_path, mode)),
        "MEMTRUNK_QA_READER_MODEL": "r",
        "MEMTRUNK_QA_JUDGE_MODEL": "j",
    }


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o700, 0o660])
def test_key_file_with_wide_mode_is_refused(tmp_path: Path, mode: int) -> None:
    with pytest.raises(_qa_llm.ConfigError, match="wider than 0600") as caught:
        _qa_llm.load_settings(_file_env(tmp_path, mode))
    assert KEY not in str(caught.value)


@pytest.mark.parametrize("mode", [0o600, 0o400])
def test_key_file_with_a_narrow_mode_is_read(tmp_path: Path, mode: int) -> None:
    assert _qa_llm.load_settings(_file_env(tmp_path, mode)).reader.api_key == KEY


async def test_a_key_file_with_a_wide_mode_stops_the_cli(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("MEMTRUNK_QA_API_KEY")
    monkeypatch.setenv("MEMTRUNK_QA_API_KEY_FILE", str(_key_file(tmp_path, 0o644)))
    assert await _qa(*_real_args(tmp_path / "run", _locomo_file(tmp_path))) == 1
    error = capsys.readouterr().err
    assert "MEMTRUNK_QA_API_KEY_FILE" in error and "0600" in error and KEY not in error
    assert not (tmp_path / "run" / "ingest.jsonl").exists()


def test_the_endpoint_settings_name_what_is_missing_and_what_is_separate() -> None:
    with pytest.raises(_qa_llm.ConfigError) as caught:
        _qa_llm.load_settings({"MEMTRUNK_QA_BASE_URL": BASE_URL})
    assert "MEMTRUNK_QA_API_KEY" in str(caught.value)
    assert "MEMTRUNK_QA_READER_MODEL" in str(caught.value)
    base = {
        "MEMTRUNK_QA_BASE_URL": BASE_URL,
        "MEMTRUNK_QA_API_KEY": KEY,
        "MEMTRUNK_QA_READER_MODEL": "r",
        "MEMTRUNK_QA_JUDGE_MODEL": "j",
    }
    same = _qa_llm.load_settings(base)
    assert same.judge.base_url == BASE_URL and same.judge.api_key == KEY and same.judge.model == "j"
    apart = _qa_llm.load_settings(
        base
        | {
            "MEMTRUNK_QA_JUDGE_BASE_URL": "https://judge.test/v1/",
            "MEMTRUNK_QA_JUDGE_API_KEY": "other",
        }
    )
    assert apart.judge.base_url == "https://judge.test/v1" and apart.judge.api_key == "other"
    with pytest.raises(_qa_llm.ConfigError, match="not both"):
        _qa_llm.load_settings(base | {"MEMTRUNK_QA_API_KEY_FILE": "/nowhere"})
    with pytest.raises(_qa_llm.ConfigError, match="http"):
        _qa_llm.load_settings(base | {"MEMTRUNK_QA_BASE_URL": "ftp://x"})


async def test_manifest_records_hashes_and_no_private_path(
    tmp_path: Path, endpoint_env: None
) -> None:
    dataset, out = _locomo_file(tmp_path), tmp_path / "run"
    assert (
        await _qa(
            *_real_args(out, dataset, "--seed", "7"),
            client_options=_client_options(Stub(), FakeTime()),
        )
        == 0
    )
    text = (out / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(text)
    assert manifest["dataset"] == {
        "name": "locomo.json",
        "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
    }
    assert (
        manifest["reader"]["prompt_sha256"]
        == hashlib.sha256(_qa_llm.READER_PROMPT_V3.encode()).hexdigest()
    )
    assert manifest["judge"]["template_sha256"] == _qa_judge.text_sha256(
        _qa_judge.MEM0_ACCURACY_PROMPT
    )
    assert (manifest["reader"]["model"], manifest["judge"]["model"]) == (READER, JUDGE)
    assert manifest["reader"]["temperature"] == manifest["judge"]["temperature"] == 0
    assert manifest["judge"]["separate_endpoint"] is False
    assert "an unparsed reply counts as wrong" in manifest["judge"]["notes"]
    assert manifest["memory"] == {
        "embedding_provider": "none",
        "embedder_url_set": False,
        "embedder_url_fingerprint": None,
        "reranker_provider": "none",
        "retrieval": "lexical only",
        "consolidation": "off",
        "corpus": "raw turns only",
    }
    assert manifest["corpus_result"] == {"measured": ["raw"], "cases": 2, "digest_rows": 0}
    assert manifest["settings"]["seed"] == 7 and manifest["settings"]["k"] == 150
    assert manifest["versions"]["memtrunk-memory"] != "unknown" and manifest["versions"]["python"]
    assert manifest["timing"]["started_at"] and manifest["timing"]["finished_at"]
    private = [
        str(Path.home()),
        str(tmp_path),
        os.getcwd(),
        socket.gethostname(),
        "qa.example.test",
    ]
    assert not [value for value in private if len(value) > 3 and value in text]
    assert f'"{getpass.getuser()}"' not in text and KEY not in text


# ─── the chat client ────────────────────────────────────────────────────────


def _endpoint(protocol: str = "openai", auth_style: str = "bearer") -> _qa_llm.Endpoint:
    return _qa_llm.Endpoint(BASE_URL, "m", KEY, protocol, auth_style)


def _client(
    handler: Callable[[httpx.Request], httpx.Response],
    clock: FakeTime,
    protocol: str = "openai",
    auth_style: str = "bearer",
    **options: Any,
):
    return _qa_llm.ChatClient(
        dataclasses.replace(
            _endpoint(protocol, auth_style), temperature=0.0 if protocol == "openai" else None
        ),
        transport=httpx.MockTransport(handler),
        clock=clock.clock,
        sleep=clock.sleep,
        **options,
    )


def _scripted(
    *statuses: tuple[int, dict[str, str]], protocol: str = "openai"
) -> tuple[Callable[..., httpx.Response], list[int]]:
    seen: list[int] = []
    ok = _chat_reply(protocol, "hi", 5, 2)

    def handler(request: httpx.Request) -> httpx.Response:
        status, headers = statuses[min(len(seen), len(statuses) - 1)]
        seen.append(status)
        return httpx.Response(
            status, json=ok if status == 200 else {"error": {"message": "no"}}, headers=headers
        )

    return handler, seen


async def test_a_good_reply_carries_text_and_usage(protocol: str) -> None:
    handler, seen = _scripted((200, {}), protocol=protocol)
    async with _client(handler, FakeTime(), protocol) as client:
        reply = await client.complete("prompt", max_tokens=7)
    assert (reply.text, reply.prompt_tokens, reply.completion_tokens) == ("hi", 5, 2) and seen == [
        200
    ]


async def test_retry_after_is_honored(protocol: str) -> None:
    clock = FakeTime()
    handler, seen = _scripted(
        (429, {"Retry-After": "7"}), (503, {"retry-after": "11.5"}), (200, {}), protocol=protocol
    )
    async with _client(handler, clock, protocol) as client:
        assert (await client.complete("p", max_tokens=1)).text == "hi"
    assert seen == [429, 503, 200]
    assert clock.sleeps == [7.0, 11.5]


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_429_and_5xx_retry(status: int, protocol: str) -> None:
    clock = FakeTime()
    handler, seen = _scripted((status, {}), (200, {}), protocol=protocol)
    async with _client(handler, clock, protocol) as client:
        await client.complete("p", max_tokens=1)
    assert seen == [status, 200] and len(clock.sleeps) == 1 and 0 < clock.sleeps[0] <= 1.0


async def test_backoff_is_exponential_with_jitter_and_bounded() -> None:
    clock = FakeTime()
    handler, seen = _scripted(*[(503, {})] * 6, (200, {}))
    async with _client(handler, clock, base_delay=1.0, max_delay=4.0, max_retries=6) as client:
        await client.complete("p", max_tokens=1)
    caps = [1.0, 2.0, 4.0, 4.0, 4.0, 4.0]
    assert len(clock.sleeps) == 6
    assert all(cap / 2 <= delay <= cap for delay, cap in zip(clock.sleeps, caps, strict=True))
    assert len(set(clock.sleeps[2:])) > 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_client_stops_at_once_on_a_400(status: int, protocol: str) -> None:
    clock = FakeTime()
    handler, seen = _scripted((status, {}), (200, {}), protocol=protocol)
    async with _client(handler, clock, protocol) as client:
        with pytest.raises(_qa_llm.RequestRejected, match=f"HTTP {status}: no"):
            await client.complete("p", max_tokens=1)
    assert seen == [status] and clock.sleeps == []


async def test_a_transport_error_retries_and_a_bad_body_stops() -> None:
    clock, calls = FakeTime(), []

    def flaky(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with _client(flaky, clock) as client:
        assert (await client.complete("p", max_tokens=1)).text == "ok"
    assert len(calls) == 2
    async with _client(lambda r: httpx.Response(200, json={"unexpected": 1}), clock) as client:
        with pytest.raises(_qa_llm.RequestRejected, match="not a chat completion"):
            await client.complete("p", max_tokens=1)


async def test_consecutive_failures_stop_the_dispatch(
    tmp_path: Path, endpoint_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = FakeTime()
    handler, seen = _scripted((503, {}))
    async with _client(handler, clock, max_consecutive_failures=3, max_retries=10) as client:
        with pytest.raises(_qa_llm.EndpointUnavailable, match="3 attempts failed in a row"):
            await client.complete("p", max_tokens=1)
    assert seen == [503] * 3
    handler, seen = _scripted((503, {}))
    async with _client(handler, clock, max_consecutive_failures=9, max_retries=2) as client:
        with pytest.raises(_qa_llm.RetriesExhausted, match="3 attempts"):
            await client.complete("p", max_tokens=1)
    assert seen == [503] * 3

    dead, attempts = _scripted((503, {}))
    options = {"transport": httpx.MockTransport(dead), "sleep": clock.sleep, "clock": clock.clock}
    argv = _real_args(tmp_path / "run", _locomo_file(tmp_path), "--concurrency", "4")
    assert await _qa(*argv, client_options=options | {"max_consecutive_failures": 5}) == 1
    assert "5 attempts failed in a row" in capsys.readouterr().err
    assert 5 <= len(attempts) <= 5 + 3  # the other workers' calls in flight
    assert not (tmp_path / "run" / "read.jsonl").exists()


async def test_one_success_resets_the_run_of_failures() -> None:
    clock = FakeTime()
    handler, seen = _scripted((503, {}), (503, {}), (200, {}), (503, {}), (503, {}), (200, {}))
    async with _client(handler, clock, max_consecutive_failures=3) as client:
        await client.complete("p", max_tokens=1)
        await client.complete("p", max_tokens=1)
    assert seen == [503, 503, 200, 503, 503, 200]


async def test_the_rate_ceiling_counts_retries() -> None:
    clock = FakeTime()
    handler, seen = _scripted((503, {}), (200, {}))
    async with _client(handler, clock, rpm=2) as client:
        await client.complete("first", max_tokens=1)
        assert len(clock.sleeps) == 1 and clock.sleeps[0] < 1.0
        await client.complete("second", max_tokens=1)
    assert seen == [503, 200, 200]
    assert len(clock.sleeps) == 2 and 58.0 < clock.sleeps[1] <= 60.0


async def test_a_run_survives_retries_and_the_result_ignores_completion_order(
    tmp_path: Path, endpoint_env: None
) -> None:
    dataset, clock = _locomo_file(tmp_path), FakeTime()
    plain, busy = Stub(), Stub()
    flaky_calls: list[int] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        flaky_calls.append(1)
        if len(flaky_calls) % 3 == 0:
            return httpx.Response(429, headers={"Retry-After": "2"}, json={})
        return busy(request)

    assert (
        await _qa(
            *_real_args(tmp_path / "a", dataset, "--concurrency", "1"),
            client_options=_client_options(plain, clock),
        )
        == 0
    )
    options = {"transport": httpx.MockTransport(flaky), "sleep": clock.sleep, "clock": clock.clock}
    assert (
        await _qa(
            *_real_args(tmp_path / "b", dataset, "--concurrency", "8"), client_options=options
        )
        == 0
    )
    assert _summary(tmp_path / "a") == _summary(tmp_path / "b")
    assert 2.0 in clock.sleeps


# ─── the judge and the metrics ──────────────────────────────────────────────


def test_judge_template_hash_is_pinned() -> None:
    assert set(_qa_judge.LME_TEMPLATES) == set(LME_PINS)
    for name, template in _qa_judge.LME_TEMPLATES.items():
        assert hashlib.sha256(template.encode("utf-8")).hexdigest() == LME_PINS[name], name
    assert hashlib.sha256(_qa_judge.MEM0_ACCURACY_PROMPT.encode("utf-8")).hexdigest() == MEM0_PIN
    assert hashlib.sha256(_qa_llm.READER_PROMPT.encode("utf-8")).hexdigest() == READER_PIN
    assert _qa_judge.LME_COMMIT == "9e0b455f4ef0e2ab8f2e582289761153549043fc"
    assert _qa_judge.MEM0_COMMIT == "aae5989e78a6188b3b047c104d960c9ad0927e75"


def test_the_templates_keep_their_placeholders_and_the_upstream_rule_for_correct() -> None:
    for template in _qa_judge.LME_TEMPLATES.values():
        assert template.count("{}") == 3
    assert _qa_judge.MEM0_ACCURACY_PROMPT.count("{question}") == 1
    assert _qa_judge.parse_lme_verdict(" Yes.") and _qa_judge.parse_lme_verdict("YES")
    assert not _qa_judge.parse_lme_verdict("no") and not _qa_judge.parse_lme_verdict("")
    assert _qa_judge.parse_lme_verdict("the answer is not yes or no, but yes")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"label": "CORRECT"}', True),
        ('The same date.\n```json\n{"label": "WRONG"}\n```', False),
        ('{"label": "INCORRECT"}', None),
        ("CORRECT", None),
        ('{"label": 1}', None),
        ("{not json}", None),
    ],
)
def test_the_mem0_verdict_parser(reply: str, expected: bool | None) -> None:
    assert _qa_judge.parse_mem0_verdict(reply) is expected


async def test_an_unparsed_verdict_counts_as_wrong_and_is_reported(
    tmp_path: Path, endpoint_env: None
) -> None:
    class Muddled(Stub):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            response = super().__call__(request)
            if json.loads(request.content)["model"] == JUDGE:
                return httpx.Response(200, json={"choices": [{"message": {"content": "maybe"}}]})
            return response

    out = tmp_path / "run"
    stub = Muddled()
    assert (
        await _qa(
            *_real_args(out, _locomo_file(tmp_path)),
            client_options=_client_options(stub, FakeTime()),
        )
        == 0
    )
    summary = _summary(out)
    assert summary["judge_unparsed"] == 8 and summary["overall"]["correct"] == 0
    assert summary["overall"]["llm_judge_accuracy"] == 0.0


def test_token_f1_matches_hand_computed_cases() -> None:
    f1 = _qa_judge.token_f1
    assert f1("the cat sat", "a cat sat down") == pytest.approx(0.8)
    assert f1("Biscuit.", "biscuit") == 1.0
    assert f1("go go now", "go now now") == pytest.approx(2 / 3)
    assert f1("dogs", "cats") == 0.0
    assert f1("", "") == 1.0 and f1("x", "") == 0.0 and f1("", "x") == 0.0
    assert f1("the a an", "an the") == 1.0
    assert f1("Mr. Smith's car!", "mr smiths car") == 1.0
    assert f1("17 June 2023", "17 June") == pytest.approx(0.8)
    assert f1("sourdough bread", "bread") == pytest.approx(2 / 3)
    assert _qa_judge.normalize("  The U.S. -- “Quoted” text ") == ["us", "quoted", "text"]


def test_the_summary_orders_buckets_and_reports_each_count() -> None:
    scored = [
        _qa_judge.Scored("b", True, 1.0),
        _qa_judge.Scored("a", False, 0.5),
        _qa_judge.Scored("b", False, 0.0),
        _qa_judge.Scored("zeta", True, None),
    ]
    summary = _qa_judge.summarize(scored, buckets=["b", "a"], group_key="by_x", accuracy_key="acc")
    assert list(summary["by_x"]) == ["b", "a", "zeta"]
    assert summary["overall"] == {"questions": 4, "correct": 2, "acc": 0.5, "token_f1": 0.5}
    assert summary["by_x"]["b"] == {"questions": 2, "correct": 1, "acc": 0.5, "token_f1": 0.5}
    assert "token_f1" not in summary["by_x"]["zeta"]


# ─── the import boundary ────────────────────────────────────────────────────


def test_the_qa_modules_import_only_the_standard_library_httpx_and_the_cli_surface() -> None:
    package = Path(memtrunk_benchmarks.__path__[0])
    modules = [package / f"{name}.py" for name in ("qa_bench", *QA_MODULES)]
    allowed_roots = set(sys.stdlib_module_names) | {"httpx", "memtrunk_memory"}
    for module in modules:
        allowed_surface = {"memtrunk_memory.hooks_cli"}
        if module.name == "qa_bench.py":
            allowed_surface.add("memtrunk_memory.api")
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom) and not node.level
                else []
            )
            for name in names:
                assert name.split(".")[0] in allowed_roots, (module.name, name)
                if name.startswith("memtrunk_memory"):
                    assert name in allowed_surface, (module.name, name)


async def test_a_dataset_in_the_wrong_format_stops_before_any_work(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}', encoding="utf-8")
    out = tmp_path / "run"
    assert (
        await _qa("--benchmark", "locomo", "--dataset", str(bad), "--out", str(out), "--yes") == 1
    )
    assert "not in the expected format" in capsys.readouterr().err
    bad.write_text("{truncated", encoding="utf-8")
    assert (
        await _qa("--benchmark", "locomo", "--dataset", str(bad), "--out", str(out), "--yes") == 1
    )
    assert not out.exists()
    missing = tmp_path / "missing.json"
    assert await _qa("--benchmark", "locomo", "--dataset", str(missing), "--out", str(out)) == 1
    assert "--dataset is not a file" in capsys.readouterr().err


# ─── the key, the endpoint URL and the memory settings ──────────────────────


def _base_env() -> dict[str, str]:
    return {
        "MEMTRUNK_QA_BASE_URL": BASE_URL,
        "MEMTRUNK_QA_API_KEY": KEY,
        "MEMTRUNK_QA_READER_MODEL": "r",
        "MEMTRUNK_QA_JUDGE_MODEL": "j",
    }


async def test_an_error_cut_through_the_key_leaks_no_prefix(protocol: str) -> None:
    cut = _qa_llm._DETAIL_CHARS
    for body in (
        {"error": {"message": "x" * (cut - 10) + KEY}},
        {"error": {"message": "x" * (cut - 4) + KEY}},
    ):
        handler = httpx.MockTransport(lambda request, body=body: httpx.Response(400, json=body))
        client = _qa_llm.ChatClient(_endpoint(protocol), transport=handler)
        async with client:
            with pytest.raises(_qa_llm.RequestRejected) as caught:
                await client.complete("p", max_tokens=1)
        assert not [n for n in range(4, len(KEY) + 1) if KEY[:n] in str(caught.value)]
    plain = httpx.MockTransport(lambda request: httpx.Response(400, text="y" * (cut - 6) + KEY))
    async with _qa_llm.ChatClient(_endpoint(protocol), transport=plain) as client:
        with pytest.raises(_qa_llm.RequestRejected) as caught:
            await client.complete("p", max_tokens=1)
    assert not [n for n in range(4, len(KEY) + 1) if KEY[:n] in str(caught.value)]


async def test_a_reply_that_echoes_a_key_is_scrubbed_everywhere(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    protocol: str,
) -> None:
    judge_key = "sk-judge-FAKE-9876543210"
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_API_KEY", judge_key)
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", protocol)
    bodies: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        auth = request.headers["Authorization"]
        if json.loads(request.content)["model"] == READER:
            text = f"I was told {auth}, also {KEY} and {judge_key}"
        else:
            text = '{"label": "CORRECT"} ' + auth
        return httpx.Response(
            200, json=_chat_reply(protocol, text, 1, 1, json.loads(request.content)["model"])
        )

    out = tmp_path / "run"
    options = {"transport": httpx.MockTransport(handler)}
    assert await _qa(*_real_args(out, _locomo_file(tmp_path)), client_options=options) == 0
    captured = capsys.readouterr()
    assert len(bodies) == 16
    for secret in (KEY, judge_key):
        assert secret not in captured.out + captured.err
        assert [b for b in bodies if secret.encode() in b] == []
        assert [p for p, data in _tree_bytes(out) if secret.encode() in data] == []
    answers = _qa_store.load_rows(out / "read.jsonl")
    assert all("[redacted]" in row["answer"] for row in answers.values())
    assert all(
        "[redacted]" in row["verdict"] for row in _qa_store.load_rows(out / "judge.jsonl").values()
    )
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["judge"][
        "separate_endpoint"
    ]


def test_a_judge_url_that_differs_from_the_reader_url_needs_its_own_key() -> None:
    env = _base_env() | {"MEMTRUNK_QA_JUDGE_BASE_URL": "https://judge.test/v1"}
    with pytest.raises(_qa_llm.ConfigError) as caught:
        _qa_llm.load_settings(env)
    text = str(caught.value)
    assert "MEMTRUNK_QA_JUDGE_BASE_URL differs from MEMTRUNK_QA_BASE_URL" in text
    assert "the judge needs its own key" in text and "another host" not in text
    assert "MEMTRUNK_QA_JUDGE_API_KEY" in text and "MEMTRUNK_QA_JUDGE_API_KEY_FILE" in text
    assert KEY not in text
    same = _qa_llm.load_settings(_base_env() | {"MEMTRUNK_QA_JUDGE_BASE_URL": BASE_URL + "/"})
    assert same.judge.api_key == KEY and same.judge.base_url == BASE_URL
    own = _qa_llm.load_settings(env | {"MEMTRUNK_QA_JUDGE_API_KEY": "judge-key"})
    assert own.judge.api_key == "judge-key" and own.reader.api_key == KEY


@pytest.mark.parametrize(
    "judge_url",
    [
        "https://QA.example.test/v1",
        "https://qa.example.test:8443/v1",
        "https://qa.example.test/v2",
        "http://qa.example.test/v1",
    ],
)
def test_the_judge_url_message_does_not_claim_another_host_for_the_same_host(
    judge_url: str,
) -> None:
    env = _base_env() | {"MEMTRUNK_QA_JUDGE_BASE_URL": judge_url, "MEMTRUNK_QA_ALLOW_HTTP": "1"}
    with pytest.raises(_qa_llm.ConfigError, match="the judge needs its own key") as caught:
        _qa_llm.load_settings(env)
    assert "another host" not in str(caught.value)


def test_a_judge_key_file_counts_as_the_judge_key(tmp_path: Path) -> None:
    file = tmp_path / "judge-key"
    file.write_text("judge-key\n", encoding="utf-8")
    file.chmod(0o600)
    env = _base_env() | {
        "MEMTRUNK_QA_JUDGE_BASE_URL": "https://judge.test/v1",
        "MEMTRUNK_QA_JUDGE_API_KEY_FILE": str(file),
    }
    assert _qa_llm.load_settings(env).judge.api_key == "judge-key"


@pytest.mark.parametrize(
    "url",
    ["http://qa.example.test/v1", "http://10.0.0.5:8000/v1", "http://localhost.evil.test/v1"],
)
def test_http_to_a_remote_host_is_refused_for_both_endpoints(url: str) -> None:
    with pytest.raises(_qa_llm.ConfigError, match="clear text") as caught:
        _qa_llm.load_settings(_base_env() | {"MEMTRUNK_QA_BASE_URL": url})
    assert "MEMTRUNK_QA_BASE_URL" in str(caught.value) and KEY not in str(caught.value)
    judge = _base_env() | {"MEMTRUNK_QA_JUDGE_BASE_URL": url, "MEMTRUNK_QA_JUDGE_API_KEY": "k2"}
    with pytest.raises(_qa_llm.ConfigError, match="MEMTRUNK_QA_JUDGE_BASE_URL.*clear text"):
        _qa_llm.load_settings(judge)
    allowed = {"MEMTRUNK_QA_ALLOW_HTTP": "1"}
    assert _qa_llm.load_settings(_base_env() | {"MEMTRUNK_QA_BASE_URL": url} | allowed)
    assert _qa_llm.load_settings(judge | allowed).judge.base_url == url


@pytest.mark.parametrize(
    "url", ["http://localhost:8000/v1", "http://127.0.0.1:18101/v1", "http://[::1]:8000/v1"]
)
def test_http_to_a_loopback_host_is_allowed(url: str) -> None:
    assert _qa_llm.load_settings(_base_env() | {"MEMTRUNK_QA_BASE_URL": url}).reader.base_url == url


@pytest.mark.parametrize(
    "url",
    [
        "https://qa.example.test:99999/v1",
        "https://",
        "https://u:p@qa.example.test/v1",
        "https://x:ab/v1",
    ],
)
def test_an_unusable_base_url_is_a_config_error(url: str) -> None:
    with pytest.raises(_qa_llm.ConfigError):
        _qa_llm.load_settings(_base_env() | {"MEMTRUNK_QA_BASE_URL": url})


def test_http_needs_the_allow_variable_to_be_exactly_one() -> None:
    env = _base_env() | {"MEMTRUNK_QA_BASE_URL": "http://qa.example.test/v1"}
    with pytest.raises(_qa_llm.ConfigError):
        _qa_llm.load_settings(env | {"MEMTRUNK_QA_ALLOW_HTTP": "yes"})


async def test_a_bad_port_gives_one_error_line_and_no_traceback(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_BASE_URL", "https://qa.example.test:99999/v1")
    assert await _qa(*_real_args(tmp_path / "run", _locomo_file(tmp_path))) == 1
    error = capsys.readouterr().err.strip().splitlines()
    assert error[-1].startswith("error: ") and "Traceback" not in "".join(error)
    assert not (tmp_path / "run" / "ingest.jsonl").exists()


async def test_an_unknown_question_type_gives_one_error_line(
    tmp_path: Path, qa_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = {
        "question_id": "q1",
        "question_type": "weird-type",
        "question": "q?",
        "answer": "a",
        "question_date": "2023/05/30 (Tue) 23:40",
        "haystack_session_ids": ["s1"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21"],
        "haystack_sessions": [[{"role": "user", "content": "hello"}]],
        "answer_session_ids": ["s1"],
    }
    path = tmp_path / "lme.json"
    path.write_text(json.dumps([entry]), encoding="utf-8")
    argv = ["--benchmark", "longmemeval", "--dataset", str(path), "--out", str(tmp_path / "run")]
    assert await _qa(*argv, "--yes") == 1
    error = capsys.readouterr().err
    assert "weird-type" in error and "Traceback" not in error
    assert not (tmp_path / "run").exists()


async def test_the_client_does_not_follow_a_redirect_to_another_host() -> None:
    hits: dict[str, int] = {"qa.example.test": 0, "other.example.test": 0}
    other_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits[request.url.host] += 1
        if request.url.host == "other.example.test":
            other_auth.append(request.headers.get("Authorization"))
            return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})
        return httpx.Response(
            307, headers={"Location": "https://other.example.test/v1/chat/completions"}
        )

    async with _client(handler, FakeTime()) as client:
        with pytest.raises(_qa_llm.RequestRejected, match="HTTP 307"):
            await client.complete("p", max_tokens=1)
    assert hits == {"qa.example.test": 1, "other.example.test": 0} and other_auth == []


def test_the_memory_settings_in_the_manifest_never_hold_the_embedder_url(
    qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MEMORY_EMBEDDING_PROVIDER")
    monkeypatch.delenv("MEMORY_RERANKER_PROVIDER")
    bare = qa_bench._memory_settings(False, None)
    assert bare["embedding_provider"] == "remote" and bare["embedder_url_set"] is False
    assert bare["retrieval"] == "lexical only" and bare["consolidation"] == "off"
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", "http://embedder.test:8082")
    withurl = qa_bench._memory_settings(False, KEY_32)
    assert (
        withurl["embedder_url_set"] is True
        and "lexical only when it does not" in withurl["retrieval"]
    )
    assert "embedder.test" not in json.dumps(withurl)
    assert qa_bench._memory_settings(True, None)["retrieval"] == "lexical only"


async def test_resume_stops_when_a_memory_setting_differs(
    tmp_path: Path,
    qa_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, out = _locomo_file(tmp_path), tmp_path / "run"
    stub = Stub()
    options = _client_options(stub, FakeTime())
    monkeypatch.setenv("MEMTRUNK_QA_BASE_URL", BASE_URL)
    monkeypatch.setenv("MEMTRUNK_QA_API_KEY", KEY)
    monkeypatch.setenv("MEMTRUNK_QA_READER_MODEL", READER)
    monkeypatch.setenv("MEMTRUNK_QA_JUDGE_MODEL", JUDGE)
    stages = ("--stages", "ingest")
    assert await _qa(*_real_args(out, dataset, *stages), client_options=options) == 0
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    capsys.readouterr()
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    assert "'memory.embedding_provider' differs" in capsys.readouterr().err
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    assert "'memory.reranker_provider' differs" in capsys.readouterr().err


URL_A, URL_B = "http://embedder-a.test:8082", "http://embedder-b.test:8082"
KEY_32 = bytes(range(32))
OTHER_KEY = bytes(reversed(range(32)))


def test_the_embedder_url_fingerprint_is_keyed_stable_and_holds_no_url() -> None:
    def fingerprint(env: dict[str, str], key: bytes = KEY_32) -> str | None:
        return qa_bench.embedder_url_fingerprint(env, key)

    assert fingerprint({}) is None
    assert fingerprint({"MEMORY_EMBEDDER_URL": "", "MEMORY_EMBEDDER_URL_2": "  "}) is None
    first = fingerprint({"MEMORY_EMBEDDER_URL": URL_A})
    assert first is not None and re.fullmatch(r"[0-9a-f]{16}", first)
    assert first == fingerprint({"MEMORY_EMBEDDER_URL": URL_A})
    assert first == fingerprint({"MEMORY_EMBEDDER_URL": f" {URL_A}// "})
    assert first != fingerprint({"MEMORY_EMBEDDER_URL": URL_B})
    assert first != fingerprint({"MEMORY_EMBEDDER_URL": URL_A}, OTHER_KEY)
    assert first != fingerprint({"MEMORY_EMBEDDER_URL_2": URL_A})
    assert first != fingerprint({"MEMORY_EMBEDDER_URL": URL_A, "MEMORY_EMBEDDER_URL_3": URL_B})
    assert first != fingerprint({"MEMORY_EMBEDDER_URL": URL_A.upper()})
    split = fingerprint({"MEMORY_EMBEDDER_URL": "http://a/x", "MEMORY_EMBEDDER_URL_2": "y"})
    joined = fingerprint({"MEMORY_EMBEDDER_URL": "http://a/x\ny"})
    assert split != joined


def test_the_fingerprint_cannot_be_rebuilt_from_a_guessed_url() -> None:
    fingerprint = qa_bench.embedder_url_fingerprint({"MEMORY_EMBEDDER_URL": URL_A}, KEY_32)
    unkeyed = [
        hashlib.sha256(text.encode()).hexdigest()[:16]
        for text in (
            URL_A,
            "\n".join(["memtrunk-qa-embedder-urls-v1", f"MEMORY_EMBEDDER_URL={URL_A}"]),
            json.dumps([URL_A, "", ""]),
        )
    ]
    assert fingerprint not in unkeyed


def test_the_manifest_carries_the_fingerprint_only_outside_a_smoke_run(
    qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", URL_A)
    real = qa_bench._memory_settings(False, KEY_32)
    assert real["embedder_url_fingerprint"] == qa_bench.embedder_url_fingerprint(os.environ, KEY_32)
    assert real["embedder_url_set"] is True and URL_A not in json.dumps(real)
    smoke = qa_bench._memory_settings(True, None)
    assert smoke["embedder_url_fingerprint"] is None and smoke["embedder_url_set"] is False


async def _first_run_with_url(
    tmp_path: Path, name: str, url: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, dict[str, Any]]:
    dataset, out = _locomo_file(tmp_path), tmp_path / name
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", url)
    options = _client_options(Stub(), FakeTime())
    assert await _qa(*_real_args(out, dataset, "--stages", "ingest"), client_options=options) == 0
    return dataset, out, options


def _tree_has(root: Path, *needles: bytes) -> list[Path]:
    return [p for p, data in _tree_bytes(root) if any(needle in data for needle in needles)]


async def test_the_key_file_is_private_and_the_fingerprint_is_stable_across_a_resume(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, out, options = await _first_run_with_url(tmp_path, "run", URL_A, monkeypatch)
    key_file = out / qa_bench.KEY_NAME
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    key = bytes.fromhex(key_file.read_text(encoding="ascii").strip())
    assert len(key) == 32
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    stored = manifest["memory"]["embedder_url_fingerprint"]
    assert stored == qa_bench.embedder_url_fingerprint({"MEMORY_EMBEDDER_URL": URL_A}, key)
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", URL_A + "/")
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 0
    assert key_file.read_text(encoding="ascii").strip() == key.hex()
    after = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert after["memory"]["embedder_url_fingerprint"] == stored
    assert _tree_has(out, b"embedder-a", URL_A.encode()) == []


async def test_two_run_directories_give_two_fingerprints_for_the_same_url(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    fingerprints, keys = [], []
    for name in ("run-1", "run-2"):
        _, out, _ = await _first_run_with_url(tmp_path, name, URL_A, monkeypatch)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        fingerprints.append(manifest["memory"]["embedder_url_fingerprint"])
        keys.append((out / qa_bench.KEY_NAME).read_text(encoding="ascii"))
    assert keys[0] != keys[1] and fingerprints[0] != fingerprints[1]
    unkeyed = hashlib.sha256(URL_A.encode()).hexdigest()[:16]
    assert unkeyed not in fingerprints


async def test_resume_stops_when_the_embedder_url_changes_and_names_no_url(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, out, options = await _first_run_with_url(tmp_path, "run", URL_A, monkeypatch)
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", URL_B)
    capsys.readouterr()
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    captured = capsys.readouterr()
    assert "'memory.embedder_url_fingerprint' differs" in captured.err
    assert "MEMORY_EMBEDDER_URL" in captured.err
    assert not [t for t in ("embedder-a", "embedder-b", "8082") if t in captured.out + captured.err]
    assert _tree_has(out, b"embedder-a", b"embedder-b") == []


async def test_a_url_added_on_resume_is_refused_and_leaves_no_key_file(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, out = _locomo_file(tmp_path), tmp_path / "run"
    options = _client_options(Stub(), FakeTime())
    assert await _qa(*_real_args(out, dataset, "--stages", "ingest"), client_options=options) == 0
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", URL_A)
    capsys.readouterr()
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    assert "'memory.embedder_url_fingerprint' differs" in capsys.readouterr().err
    assert not (out / qa_bench.KEY_NAME).exists()


async def test_resume_stops_when_the_key_file_is_missing(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, out, options = await _first_run_with_url(tmp_path, "run", URL_A, monkeypatch)
    (out / qa_bench.KEY_NAME).rename(tmp_path / "moved.key")
    capsys.readouterr()
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    error = capsys.readouterr().err
    assert f"{qa_bench.KEY_NAME} is missing" in error and "embedder-a" not in error
    assert not (out / qa_bench.KEY_NAME).exists()


async def test_resume_stops_on_a_run_directory_of_another_runner_version(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, out, options = await _first_run_with_url(tmp_path, "run", URL_A, monkeypatch)
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["schema"] = 1
    manifest["memory"]["embedder_url_fingerprint"] = hashlib.sha256(URL_A.encode()).hexdigest()[:16]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (out / qa_bench.KEY_NAME).rename(tmp_path / "moved.key")
    capsys.readouterr()
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    assert "comes from another runner version" in capsys.readouterr().err


async def test_a_smoke_run_makes_no_key_file_and_a_fixed_manifest(
    tmp_path: Path, qa_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", URL_A)
    manifests = []
    for name in ("smoke-1", "smoke-2"):
        out = tmp_path / name
        assert await _qa(*_smoke_args(out, "locomo")) == 0
        assert not (out / qa_bench.KEY_NAME).exists()
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        manifests.append(manifest["memory"])
    assert manifests[0] == manifests[1]
    assert manifests[0]["embedder_url_fingerprint"] is None


RUN_QA = Path(memtrunk_benchmarks.__file__).parent / "run_qa.sh"
STUB_PYTHON = """#!/usr/bin/env bash
echo "$*" >> "${QA_STUB_LOG}"
case "$*" in
  *"--stages ingest"*) if [ -n "${QA_STUB_GATE:-}" ]; then read -r _ < "${QA_STUB_GATE}"; fi ;;
  *"--stages report"*) if [ -n "${QA_STUB_DONE:-}" ]; then echo done > "${QA_STUB_DONE}"; fi ;;
esac
"""
LOCK_HARNESS = """set -euo pipefail
source "$1"
kill() { builtin kill "$@"; local rc=$?; sleep 0.1; return $rc; }
lock="$2/.run_qa.lock"
read -r _
verdict=WON
message=$(take_lock) || verdict=LOST
echo "${verdict}|$$|${message}"
read -r _
"""


def _dead_pid() -> int:
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    return finished.pid


def _stub_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    stub = tmp_path / "stub-python"
    stub.write_text(STUB_PYTHON, encoding="utf-8")
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMTRUNK_QA_")}
    return (
        env | {"MEMTRUNK_QA_PYTHON": str(stub), "QA_STUB_LOG": str(tmp_path / "stub.log")} | extra
    )


def _stub_stages(tmp_path: Path) -> list[str]:
    log = tmp_path / "stub.log"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return [line.split("--stages ")[1].split()[0] for line in lines]


def _spawn(argv: list[str], env: dict[str, str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        argv,
        env=env,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def _send(process: subprocess.Popen[str], line: str) -> None:
    assert process.stdin is not None
    process.stdin.write(line + "\n")
    process.stdin.flush()


def _first_line(process: subprocess.Popen[str]) -> str:
    assert process.stdout is not None
    return process.stdout.readline().strip()


def test_one_starter_takes_over_a_stale_chain_lock(tmp_path: Path) -> None:
    harness = tmp_path / "harness.sh"
    harness.write_text(LOCK_HARNESS, encoding="utf-8")
    starters, stale = 6, _dead_pid()
    for round_number in range(8):
        run_dir = tmp_path / f"round-{round_number}"
        run_dir.mkdir()
        lock = run_dir / ".run_qa.lock"
        lock.symlink_to(str(stale))
        argv = ["bash", str(harness), str(RUN_QA), str(run_dir)]
        processes = [_spawn(argv, dict(os.environ)) for _ in range(starters)]
        try:
            for process in processes:
                _send(process, "go")
            verdicts = [_first_line(process).split("|", 2) for process in processes]
            winners = [pid for verdict, pid, _ in verdicts if verdict == "WON"]
            losers = [rest for verdict, _, rest in verdicts if verdict == "LOST"]
            assert len(winners) == 1 and len(losers) == starters - 1
            assert all("holds this run directory" in message for message in losers)
            assert all("if that process is not a chain of this run, remove" in m for m in losers)
            assert os.readlink(lock) == winners[0]
            assert sorted(p.name for p in run_dir.iterdir()) == [".run_qa.lock"]
        finally:
            for process in processes:
                _send(process, "release")
            for process in processes:
                process.communicate(timeout=30)


def test_a_chain_lock_of_a_live_process_is_never_replaced(tmp_path: Path) -> None:
    holder = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=-1)
    harness = tmp_path / "harness.sh"
    harness.write_text(LOCK_HARNESS, encoding="utf-8")
    lock = tmp_path / ".run_qa.lock"
    lock.symlink_to(str(holder.pid))
    argv = ["bash", str(harness), str(RUN_QA), str(tmp_path)]
    process = _spawn(argv, dict(os.environ))
    try:
        _send(process, "go")
        verdict, _, message = _first_line(process).split("|", 2)
        assert verdict == "LOST" and f"process {holder.pid}" in message
        assert f"remove {lock} and run the same command again" in message
        assert os.readlink(lock) == str(holder.pid)
    finally:
        _send(process, "release")
        process.communicate(timeout=30)
        holder.communicate(timeout=30)


def test_two_chains_started_together_on_a_stale_lock_run_the_stages_once(tmp_path: Path) -> None:
    run_dir, gate = tmp_path / "run", tmp_path / "gate"
    run_dir.mkdir()
    os.mkfifo(gate)
    (run_dir / ".run_qa.lock").symlink_to(str(_dead_pid()))
    env = _stub_env(tmp_path, MEMTRUNK_QA_DETACHED="1", QA_STUB_GATE=str(gate))
    wait_for_go = 'read -r _; exec bash "$@"'
    argv = ["bash", "-c", wait_for_go, "chain", str(RUN_QA), str(run_dir), "--benchmark", "locomo"]
    chains = [_spawn(argv + ["--smoke"], env) for _ in range(2)]
    try:
        for chain in chains:
            _send(chain, "go")
        first = [_first_line(chain) for chain in chains]
        running = [line for line in first if "stage ingest" in line]
        refused = [line for line in first if "holds this run directory" in line]
        assert len(running) == 1 and len(refused) == 1
        with open(gate, "w", encoding="utf-8") as opened:
            opened.write("go\n")
    finally:
        for chain in chains:
            chain.communicate(timeout=60)
    assert sorted(chain.returncode for chain in chains) == [0, 1]
    assert _stub_stages(tmp_path) == ["ingest", "recall", "read", "judge", "report"]
    assert (run_dir / "DONE").exists() and not (run_dir / ".run_qa.lock").exists()


def test_a_start_on_a_held_run_directory_says_so_and_does_not_detach(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    holder = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=-1)
    (run_dir / ".run_qa.lock").symlink_to(str(holder.pid))
    try:
        result = subprocess.run(
            ["bash", str(RUN_QA), str(run_dir), "--benchmark", "locomo", "--smoke"],
            env=_stub_env(tmp_path),
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        holder.communicate(timeout=30)
    assert result.returncode == 1
    assert f"another chain (process {holder.pid}) holds this run directory" in result.stderr
    assert f"remove {run_dir / '.run_qa.lock'} and run the same command again" in result.stderr
    assert "started" not in result.stdout.replace("not started", "")
    assert not (run_dir / "run_qa.log").exists() and _stub_stages(tmp_path) == []


def test_a_start_with_a_leftover_claim_file_says_so_and_does_not_detach(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stale, dead_claimer = _dead_pid(), _dead_pid()
    (run_dir / ".run_qa.lock").symlink_to(str(stale))
    claim = run_dir / f".run_qa.lock.evict.{stale}"
    claim.symlink_to(str(dead_claimer))
    result = subprocess.run(
        ["bash", str(RUN_QA), str(run_dir), "--benchmark", "locomo", "--smoke"],
        env=_stub_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1 and result.stdout == ""
    assert f"a chain that died left {claim}: remove it and run the same command again" in (
        result.stderr
    )
    assert not (run_dir / "run_qa.log").exists() and _stub_stages(tmp_path) == []
    assert os.readlink(run_dir / ".run_qa.lock") == str(stale)


def test_a_start_on_a_stale_lock_detaches_and_the_chain_runs(tmp_path: Path) -> None:
    run_dir, done = tmp_path / "run", tmp_path / "done"
    run_dir.mkdir()
    os.mkfifo(done)
    (run_dir / ".run_qa.lock").symlink_to(str(_dead_pid()))
    result = subprocess.run(
        ["bash", str(RUN_QA), str(run_dir), "--benchmark", "locomo", "--smoke"],
        env=_stub_env(tmp_path, QA_STUB_DONE=str(done)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0 and "started in a new session" in result.stdout
    with open(done, encoding="utf-8") as reader:
        assert reader.readline().strip() == "done"
    assert _stub_stages(tmp_path) == ["ingest", "recall", "read", "judge", "report"]


def test_a_chain_removes_its_own_lock_and_leaves_another_one(tmp_path: Path) -> None:
    lock = tmp_path / ".run_qa.lock"
    script = f'source "{RUN_QA}"; lock="{lock}"; ln -s "$1" "{lock}"; release_lock'
    other = subprocess.run(["bash", "-c", script, "chain", "1"], check=True)
    assert other.returncode == 0 and os.readlink(lock) == "1"
    own = f'source "{RUN_QA}"; lock="{lock}"; take_lock >/dev/null; release_lock'
    lock.unlink()
    subprocess.run(["bash", "-c", own], check=True)
    assert not lock.is_symlink()


# ─── the Anthropic messages protocol ────────────────────────────────────────


async def test_each_protocol_posts_its_own_route_headers_and_body(protocol: str) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_chat_reply(protocol, "ok", 1, 1))

    async with _client(handler, FakeTime(), protocol) as client:
        await client.complete("the prompt", max_tokens=33)
    (request,) = seen
    body = json.loads(request.content)
    assert body == {
        "model": "m",
        "max_tokens": 33,
        **({} if protocol == "anthropic" else {"temperature": 0}),
        "messages": [{"role": "user", "content": "the prompt"}],
    }
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    if protocol == "anthropic":
        assert request.url.path == "/v1/messages"
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert request.headers["content-type"] == "application/json"
    else:
        assert request.url.path == "/v1/chat/completions"
        assert "anthropic-version" not in request.headers


async def test_the_messages_reply_joins_text_blocks_and_sums_the_cache_fields() -> None:
    reply = {
        "type": "message",
        "model": "m",
        "content": [
            {"type": "text", "text": "one "},
            {"type": "tool_use", "id": "x", "name": "n", "input": {}},
            {"type": "text", "text": "two"},
        ],
        "usage": {
            "input_tokens": 10,
            "cache_read_input_tokens": 20,
            "cache_creation_input_tokens": 30,
            "output_tokens": 4,
        },
    }
    async with _client(lambda r: httpx.Response(200, json=reply), FakeTime(), "anthropic") as c:
        got = await c.complete("p", max_tokens=1)
    assert (got.text, got.prompt_tokens, got.completion_tokens) == ("one two", 60, 4)
    reply["usage"] = {"input_tokens": 3, "cache_read_input_tokens": None, "output_tokens": 1}
    async with _client(lambda r: httpx.Response(200, json=reply), FakeTime(), "anthropic") as c:
        assert (await c.complete("p", max_tokens=1)).prompt_tokens == 3


@pytest.mark.parametrize("body", [{"choices": [{"message": {"content": "x"}}]}, {"content": 5}, []])
async def test_a_messages_client_refuses_a_reply_of_another_shape(body: Any) -> None:
    async with _client(lambda r: httpx.Response(200, json=body), FakeTime(), "anthropic") as c:
        with pytest.raises(_qa_llm.RequestRejected, match="not a messages reply"):
            await c.complete("p", max_tokens=1)


async def test_the_auth_style_picks_one_header_and_never_both() -> None:
    seen: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers)
        return httpx.Response(200, json=_chat_reply("anthropic", "ok", 1, 1))

    for style in ("bearer", "x-api-key"):
        async with _client(handler, FakeTime(), "anthropic", style) as client:
            await client.complete("p", max_tokens=1)
    bearer, keyed = seen
    assert bearer["Authorization"] == f"Bearer {KEY}" and "x-api-key" not in bearer
    assert keyed["x-api-key"] == KEY and "Authorization" not in keyed


def test_the_protocol_and_auth_style_variables_have_safe_defaults_and_fallbacks() -> None:
    plain = _qa_llm.load_settings(_base_env())
    assert (plain.reader.protocol, plain.reader.auth_style) == ("openai", "bearer")
    assert (plain.judge.protocol, plain.judge.auth_style) == ("openai", "bearer")
    env = _base_env() | {"MEMTRUNK_QA_PROTOCOL": "anthropic", "MEMTRUNK_QA_AUTH_STYLE": "x-api-key"}
    inherited = _qa_llm.load_settings(env)
    assert (inherited.judge.protocol, inherited.judge.auth_style) == ("anthropic", "x-api-key")
    own = _qa_llm.load_settings(
        env | {"MEMTRUNK_QA_JUDGE_PROTOCOL": "openai", "MEMTRUNK_QA_JUDGE_AUTH_STYLE": "bearer"}
    )
    assert (own.reader.protocol, own.judge.protocol, own.judge.auth_style) == (
        "anthropic",
        "openai",
        "bearer",
    )
    for name in ("MEMTRUNK_QA_PROTOCOL", "MEMTRUNK_QA_JUDGE_PROTOCOL"):
        with pytest.raises(_qa_llm.ConfigError, match=f"{name} must be one of: openai, anthropic"):
            _qa_llm.load_settings(_base_env() | {name: "gemini"})
    for name in ("MEMTRUNK_QA_AUTH_STYLE", "MEMTRUNK_QA_JUDGE_AUTH_STYLE"):
        with pytest.raises(_qa_llm.ConfigError, match=f"{name} must be one of: bearer, x-api-key"):
            _qa_llm.load_settings(_base_env() | {name: "basic"})


async def test_the_manifest_records_the_protocol_and_resume_refuses_a_change(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, out = _locomo_file(tmp_path), tmp_path / "run"
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "anthropic")
    monkeypatch.setenv("MEMTRUNK_QA_AUTH_STYLE", "x-api-key")
    stub = Stub(protocol="anthropic", auth="x-api-key")
    options = _client_options(stub, FakeTime())
    assert await _qa(*_real_args(out, dataset, "--stages", "ingest"), client_options=options) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for role in ("reader", "judge"):
        assert (manifest[role]["protocol"], manifest[role]["auth_style"]) == (
            "anthropic",
            "x-api-key",
        )
    capsys.readouterr()
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "openai")
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    assert "'judge.protocol' differs" in capsys.readouterr().err
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "anthropic")
    monkeypatch.setenv("MEMTRUNK_QA_AUTH_STYLE", "bearer")
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    assert "'judge.auth_style' differs" in capsys.readouterr().err
    monkeypatch.setenv("MEMTRUNK_QA_AUTH_STYLE", "x-api-key")
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 0
    assert len(stub.prompts[READER]) == 8


async def test_an_anthropic_run_reads_the_messages_route_end_to_end(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "anthropic")
    stub = Stub(protocol="anthropic")
    out = tmp_path / "run"
    assert (
        await _qa(
            *_real_args(out, _locomo_file(tmp_path)),
            client_options=_client_options(stub, FakeTime()),
        )
        == 0
    )
    assert len(stub.prompts[READER]) == len(stub.prompts[JUDGE]) == 8
    assert _summary(out)["usage"]["reader"]["prompt_tokens"] > 0


# ─── the served model ───────────────────────────────────────────────────────


def _model_reply(model: str | None, protocol: str = "anthropic") -> dict[str, Any]:
    reply = _chat_reply(protocol, "ok", 4, 1, model or "")
    if model is None:
        del reply["model"]
    return reply


@pytest.mark.parametrize("served", ["m-20260101", "m-20261001", "m", "m-latest"])
async def test_a_messages_reply_from_the_requested_model_or_a_snapshot_of_it_passes(
    served: str,
) -> None:
    handler = lambda r: httpx.Response(200, json=_model_reply(served))  # noqa: E731
    async with _client(handler, FakeTime(), "anthropic") as client:
        assert (await client.complete("p", max_tokens=1)).model == served


@pytest.mark.parametrize(
    "served", ["other-model", "", None, "xm", "m0", "m-mini", "m/other", "m.evil", "m-2026100"]
)
async def test_a_messages_reply_from_another_model_stops_the_client(served: str | None) -> None:
    handler = lambda r: httpx.Response(200, json=_model_reply(served))  # noqa: E731
    async with _client(handler, FakeTime(), "anthropic") as client:
        with pytest.raises(_qa_llm.ModelMismatch, match="the reply names .*not 'm'"):
            await client.complete("p", max_tokens=1)


async def test_the_warning_mode_continues_warns_once_and_counts() -> None:
    warnings: list[str] = []
    handler = lambda r: httpx.Response(200, json=_model_reply("other"))  # noqa: E731
    async with _client(
        handler, FakeTime(), "anthropic", on_model_mismatch="warn", warn=warnings.append
    ) as client:
        replies = [await client.complete("p", max_tokens=1) for _ in range(3)]
    assert [r.model for r in replies] == ["other"] * 3
    assert len(warnings) == 1 and "'other'" in warnings[0] and "'m'" in warnings[0]
    assert client.mismatches == {"other": 3}


async def test_a_chat_completions_reply_is_recorded_and_never_checked() -> None:
    handler = lambda r: httpx.Response(200, json=_model_reply("anything", "openai"))  # noqa: E731
    async with _client(handler, FakeTime(), "openai") as client:
        assert (await client.complete("p", max_tokens=1)).model == "anything"
    handler = lambda r: httpx.Response(200, json=_model_reply(None, "openai"))  # noqa: E731
    async with _client(handler, FakeTime(), "openai") as client:
        assert (await client.complete("p", max_tokens=1)).model == ""


async def test_a_served_model_that_echoes_the_key_is_scrubbed() -> None:
    for served in (f"m-{KEY}", f"x-{KEY}"):
        handler = lambda r, served=served: httpx.Response(200, json=_model_reply(served))  # noqa: E731
        async with _client(handler, FakeTime(), "anthropic") as client:
            with pytest.raises(_qa_llm.ModelMismatch) as caught:
                await client.complete("p", max_tokens=1)
        assert KEY not in str(caught.value) and "[redacted]" in str(caught.value)


async def test_a_run_stores_the_served_model_in_every_row_and_counts_it(
    tmp_path: Path, endpoint_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "anthropic")
    stub, out = Stub(protocol="anthropic"), tmp_path / "run"
    stub.served = {READER: "reader-model-20260101"}
    assert (
        await _qa(
            *_real_args(out, _locomo_file(tmp_path)),
            client_options=_client_options(stub, FakeTime()),
        )
        == 0
    )
    reads = _qa_store.load_rows(out / "read.jsonl").values()
    judged = _qa_store.load_rows(out / "judge.jsonl").values()
    assert {r["served_model"] for r in reads} == {"reader-model-20260101"}
    assert {r["served_model"] for r in judged} == {JUDGE}
    assert _summary(out)["served_models"] == {
        "reader": {"reader-model-20260101": 8},
        "judge": {JUDGE: 8},
    }
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["reader"]["served_model_check"] == "enforced"
    assert manifest["settings"]["model_mismatch"] == "stop"


async def test_a_run_stops_on_a_served_model_mismatch_and_the_warning_flag_lets_it_pass(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_PROTOCOL", "anthropic")
    dataset, stub = _locomo_file(tmp_path), Stub(protocol="anthropic")
    stub.served = {READER: "a-cheaper-model"}
    options = _client_options(stub, FakeTime())
    out = tmp_path / "strict"
    assert await _qa(*_real_args(out, dataset), client_options=options) == 1
    error = capsys.readouterr().err
    assert "'a-cheaper-model'" in error and "--warn-on-model-mismatch" in error
    assert not (out / "read.jsonl").exists() and not (out / "DONE").exists()
    lenient = tmp_path / "lenient"
    assert (
        await _qa(*_real_args(lenient, dataset, "--warn-on-model-mismatch"), client_options=options)
        == 0
    )
    captured = capsys.readouterr()
    assert captured.err.count("warning: the reply names model 'a-cheaper-model'") >= 1
    manifest = json.loads((lenient / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["reader"]["served_model_check"] == "warning only"
    assert manifest["settings"]["model_mismatch"] == "warn"
    assert _summary(lenient)["served_models"]["reader"] == {"a-cheaper-model": 8}
    assert "served models, reader: a-cheaper-model=8" in captured.out
    assert await _qa(*_real_args(lenient, dataset, "--resume"), client_options=options) == 1
    assert re.search(
        r"'(judge\.served_model_check|settings\.model_mismatch)' differs", capsys.readouterr().err
    )


async def test_the_openai_manifest_says_the_check_cannot_prove_the_served_model(
    tmp_path: Path, endpoint_env: None
) -> None:
    out = tmp_path / "run"
    assert (
        await _qa(
            *_real_args(out, _locomo_file(tmp_path)),
            client_options=_client_options(Stub(), FakeTime()),
        )
        == 0
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for role in ("reader", "judge"):
        assert manifest[role]["served_model_check"].startswith("recorded only")
        assert "echoes the request" in manifest[role]["served_model_check"]


async def test_the_smoke_rows_and_summary_carry_a_served_model(
    tmp_path: Path, qa_env: None
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    assert _summary(out)["served_models"] == {
        "reader": {"smoke-reader": 8},
        "judge": {"smoke-judge": 8},
    }


# ─── the extra request headers ──────────────────────────────────────────────

HEADER_VALUE = "hv-SECRET-value-12345"


def _headers_env(raw: str | dict[str, str]) -> dict[str, str]:
    text = raw if isinstance(raw, str) else json.dumps(raw)
    return _base_env() | {"MEMTRUNK_QA_EXTRA_HEADERS": text}


@pytest.mark.parametrize(
    "name",
    [
        "Authorization",
        "authorization",
        "X-Api-Key",
        "Proxy-Authorization",
        "Cookie",
        "Host",
        "Content-Length",
        "CONTENT-TYPE",
        "Transfer-Encoding",
        "anthropic-version",
        "api-key",
        "X-Goog-Api-Key",
        "TE",
        "Upgrade",
        "Expect",
    ],
)
def test_a_header_that_carries_a_credential_or_breaks_the_request_is_refused(name: str) -> None:
    with pytest.raises(_qa_llm.ConfigError, match="must not set the header") as caught:
        _qa_llm.load_settings(_headers_env({name: HEADER_VALUE}))
    assert HEADER_VALUE not in str(caught.value) and name.lower() in str(caught.value)


@pytest.mark.parametrize("name", ["bad\nname", "bad name", "bad\x00", "", "na:me", "é"])
def test_a_header_name_with_a_control_character_or_a_bad_shape_is_refused(name: str) -> None:
    with pytest.raises(_qa_llm.ConfigError, match="not a valid header name") as caught:
        _qa_llm.load_settings(_headers_env({name: HEADER_VALUE}))
    assert HEADER_VALUE not in str(caught.value) and name not in str(caught.value) or not name


@pytest.mark.parametrize("value", ["a\nb", "a\rb", "a\x00b", "é", 5, None, ["x"]])
def test_a_header_value_with_a_control_character_or_a_wrong_type_is_refused(value: Any) -> None:
    with pytest.raises(_qa_llm.ConfigError, match="not plain ASCII text") as caught:
        _qa_llm.load_settings(_headers_env({"x-ok": value}))
    assert "x-ok" in str(caught.value) and "a\nb" not in str(caught.value)


@pytest.mark.parametrize("raw", ["{nope", "[]", '"text"', "5", f"{{{HEADER_VALUE}"])
def test_extra_headers_must_be_a_json_object_and_the_error_names_no_content(raw: str) -> None:
    with pytest.raises(_qa_llm.ConfigError) as caught:
        _qa_llm.load_settings(_headers_env(raw))
    assert "MEMTRUNK_QA_EXTRA_HEADERS" in str(caught.value) and HEADER_VALUE not in str(
        caught.value
    )


def test_a_header_named_twice_in_two_cases_is_refused() -> None:
    with pytest.raises(_qa_llm.ConfigError, match="twice"):
        _qa_llm.load_settings(_headers_env('{"X-A": "1", "x-a": "2"}'))


def test_the_judge_gets_the_reader_headers_only_for_the_same_url_and_its_own_when_set() -> None:
    reader_headers = {"x-note": HEADER_VALUE, "X-Other": "short"}
    same = _qa_llm.load_settings(_headers_env(reader_headers))
    assert same.judge.headers == reader_headers
    apart = _qa_llm.load_settings(
        _headers_env(reader_headers)
        | {"MEMTRUNK_QA_JUDGE_BASE_URL": "https://judge.test/v1", "MEMTRUNK_QA_JUDGE_API_KEY": "k"}
    )
    assert apart.reader.headers == reader_headers and apart.judge.headers == {}
    own = _qa_llm.load_settings(
        _headers_env(reader_headers) | {"MEMTRUNK_QA_JUDGE_EXTRA_HEADERS": '{"x-judge": "j-value"}'}
    )
    assert own.judge.headers == {"x-judge": "j-value"}
    assert _qa_llm.load_settings(_base_env()).reader.headers == {}


def test_no_value_reaches_a_repr() -> None:
    settings = _qa_llm.load_settings(_headers_env({"x-note": HEADER_VALUE}))
    assert HEADER_VALUE not in repr(settings) and HEADER_VALUE not in repr(settings.reader)


async def test_the_client_sends_the_extra_headers_and_never_overrides_its_own(
    protocol: str,
) -> None:
    seen: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers)
        return httpx.Response(200, json=_chat_reply(protocol, "ok", 1, 1))

    endpoint = _qa_llm.Endpoint(
        BASE_URL, "m", KEY, protocol, "bearer", {"X-Trace": HEADER_VALUE, "x-flag": "1"}
    )
    client = _qa_llm.ChatClient(endpoint, transport=httpx.MockTransport(handler))
    async with client:
        await client.complete("p", max_tokens=1)
    (headers,) = seen
    assert headers["x-trace"] == HEADER_VALUE and headers["x-flag"] == "1"
    assert headers["Authorization"] == f"Bearer {KEY}"


async def test_a_header_value_echoed_in_a_reply_or_an_error_is_scrubbed() -> None:
    endpoint = _qa_llm.Endpoint(
        BASE_URL, "m", KEY, "openai", "bearer", {"x-trace": HEADER_VALUE, "x-short": "ab"}
    )

    def echo(request: httpx.Request) -> httpx.Response:
        value = request.headers["x-trace"]
        if "boom" in json.loads(request.content)["messages"][0]["content"]:
            return httpx.Response(400, json={"error": {"message": f"bad header {value} and ab"}})
        return httpx.Response(200, json=_chat_reply("openai", f"told {value} and ab", 1, 1))

    async with _qa_llm.ChatClient(endpoint, transport=httpx.MockTransport(echo)) as client:
        reply = await client.complete("p", max_tokens=1)
        with pytest.raises(_qa_llm.RequestRejected) as caught:
            await client.complete("boom", max_tokens=1)
    assert HEADER_VALUE not in reply.text and "[redacted]" in reply.text and "and ab" in reply.text
    assert HEADER_VALUE not in str(caught.value) and "[redacted]" in str(caught.value)


async def test_a_run_records_only_the_header_names_and_leaks_no_value(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_EXTRA_HEADERS", json.dumps({"X-Trace": HEADER_VALUE}))
    monkeypatch.setenv(
        "MEMTRUNK_QA_JUDGE_EXTRA_HEADERS", json.dumps({"X-Judge-Note": "jval-123456"})
    )
    sent: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers)
        body = json.loads(request.content)
        text = f"echo {HEADER_VALUE} jval-123456"
        if body["model"] == JUDGE:
            text = '{"label": "CORRECT"} ' + text
        return httpx.Response(200, json=_chat_reply("openai", text, 1, 1, body["model"]))

    out = tmp_path / "run"
    options = {"transport": httpx.MockTransport(handler)}
    assert await _qa(*_real_args(out, _locomo_file(tmp_path)), client_options=options) == 0
    captured = capsys.readouterr()
    assert [h for h in sent if "x-trace" not in h and "x-judge-note" not in h] == []
    assert {("x-trace" in h, "x-judge-note" in h) for h in sent} == {(True, False), (False, True)}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["reader"]["extra_header_names"] == ["x-trace"]
    assert manifest["judge"]["extra_header_names"] == ["x-judge-note"]
    for value in (HEADER_VALUE, "jval-123456"):
        assert value not in captured.out + captured.err
        assert _tree_has(out, value.encode()) == []


async def test_resume_refuses_when_the_header_names_differ(
    tmp_path: Path,
    endpoint_env: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, out = _locomo_file(tmp_path), tmp_path / "run"
    options = _client_options(Stub(), FakeTime())
    monkeypatch.setenv("MEMTRUNK_QA_EXTRA_HEADERS", json.dumps({"x-one": "value-one"}))
    assert await _qa(*_real_args(out, dataset, "--stages", "ingest"), client_options=options) == 0
    capsys.readouterr()
    monkeypatch.setenv("MEMTRUNK_QA_EXTRA_HEADERS", json.dumps({"x-two": "value-one"}))
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    error = capsys.readouterr().err
    assert "'judge.extra_header_names' differs" in error and "value-one" not in error
    monkeypatch.delenv("MEMTRUNK_QA_EXTRA_HEADERS")
    monkeypatch.delenv("MEMTRUNK_QA_JUDGE_EXTRA_HEADERS", raising=False)
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 1
    monkeypatch.setenv("MEMTRUNK_QA_EXTRA_HEADERS", json.dumps({"x-one": "another-value"}))
    assert await _qa(*_real_args(out, dataset, "--resume"), client_options=options) == 0
