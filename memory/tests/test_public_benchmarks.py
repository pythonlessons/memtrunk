"""The public LoCoMo and LongMemEval runners: offline smoke runs through the MCP tools, the dataset
loaders, the metric definitions, the CLI and the open-core boundary.

``memtrunk_benchmarks`` lives beside ``memory/`` in the repository root and is installed with it
(``uv pip install -e ..`` from ``memory/``); a ``memory/`` lifted out on its own skips this file.
"""

from __future__ import annotations

import ast
import dataclasses
import getpass
import importlib.util
import itertools
import json
import os
import re
import socket
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import respx

from memtrunk_memory import hooks_cli
from memtrunk_memory.hooks_cli import local_transport
from memtrunk_memory.shared import recall_timing
from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

import memtrunk_benchmarks  # noqa: E402
from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _retrieval_run,
    locomo_bench,
    longmemeval_bench,
    scale_bench,
)

OVERALL_KEYS = {
    "locomo_bench": [
        "recall_any@5",
        "recall_all@5",
        "ndcg@10",
        "mrr",
        "token_f1",
        "p50_latency_ms",
        "p95_latency_ms",
        "avg_recalled_tokens",
        "questions_evaluated",
    ],
    "longmemeval_bench": [
        "recall_any@5",
        "recall_all@5",
        "ndcg@10",
        "mrr",
        "token_f1",
        "abstention_accuracy",
        "context_token_reduction_pct",
        "p50_latency_ms",
        "p95_latency_ms",
        "questions_evaluated",
    ],
}


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lexical-only recall: no embedder, no reranker, no network."""
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    reset_settings_caches()


async def _smoke(benchmark: _common.Benchmark) -> dict[str, Any]:
    return await _common.run_benchmark(
        benchmark, benchmark.smoke(), local_transport, dataset="smoke"
    )


async def test_locomo_public_benchmark_smoke(db_engine, offline) -> None:
    report = await _smoke(locomo_bench.BENCHMARK)
    overall = report["overall"]
    assert report["benchmark"] == "locomo_bench" and report["dataset"] == "smoke"
    assert set(OVERALL_KEYS["locomo_bench"]) <= overall.keys()
    assert overall["questions_evaluated"] == 10
    assert overall["recall_any@5"] == 1.0
    assert overall["recall_all@5"] == 1.0
    assert overall["mrr"] > 0.9 and overall["ndcg@10"] > 0.9 and overall["token_f1"] == 1.0
    assert overall["abstention_accuracy"] == 1.0
    assert 0 < overall["p50_latency_ms"] <= overall["p95_latency_ms"]
    assert overall["avg_recalled_tokens"] > 0


async def test_locomo_smoke_reports_every_category(db_engine, offline) -> None:
    by_category = (await _smoke(locomo_bench.BENCHMARK))["by_category"]
    assert list(by_category) == list(locomo_bench.CATEGORIES.values())
    for name, summary in by_category.items():
        assert summary["questions_evaluated"] == 2, name
        if name == "adversarial":
            assert summary["abstention_accuracy"] == 1.0
            assert summary["recall_any@5"] is None and summary["token_f1"] is None
        else:
            assert summary["recall_any@5"] == 1.0 and summary["recall_all@5"] == 1.0, name
            assert summary["abstention_accuracy"] is None, name


async def test_longmemeval_public_benchmark_smoke(db_engine, offline) -> None:
    report = await _smoke(longmemeval_bench.BENCHMARK)
    overall = report["overall"]
    assert report["benchmark"] == "longmemeval_bench" and report["dataset"] == "smoke"
    assert set(OVERALL_KEYS["longmemeval_bench"]) <= overall.keys()
    assert overall["questions_evaluated"] == 7
    assert overall["recall_any@5"] == 1.0
    assert overall["recall_all@5"] == 1.0
    assert 0.5 < overall["mrr"] <= 1.0 and 0.5 < overall["ndcg@10"] <= 1.0
    assert overall["abstention_accuracy"] == 1.0
    assert 0 < overall["context_token_reduction_pct"] < 100
    assert 0 < overall["p50_latency_ms"] <= overall["p95_latency_ms"]


async def test_longmemeval_smoke_reports_every_question_type(db_engine, offline) -> None:
    by_type = (await _smoke(longmemeval_bench.BENCHMARK))["by_question_type"]
    assert list(by_type) == list(longmemeval_bench.QUESTION_TYPES)
    for name, summary in by_type.items():
        assert summary["questions_evaluated"] == 1, name
        if name == "abstention":
            assert summary["abstention_accuracy"] == 1.0 and summary["recall_any@5"] is None
        else:
            assert summary["recall_any@5"] == 1.0 and summary["recall_all@5"] == 1.0, name
            assert summary["abstention_accuracy"] is None, name


async def test_each_case_is_isolated_to_its_own_user(db_engine, offline) -> None:
    cases = longmemeval_bench.smoke_cases()
    assert len({case.user_id for case in cases}) == len(cases)
    measured = await _common.run_cases(cases[:2], local_transport)
    assert all(m.gold <= set(m.ranked) for m in measured)
    assert {ref for m in measured for ref in m.ranked} <= {
        session.id for case in cases[:2] for session in case.sessions
    }


def _recording_transport_for(waits: list[Any]) -> Any:
    def transport_for(user_id: str) -> Any:
        send = local_transport(user_id)

        async def record(message: Any) -> Any:
            params = message["params"]
            if params["name"] == "memory_consolidate":
                waits.append(params["arguments"]["wait"])
            return await send(message)

        return record

    return transport_for


async def test_a_default_run_queues_each_session_without_waiting(db_engine, offline) -> None:
    waits: list[Any] = []
    case = locomo_bench.smoke_cases()[0]
    await _common.run_cases([case], _recording_transport_for(waits))
    assert waits == [False] * len(case.sessions)


async def test_a_consolidate_run_waits_on_each_session(db_engine, offline) -> None:
    waits: list[Any] = []
    case = locomo_bench.smoke_cases()[0]
    await _common.run_cases([case], _recording_transport_for(waits), consolidate=True)
    assert waits == [True] * len(case.sessions)


@pytest.mark.parametrize(("argv", "expected"), [([], False), (["--consolidate"], True)])
def test_the_cli_passes_the_consolidate_option_to_the_run(
    argv: list[str], expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []

    async def fake_run(
        benchmark: Any,
        cases: Any,
        dataset: str,
        *,
        consolidate: bool,
        selection: Any,
        packer_mode: Any,
    ) -> Any:
        seen.append(consolidate)
        return {"benchmark": benchmark.name, "dataset": dataset}

    monkeypatch.setattr(_common, "_run_local", fake_run)
    monkeypatch.setattr(_common, "isolated_environment", lambda state, *, offline: None)
    args = ["--smoke", "--json", *argv]
    assert _retrieval_run.main(locomo_bench.BENCHMARK, args, with_out=False) == 0
    assert seen == [expected]


# ─── loaders ────────────────────────────────────────────────────────────────


def _write(tmp_path: Path, payload: Any) -> Path:
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_locomo_loader_reads_the_public_dataset_shape(tmp_path: Path) -> None:
    sample = {
        "sample_id": "conv-9",
        "conversation": {
            "speaker_a": "Ana",
            "speaker_b": "Ben",
            "session_10": [{"speaker": "Ben", "dia_id": "D10:1", "text": "Later session."}],
            "session_10_date_time": "7:00 pm on 1 December, 2023",
            "session_2": [
                {"speaker": "Ana", "dia_id": "D2:1", "text": "Second session."},
                {"speaker": "Ben", "dia_id": "D2:2", "text": "   "},
            ],
            "session_2_date_time": "not a recognised date",
        },
        "qa": [
            {"question": "q1", "answer": 2022, "evidence": ["D2:1; D10:1"], "category": 1},
            {"question": "q5", "adversarial_answer": "x", "evidence": ["D2:1"], "category": 5},
        ],
    }
    (case,) = locomo_bench.load_cases(_write(tmp_path, [sample]))
    assert case.user_id == "locomo-conv-9"
    assert [s.id for s in case.sessions] == ["conv-9-session_2", "conv-9-session_10"]
    assert case.sessions[0].ts is None and case.sessions[1].ts == "2023-12-01T19:00:00+00:00"
    assert [(t.ref, t.role) for t in case.sessions[0].turns] == [("D2:1", "user")]
    assert case.sessions[1].turns[0].role == "assistant"
    multi_hop, adversarial = case.questions
    assert (multi_hop.bucket, multi_hop.answer, multi_hop.abstain) == ("multi-hop", "2022", False)
    assert multi_hop.gold == {"D2:1", "D10:1"}
    assert (adversarial.bucket, adversarial.abstain, adversarial.gold) == (
        "adversarial",
        True,
        frozenset(),
    )


def _captioned_case(tmp_path: Path) -> _common.Case:
    turns = [
        {
            "speaker": "Ana",
            "dia_id": "D1:1",
            "text": "Look at my dog.",
            "blip_caption": "a brown dog",
        },
        {"speaker": "Ben", "dia_id": "D1:2", "text": "He is cute."},
        {"speaker": "Ana", "dia_id": "D1:3", "text": "Thanks.", "blip_caption": "   "},
        {"speaker": "Ben", "dia_id": "D1:4", "text": "See this.", "blip_caption": ""},
        {"speaker": "Ana", "dia_id": "D1:5", "text": "A sunset.", "blip_caption": "  a red sky  "},
    ]
    sample = {
        "sample_id": "conv-1",
        "conversation": {
            "speaker_a": "Ana",
            "speaker_b": "Ben",
            "session_1": turns,
            "session_1_date_time": "1:56 pm on 8 May, 2023",
        },
        "qa": [],
    }
    (case,) = locomo_bench.load_cases(_write(tmp_path, [sample]))
    return case


def test_locomo_loader_appends_the_image_caption_to_the_turn_text(tmp_path: Path) -> None:
    turns = _captioned_case(tmp_path).sessions[0].turns
    assert [t.text for t in turns] == [
        "Look at my dog. [image: a brown dog]",
        "He is cute.",
        "Thanks.",
        "See this.",
        "A sunset. [image: a red sky]",
    ]


async def test_both_copies_of_a_captioned_turn_carry_the_caption(tmp_path: Path) -> None:
    case = _captioned_case(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []

    class Recorder:
        async def tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            calls.append((name, arguments))
            return {"isError": False, "structuredContent": {"remembered_ids": [len(calls)]}}

    await _common.ingest(Recorder(), case)  # type: ignore[arg-type]
    (captured,) = (a["turns"] for n, a in calls if n == "memory_capture_turn")
    remembered = [a["content"] for n, a in calls if n == "memory_remember"]
    session, turns = case.sessions[0], case.sessions[0].turns
    assert remembered == [_common._memory_text(session, t) for t in turns]
    assert remembered[0].endswith("Look at my dog. [image: a brown dog]")
    assert captured[0]["content"] == "Look at my dog. [image: a brown dog]"
    assert captured[1]["content"] == "He is cute."
    assert remembered[4].endswith("A sunset. [image: a red sky]")


HOOK_BOUND = 60_000
CAP_ERROR = "turn content exceeds 65536 bytes"


def _text_case(*texts: str) -> _common.Case:
    turns = tuple(_common.Turn("s1", "user", "Maya", text) for text in texts)
    return _common.Case("case-1", (_common.Session("s1", "2023-05-20", None, turns),), ())


class _CallLog:
    """A client double that keeps each call and refuses the tools that it is told to refuse."""

    def __init__(self, refuse: str | None = None) -> None:
        self.refuse = refuse
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        if name == self.refuse:
            return {"isError": True, "content": [{"type": "text", "text": CAP_ERROR}]}
        return {"isError": False, "structuredContent": {"remembered_ids": [len(self.calls)]}}

    def sent(self, tool: str, key: str) -> list[Any]:
        return [
            item
            for name, arguments in self.calls
            if name == tool
            for item in (arguments["turns"] if key == "turns" else [arguments])
        ]


@pytest.mark.parametrize("refused", ["memory_capture_turn", "memory_remember"])
async def test_ingest_stops_with_the_reason_when_a_tool_refuses_a_turn(refused: str) -> None:
    with pytest.raises(RuntimeError) as stopped:
        await _common.ingest(_CallLog(refuse=refused), _text_case("hello there"))  # type: ignore[arg-type]
    message = str(stopped.value)
    assert all(part in message for part in ("case-1", "s1", refused, CAP_ERROR))
    assert "hello there" not in message


@pytest.mark.parametrize("speakers", ["role", "name"])
async def test_a_turn_of_exactly_the_hook_bound_is_neither_cut_nor_counted(speakers: str) -> None:
    case, log = _text_case("a" * HOOK_BOUND), _CallLog()
    await _common.ingest(log, case, speakers=speakers)  # type: ignore[arg-type]
    (captured,) = log.sent("memory_capture_turn", "turns")
    (remembered,) = log.sent("memory_remember", "call")
    assert captured["content"].endswith("a" * HOOK_BOUND)
    assert remembered["content"].endswith("a" * HOOK_BOUND)
    assert _common.truncation_record(case.sessions) == {}


async def test_a_turn_above_the_hook_bound_is_cut_to_valid_utf8_and_counted() -> None:
    wide = "a" * (HOOK_BOUND - 1) + "é"
    case, log = _text_case("a" * (HOOK_BOUND + 1), wide, "short"), _CallLog()
    await _common.ingest(log, case)  # type: ignore[arg-type]
    first, second, third = (t["content"] for t in log.sent("memory_capture_turn", "turns"))
    assert first == "a" * HOOK_BOUND
    assert second == "a" * (HOOK_BOUND - 1) and len(second.encode()) <= HOOK_BOUND
    assert third == "short"
    prefix = "[2023-05-20] Maya: "
    remembered = [c["content"] for c in log.sent("memory_remember", "call")]
    assert remembered[0] == prefix + "a" * HOOK_BOUND
    assert remembered[1] == prefix + "a" * (HOOK_BOUND - 1)
    assert _common.truncation_record(case.sessions) == {
        "truncated_turns": {
            "count": 2,
            "refs": ["s1:0", "s1:1"],
            "reason": "turn above the 60,000-byte bound of the capture hook, cut to the bound",
        }
    }
    assert _common.captured_chars(case.sessions[0].turns[0], "role") == HOOK_BOUND


def test_the_runner_bound_is_the_bound_of_the_capture_hook() -> None:
    assert _common.bound_turn_text is hooks_cli.bound_turn_text
    assert hooks_cli.MAX_TURN_BYTES == HOOK_BOUND


def test_longmemeval_loader_reads_the_public_dataset_shape(tmp_path: Path) -> None:
    def entry(question_id: str, question_type: str, answer_session_ids: list[str]) -> dict:
        return {
            "question_id": question_id,
            "question_type": question_type,
            "question": "q",
            "answer": "a",
            "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 10:00"],
            "haystack_sessions": [
                [{"role": "user", "content": "hello", "has_answer": True}],
                [{"role": "assistant", "content": "hi"}, {"role": "user", "content": ""}],
            ],
            "answer_session_ids": answer_session_ids,
        }

    cases = longmemeval_bench.load_cases(
        _write(
            tmp_path,
            [entry("a1", "multi-session", ["s1", "s2"]), entry("b2_abs", "multi-session", ["s1"])],
        )
    )
    answerable, unanswerable = (case.questions[0] for case in cases)
    assert (answerable.bucket, answerable.gold, answerable.abstain) == (
        "multi-session",
        {"s1", "s2"},
        False,
    )
    assert (unanswerable.bucket, unanswerable.gold, unanswerable.abstain) == (
        "abstention",
        frozenset(),
        True,
    )
    assert cases[0].sessions[0].ts == "2023-05-20T02:21:00+00:00"
    assert [len(s.turns) for s in cases[0].sessions] == [1, 1]
    assert cases[0].sessions[0].turns[0].ref == "s1"


# ─── metrics ────────────────────────────────────────────────────────────────


def test_rank_metrics() -> None:
    ranked, gold = ["x", "g1", "y", "g2"], frozenset({"g1", "g2"})
    assert _common.reciprocal_rank(ranked, gold) == 0.5
    assert _common.reciprocal_rank(["x"], gold) == 0.0
    assert _common.ndcg(["g1", "g2"], gold, 10) == pytest.approx(1.0)
    assert _common.ndcg(ranked, gold, 10) == pytest.approx(
        (1 / 1.5849625 + 1 / 2.3219281) / (1 + 1 / 1.5849625), rel=1e-4
    )
    assert _common.ndcg(ranked, gold, 1) == 0.0


def test_span_f1_scores_the_best_answer_sized_window() -> None:
    assert (
        _common.span_f1(["half", "marathon"], [_common.tokens("she ran the half marathon")]) == 1.0
    )
    assert _common.span_f1(["half", "marathon"], [_common.tokens("a marathon")]) == pytest.approx(
        2 / 3
    )
    assert _common.span_f1(["zebra"], [_common.tokens("nothing relevant")]) == 0.0
    assert _common.span_f1(["zebra"], []) == 0.0


def test_percentile_is_nearest_rank() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert [_common.percentile(values, p) for p in (50, 95, 100)] == [20.0, 40.0, 40.0]
    assert _common.percentile([], 50) == 0.0


def test_a_metric_with_no_question_population_is_null_not_zero() -> None:
    measured = _common.Measured(
        bucket="b",
        gold=frozenset(),
        ranked=(),
        answer_tokens=(),
        top_passages=(),
        question_terms=frozenset(),
        abstain=False,
        recalled_tokens=0,
        haystack_tokens=0,
        latency_ms=1.0,
    )
    summary = _common.summarize([measured])
    assert summary["recall_any@5"] is None and summary["abstention_accuracy"] is None
    assert summary["context_token_reduction_pct"] is None
    assert summary["questions_evaluated"] == 1


def test_format_report_prints_overall_then_each_group() -> None:
    report = {
        "benchmark": "x_bench",
        "dataset": "smoke",
        "overall": {"mrr": 1.0},
        "by_category": {"temporal": {"mrr": 0.5}},
    }
    lines = _common.format_report(report, "by_category").splitlines()
    assert lines[0] == "x_bench (smoke)"
    assert lines[1].startswith("overall") and "mrr=1.0" in lines[1]
    assert lines[2].startswith("temporal") and "mrr=0.5" in lines[2]


# ─── CLI ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("module", ["locomo_bench", "longmemeval_bench"])
def test_cli_smoke_json_prints_the_report(module: str, tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", f"memtrunk_benchmarks.{module}", "--smoke", "--json"],
        capture_output=True,
        text=True,
        timeout=110,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["benchmark"] == module and report["dataset"] == "smoke"
    assert set(OVERALL_KEYS[module]) <= report["overall"].keys()
    assert report["overall"]["recall_any@5"] == 1.0


def test_cli_requires_a_dataset_choice() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "memtrunk_benchmarks.locomo_bench"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 2 and "--smoke" in done.stderr


# ─── scale benchmark ────────────────────────────────────────────────────────

_REMOTE_URL = "postgresql+asyncpg://bench:hunter2@db.example.com:5432/bench"
_EMBEDDER = "http://embedder.test"
_PG = "postgresql+asyncpg://u:p@"
_SCALE_TIMEOUT_SEC = 900  # a hang guard only: no test asserts how long a run takes


def _run_scale(
    tmp_path: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if not k.startswith("MEMORY_")}
    return subprocess.run(
        [sys.executable, "-m", "memtrunk_benchmarks.scale_bench", *args],
        capture_output=True,
        text=True,
        timeout=_SCALE_TIMEOUT_SEC,
        cwd=tmp_path,
        env=clean | (env or {}),
    )


def _stable(report: dict[str, Any]) -> dict[str, Any]:
    def keep(row: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in row.items() if k not in scale_bench.MEASURED_FIELDS}

    return report | {
        "results": [
            keep(row) | {"classes": {name: keep(c) for name, c in row["classes"].items()}}
            for row in report["results"]
        ]
    }


def test_scale_bench_smoke_is_offline_and_deterministic(tmp_path: Path) -> None:
    unreachable = {"MEMORY_EMBEDDER_URL": "http://127.0.0.1:9"}
    reports = []
    for run in ("a", "b"):
        out = tmp_path / f"{run}.json"
        done = _run_scale(tmp_path, "--smoke", "--out", str(out), env=unreachable)
        assert done.returncode == 0, done.stderr
        assert "timings are not meaningful" in done.stdout
        reports.append(json.loads(out.read_text(encoding="utf-8")))
        assert not list(tmp_path.glob("*.partial"))
    first, second = reports
    assert _stable(first) == _stable(second)
    assert first["smoke"] is True and first["timings_meaningful"] is False
    assert first["sizes"] == list(scale_bench.SMOKE_SIZES) and first["database"] == "sqlite"
    assert first["reranker"] == "off" and first["reranker_model"] is None
    assert first["probes"] == {"keyed": 10, "paraphrase": 3}
    for row in first["results"]:
        assert row["null_vectors"] == 0 and row["analyzed"] is False
        assert row["classes"]["keyed"]["recall_any@5"] == 1.0
        assert set(row["classes"]) == {"keyed", "paraphrase"} and row["probes"] == 13
        assert {"total", "gather_wall", "query_embed", "lexical", "fusion"} <= row[
            "stages_ms"
        ].keys()
        assert {"p50", "mean"} == row["other_ms"].keys()
    assert {"memtrunk", "memtrunk-memory"} <= first["packages"].keys()
    assert first["python"] and first["platform"] and first["cpu_count"]
    document = (tmp_path / "a.json").read_text(encoding="utf-8")
    for private in (str(tmp_path), socket.gethostname(), getpass.getuser(), str(Path.home())):
        assert private not in document


def test_scale_bench_smoke_reranker_arm_is_explicit(tmp_path: Path) -> None:
    out = tmp_path / "on.json"
    done = _run_scale(tmp_path, "--smoke", "--reranker", "on", "--out", str(out))
    assert done.returncode == 0, done.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["reranker"] == "on" and report["reranker_model"] == scale_bench.STUB_MODEL


def test_scale_bench_lexical_search_solves_keyed_probes_and_not_paraphrase_probes(
    tmp_path: Path,
) -> None:
    out = tmp_path / "lexical.json"
    args = ("--lexical-only", "--sizes", "300", "--probes", "40", "--paraphrase-probes", "10")
    done = _run_scale(tmp_path, *args, "--out", str(out))
    assert done.returncode == 0, done.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["lexical_only"] is True and report["embedding_model"] is None
    (row,) = report["results"]
    assert row["null_vectors"] is None
    assert row["classes"]["keyed"]["recall_any@5"] >= 0.95
    # Chance is 5 of 300. Real runs measure 0.0. Two hits in ten still fail the test.
    assert row["classes"]["paraphrase"]["recall_any@5"] <= 0.2


@pytest.mark.parametrize(
    "url",
    [
        f"{_PG}localhost:5432/db",
        f"{_PG}127.0.0.1/db",
        f"{_PG}[::1]:5432/db",
        f"{_PG}/db?host=/var/run/postgresql",
        "postgresql+asyncpg:///db",
    ],
)
def test_scale_bench_accepts_a_local_database(url: str) -> None:
    scale_bench.require_local_postgres(url)


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        (_REMOTE_URL, "db.example.com"),
        (f"{_PG}/db?host=db.example.com", "db.example.com"),
        (f"{_PG}10.0.0.7/db", "10.0.0.7"),
        (f"{_PG}localhost,evil.example.com/db", "list of hosts"),
        (f"{_PG}localhost/db?host=/tmp,evil.example.com", "list of hosts"),
        (f"{_PG}LOCALHOST/db", "LOCALHOST"),
        (f"{_PG}localhost.example.com/db", "localhost.example.com"),
        (f"{_PG}127.0.0.1.example.com/db", "127.0.0.1.example.com"),
        ("postgresql+asyncpg://localhost:p@ss@evil.example.com/db", "evil.example.com"),
        (f"{_PG}localhost/db?hostaddr=10.0.0.7", "hostaddr"),
    ],
)
def test_scale_bench_refuses_remote_database(url: str, reason: str, tmp_path: Path) -> None:
    with pytest.raises(scale_bench.BenchmarkError, match="refusing") as refused:
        scale_bench.require_local_postgres(url)
    assert reason in str(refused.value) and "hunter2" not in str(refused.value)
    out = tmp_path / "out.json"
    args = ("--database", "postgresql", "--sizes", "1000", "--out", str(out))
    done = _run_scale(tmp_path, *args, env={"MEMORY_DATABASE_URL": url})
    assert done.returncode == 1 and "refusing" in done.stderr
    assert not out.exists() and "hunter2" not in done.stderr


@pytest.mark.parametrize("scheme", ["postgresql", "postgresql+psycopg2"])
def test_scale_bench_requires_the_asyncpg_driver(scheme: str) -> None:
    url = f"{scheme}://u:p@localhost:5432/db"
    with pytest.raises(scale_bench.BenchmarkError, match=r"postgresql\+asyncpg"):
        scale_bench.require_local_postgres(url)


def test_scale_bench_refuses_a_malformed_or_non_postgres_url() -> None:
    with pytest.raises(scale_bench.BenchmarkError, match="PostgreSQL URL"):
        scale_bench.require_local_postgres("sqlite+aiosqlite:///x.db")
    for bad in ("not a url", f"{_PG}localhost:notaport/db"):
        with pytest.raises(scale_bench.BenchmarkError, match="not a valid database URL"):
            scale_bench.require_local_postgres(bad)


def _plan(**changes: Any) -> scale_bench.Plan:
    fields = {
        "sizes": (20,),
        "keyed_probes": 3,
        "paraphrase_probes": 1,
        "seed": 1,
        "reranker": False,
        "database": "sqlite",
        "smoke": False,
    }
    return scale_bench.Plan(**fields | changes)


async def test_scale_bench_refuses_a_database_that_holds_memories(
    db_file, offline, tmp_path: Path
) -> None:
    url = db_file.url.render_as_string(hide_password=False)
    plan = _plan(database="postgresql", postgres_url=url)
    await scale_bench.refuse_nonempty(plan)
    client = _common.McpClient(local_transport("someone-else"))
    corpus = scale_bench.build_corpus(1, 20, 3, 1)
    await scale_bench._remember(client, corpus.memory(0))
    with pytest.raises(scale_bench.BenchmarkError, match="already holds 1 memories"):
        await scale_bench.refuse_nonempty(plan)
    await scale_bench.refuse_nonempty(dataclasses.replace(plan, allow_nonempty=True))


async def test_scale_bench_treats_a_database_without_the_schema_as_empty(tmp_path: Path) -> None:
    empty = f"sqlite+aiosqlite:///{tmp_path / 'fresh.db'}"
    await scale_bench.refuse_nonempty(_plan(database="postgresql", postgres_url=empty))


async def test_scale_bench_reports_a_database_it_cannot_read() -> None:
    plan = _plan(database="postgresql", postgres_url=f"{_PG}127.0.0.1:1/db")
    with pytest.raises(scale_bench.BenchmarkError, match="cannot read the database"):
        await scale_bench.refuse_nonempty(plan)


def test_scale_bench_reranker_on_fails_without_a_reranker(tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    args = ("--sizes", "300", "--probes", "5", "--paraphrase-probes", "5", "--reranker", "on")
    unset = _run_scale(tmp_path, *args, "--out", str(out))
    assert unset.returncode == 1 and "MEMORY_EMBEDDER_URL is not set" in unset.stderr
    dead = _run_scale(
        tmp_path, *args, "--out", str(out), env={"MEMORY_EMBEDDER_URL": "http://127.0.0.1:9"}
    )
    assert dead.returncode == 1 and "cannot reach the reranker" in dead.stderr
    assert not out.exists()


@respx.mock
def test_scale_bench_reranker_on_refuses_a_service_that_has_no_reranker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", _EMBEDDER)
    health = {"embedder": True, "reranker": False, "model": "m", "rerankerModel": None}
    respx.get(f"{_EMBEDDER}/healthz").respond(json=health)
    respx.post(f"{_EMBEDDER}/rerank").respond(503, json={"detail": "reranker unavailable"})
    with pytest.raises(scale_bench.BenchmarkError, match="HTTP 503.*MEMORY_RERANKER_PROVIDER=onnx"):
        scale_bench.check_embedder_service(reranker=True)
    service = scale_bench.check_embedder_service(reranker=False)
    assert service.embedding_model == "m" and service.reranker_model is None


@respx.mock
def test_scale_bench_reports_the_model_names_the_service_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDER_URL", f"{_EMBEDDER}/")
    health = {"embedder": True, "model": "embed-m", "rerankerModel": "rerank-m", "version": "9.9"}
    respx.get(f"{_EMBEDDER}/healthz").respond(json=health)
    respx.post(f"{_EMBEDDER}/rerank").respond(json={"scores": [0.5]})
    service = scale_bench.check_embedder_service(reranker=True)
    assert (service.embedding_model, service.reranker_model) == ("embed-m", "rerank-m")


def _timings(**fields: Any) -> recall_timing.RecallStageTimings:
    timings = recall_timing.RecallStageTimings()
    for name, value in fields.items():
        if name in ("dense_skipped", "rerank_failed"):
            setattr(timings, name, value)
        else:
            timings.add(name, value)
    return timings


@pytest.mark.parametrize(
    ("changes", "timings", "message"),
    [
        ({}, {"rerank": 0.2}, None),
        ({"reranker": True}, {"rerank": 80.0}, None),
        ({"smoke": True, "reranker": True}, {"rerank": 0.05}, None),
        ({"lexical_only": True}, {"dense_skipped": True}, None),
        ({"lexical_only": True}, {"rerank": 80.0}, None),
        ({}, {"dense_skipped": True}, "dense leg was skipped"),
        ({"reranker": True}, {"rerank": 80.0, "rerank_failed": True}, "rerank failed"),
        ({"reranker": True}, {"rerank": 0.3}, "reranker did not run"),
        ({"reranker": True}, {}, "reranker did not run"),
        ({}, {"rerank": 80.0}, "--reranker off, but"),
        ({"smoke": True}, {"dense_skipped": True}, "dense leg was skipped"),
    ],
)
def test_scale_bench_proves_each_recall_ran_its_arm(
    changes: dict[str, Any], timings: dict[str, Any], message: str | None
) -> None:
    plan = _plan(**changes)
    if message is None:
        scale_bench.check_call(_timings(**timings), plan)
    else:
        with pytest.raises(scale_bench.BenchmarkError, match=message):
            scale_bench.check_call(_timings(**timings), plan)


class _StubClient:
    """An MCP client double that records synthetic stage durations, so no result depends on the
    speed of the host."""

    def __init__(self, *, rerank_ms: float = 0.0, **degraded: bool) -> None:
        self.rerank_ms, self.degraded, self._next_id = rerank_ms, degraded, 0

    async def tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_remember":
            self._next_id += 1
            return {"isError": False, "structuredContent": {"remembered_ids": [self._next_id]}}
        with recall_timing.collect_stages() as timings:
            timings.add("rerank", self.rerank_ms)
        recall_timing.mark_degraded(**self.degraded)
        return {"isError": False, "structuredContent": {"items": [{"id": 1}]}}


def _store(rows: int = 20, nulls: int = 0) -> scale_bench.Store:
    async def counts() -> tuple[int, int]:
        return rows, nulls

    async def analyze() -> bool:
        return False

    async def size() -> int:
        return 1

    return scale_bench.Store(counts, analyze, size)


async def _measure_with(client: _StubClient, store: scale_bench.Store, **plan: Any):
    corpus = scale_bench.build_corpus(1, 20, 3, 1)
    return await scale_bench._measure(_plan(**plan), corpus, client, store)  # type: ignore[arg-type]


async def test_scale_bench_measure_reports_every_class_and_the_stage_split() -> None:
    (row,) = await _measure_with(_StubClient(rerank_ms=15), _store(), reranker=True)
    assert row["probes"] == 4 and row["null_vectors"] == 0 and row["size"] == 20
    assert row["classes"]["keyed"]["probes"] == 3 and row["classes"]["paraphrase"]["probes"] == 1
    assert row["stages_ms"]["rerank"]["p50"] >= scale_bench.RERANK_RAN_MS
    assert set(row["other_ms"]) == {"p50", "mean"}


@pytest.mark.parametrize(
    ("client", "plan", "message"),
    [
        (_StubClient(dense_skipped=True), {}, "dense leg was skipped"),
        (_StubClient(rerank_ms=15, rerank_failed=True), {"reranker": True}, "rerank failed"),
        (_StubClient(), {"reranker": True}, "reranker did not run"),
        (_StubClient(rerank_ms=15), {}, "--reranker off, but"),
    ],
)
async def test_scale_bench_measure_stops_on_a_recall_outside_its_arm(
    client: _StubClient, plan: dict[str, Any], message: str
) -> None:
    with pytest.raises(scale_bench.BenchmarkError, match=message):
        await _measure_with(client, _store(), **plan)


async def test_scale_bench_measure_stops_on_memories_without_a_vector() -> None:
    with pytest.raises(scale_bench.BenchmarkError, match="2 of 20 memories have no vector"):
        await _measure_with(_StubClient(), _store(nulls=2))
    await _measure_with(_StubClient(), _store(nulls=2), lexical_only=True)
    with pytest.raises(scale_bench.BenchmarkError, match="holds 19 memories"):
        await _measure_with(_StubClient(), _store(rows=19))


async def test_scale_bench_counts_the_vectors_of_its_own_user(db_file, offline) -> None:
    corpus = scale_bench.build_corpus(1, 20, 3, 1)
    store = scale_bench._store(_plan(), Path("."), db_file, "mine")
    for user, count in (("mine", 2), ("other", 1)):
        client = _common.McpClient(local_transport(user))
        for index in range(count):
            await scale_bench._remember(client, corpus.memory(index))
    assert await store.vector_counts() == (2, 2)


def test_scale_bench_probe_targets_are_in_the_corpus() -> None:
    seed, sizes, keyed, para = 11, (300, 1000), 50, 20
    corpus = scale_bench.build_corpus(seed, sizes[0], keyed, para)
    memories = [corpus.memory(i) for i in range(sizes[-1])]
    assert [m.index for m in memories] == list(range(sizes[-1]))
    again = scale_bench.build_corpus(seed, sizes[0], keyed, para)
    other_seed = scale_bench.build_corpus(seed + 1, sizes[0], keyed, para)
    assert memories == [again.memory(i) for i in range(sizes[-1])]
    assert memories != [other_seed.memory(i) for i in range(sizes[-1])]
    assert len(corpus.keyed_probes) == keyed and len(corpus.paraphrase_probes) == para
    probes = (*corpus.keyed_probes, *corpus.paraphrase_probes)
    assert len({p.index for p in (*probes, *corpus.warmups)}) == keyed + para + len(corpus.warmups)
    for probe in probes:
        assert probe.index < sizes[0] and memories[probe.index] == probe
        assert [m for m in memories if m.key == probe.key] == [probe]
        assert probe.query and probe.query != probe.memory
        assert not probe.value or probe.value not in probe.query
    for probe in corpus.keyed_probes:
        who, system = probe.key
        assert who in probe.query and system in probe.query
        first_name, (adjective, noun) = who.split()[0], system.split()
        for word in (first_name, adjective, noun):
            assert sum(word in m.memory for m in memories if m is not probe) >= 10, word


def test_scale_bench_paraphrase_probes_share_no_content_word_with_their_target() -> None:
    function_words = {"the", "a"}
    for combo in itertools.product(*(range(len(lexicon)) for lexicon in scale_bench._LEXICONS)):
        fact = scale_bench.combo_fact(0, "paraphrase", combo)
        shared = set(re.findall(r"[a-z]+", fact.memory.lower())) & set(
            re.findall(r"[a-z]+", (fact.query or "").lower())
        )
        assert shared <= function_words, (fact.memory, fact.query, shared)


def test_scale_bench_each_paraphrase_target_has_decoys_that_differ_in_one_concept() -> None:
    corpus = scale_bench.build_corpus(5, 400, 20, 30)
    decoys = [f for f in corpus.special.values() if f.kind == "decoy"]
    targets = corpus.paraphrase_probes
    assert len(decoys) == 30 * scale_bench.DECOYS_PER_TARGET
    assert len({f.key for f in (*decoys, *targets)}) == len(decoys) + len(targets)
    for decoy in decoys:
        assert decoy.query is None
        assert any(sum(a != b for a, b in zip(decoy.key, t.key, strict=True)) == 1 for t in targets)


def test_scale_bench_probes_must_fit_the_smallest_corpus(tmp_path: Path) -> None:
    out = str(tmp_path / "o.json")
    done = _run_scale(tmp_path, "--sizes", "30", "--probes", "31", "--out", out)
    assert done.returncode == 1 and "cannot hold" in done.stderr
    for flag in ("--probes", "--paraphrase-probes"):
        done = _run_scale(tmp_path, "--sizes", "1000", flag, "0", "--out", out)
        assert done.returncode == 1 and "at least 1" in done.stderr
    done = _run_scale(tmp_path, "--sizes", "ten", "--out", out)
    assert done.returncode == 1 and "comma list" in done.stderr
    assert _run_scale(tmp_path, "--sizes", "10").returncode == 2
    done = _run_scale(tmp_path, "--sizes", "1000", "--out", str(tmp_path / "missing" / "o.json"))
    assert done.returncode == 1 and "folder of --out" in done.stderr


def test_scale_bench_writes_its_result_under_a_temporary_name(tmp_path: Path) -> None:
    out = tmp_path / "result.json"
    scale_bench.write_report({"a": 1}, out)
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 1}
    assert list(tmp_path.iterdir()) == [out]


# ─── the open-core boundary ─────────────────────────────────────────────────


def test_no_top_level_benchmarks_package() -> None:
    root = Path(memtrunk_benchmarks.__path__[0]).parent
    wheel = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]
    packages = wheel["build"]["targets"]["wheel"]["packages"]
    assert "memtrunk_benchmarks" in packages and "benchmarks" not in packages
    assert not (root / "benchmarks" / "__init__.py").exists()
    spec = importlib.util.find_spec("benchmarks")
    assert spec is None or spec.origin is None, "a benchmarks folder holds scripts, not a package"


def _requirement_names(requirements: list[str]) -> set[str]:
    return {
        re.sub(r"[-_.]+", "-", re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0]).lower()
        for requirement in requirements
    }


def test_the_root_wheel_declares_every_runtime_dependency_of_the_memory_package() -> None:
    """The root wheel ships ``memtrunk_memory`` and ``memtrunk --help`` imports all of it."""
    root = Path(memtrunk_benchmarks.__path__[0]).parent
    root_project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    memory_text = (root / "memory" / "pyproject.toml").read_text(encoding="utf-8")
    memory_names = _requirement_names(tomllib.loads(memory_text)["project"]["dependencies"])
    root_names = _requirement_names(root_project["dependencies"])
    assert memory_names - root_names == set()
    assert "zstandard" in memory_names
    assert memory_names - (root_names - {"zstandard"}) == {"zstandard"}


def _allowed_import_roots() -> set[str]:
    """The standard library, this repository's own packages and the declared dependencies."""
    root = Path(memtrunk_benchmarks.__path__[0]).parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {
        re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0].replace("-", "_").lower()
        for requirement in project["dependencies"]
    }
    return set(sys.stdlib_module_names) | declared | {"memtrunk_benchmarks", "memtrunk_memory"}


def _imports(path: Path) -> set[str]:
    nodes = ast.walk(ast.parse(path.read_text(encoding="utf-8")))
    return {
        name
        for node in nodes
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom) and not node.level
            else []
        )
    }


_PUBLIC_SURFACE = {"memtrunk_memory.hooks_cli"}
_NAMED_ALLOWANCES = {
    # A read-only diagnostics collector: it proves each recall ran the arm that was asked for.
    "scale_bench.py": {"memtrunk_memory.shared.recall_timing"},
    # The one write to the store of a case that the public MCP tools and hooks_cli do not offer:
    # --consolidation-lookahead sets the memory setting of that name in the throwaway store.
    "qa_bench.py": {"memtrunk_memory.api"},
}


def test_the_benchmarks_import_nothing_proprietary_and_only_the_public_cli_surface() -> None:
    allowed_roots = _allowed_import_roots()
    modules = sorted(Path(memtrunk_benchmarks.__path__[0]).glob("*.py"))
    assert {m.name for m in modules} >= {"locomo_bench.py", "longmemeval_bench.py", "_common.py"}
    assert "scale_bench.py" in {m.name for m in modules}
    for module in modules:
        imported = _imports(module)
        unexpected = {name for name in imported if name.split(".")[0] not in allowed_roots}
        assert not unexpected, (
            f"{module.name} imports {sorted(unexpected)}. An import is allowed only when its first "
            "name is the standard library, a package of this repository or a dependency declared "
            "in the root pyproject.toml. The check assumes that the import name equals the "
            "distribution name. When a dependency imports under another name, such as pyyaml "
            "(import yaml), add that name in _allowed_import_roots."
        )
        allowed = _PUBLIC_SURFACE | _NAMED_ALLOWANCES.get(module.name, set())
        assert {name for name in imported if name.startswith("memtrunk_memory")} <= allowed, module
    for name, allowance in _NAMED_ALLOWANCES.items():
        assert allowance <= _imports(modules[0].parent / name)
