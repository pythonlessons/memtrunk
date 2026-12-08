"""The retrieval bench at the shipped defaults, and its run directory.

The bench applies the recall defaults of the local engine, takes a gate switch and writes the
evidence files with ids, flags and numbers only. The manifest names the hash of the embedding model
file and, with the gate on, the hash of the gate weights.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _qa_selection,
    _retrieval_run,
    locomo_bench,
    longmemeval_bench,
    qa_bench,
)

from memtrunk_memory.hooks_cli import get_memory_settings  # noqa: E402
from memtrunk_memory.shared.selection_artifact import (  # noqa: E402
    ENCODER_NAME,
    ENCODER_ONNX_SHA256,
)
from tests.settings_support import reset_settings_caches  # noqa: E402

ISOLATION_KEYS = (
    "MEMTRUNK_CONFIG_DIR",
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_RERANKER_PROVIDER",
    "MEMORY_LOCAL_SELECTION",
)
SMOKE_OVERALL_KEYS = [
    "recall_any@5",
    "recall_all@5",
    "ndcg@10",
    "mrr",
    "token_f1",
    "abstention_accuracy",
    "context_token_reduction_pct",
    "p50_latency_ms",
    "p95_latency_ms",
    "avg_recalled_tokens",
    "questions_evaluated",
]
EVIDENCE_FILES = {
    "DONE",
    "ingest.jsonl",
    "manifest.json",
    "recall.jsonl",
    "retrieval.jsonl",
    "stages.json",
    "summary.json",
}
PHRASES = ("road bike", "Cafe Lumiere", "vegetarian", "gym membership", "photosynthesis")


@pytest.fixture
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a bench call change the environment and the settings, then restore both."""
    for key in ISOLATION_KEYS:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    reset_settings_caches()
    yield
    reset_settings_caches()


def _capture_settings(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def run_benchmark(*_: Any, **__: Any) -> dict[str, Any]:
        settings = get_memory_settings()
        seen.update(
            chars=settings.memory_injection_max_chars,
            cap=settings.memory_max_per_session,
            k=settings.memory_mcp_default_k,
            max_k=settings.memory_mcp_max_k,
            fusion=settings.memory_fusion_rrf_k,
            gate=settings.memory_local_selection,
            packer=settings.memory_packer_mode,
        )
        return {
            "benchmark": "stub",
            "dataset": "smoke",
            "overall": {},
            "by_question_type": {},
            "by_category": {},
        }

    monkeypatch.setattr(_common, "run_benchmark", run_benchmark)
    return seen


@pytest.mark.parametrize("benchmark", [longmemeval_bench.BENCHMARK, locomo_bench.BENCHMARK])
def test_the_retrieval_bench_runs_at_the_shipped_recall_defaults(
    benchmark: _common.Benchmark, isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_settings(monkeypatch)
    _retrieval_run.main(benchmark, ["--smoke"], with_out=False)
    assert (seen["chars"], seen["cap"], seen["k"], seen["max_k"], seen["fusion"]) == (
        24000,
        0,
        150,
        150,
        10,
    )


@pytest.mark.parametrize("mode", ["on", "off"])
def test_the_selection_option_sets_the_gate_for_the_run(
    mode: str, tmp_path: Path, isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _capture_settings(monkeypatch)
    dataset = tmp_path / "set.json"
    dataset.write_text(json.dumps(longmemeval_bench.smoke_entries()), encoding="utf-8")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")

    async def no_probe(args: Any, stages: Any) -> None:
        """The gate probe needs the local model: this test checks the setting, not the probe."""

    monkeypatch.setattr(_qa_selection, "preflight", no_probe)
    args = ["--dataset", str(dataset), "--selection", mode]
    if mode == "on":
        args += ["--packer-mode", "score"]
    _retrieval_run.main(longmemeval_bench.BENCHMARK, args, with_out=False)
    assert seen["gate"] == mode
    assert (seen["packer"] == "score") == (mode == "on")


def test_the_run_function_refuses_the_gate_where_no_embedder_runs(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """``_common.run`` keeps its own check, for a caller that does not run the gate probe."""

    def parsed(benchmark: _common.Benchmark, *argv: str) -> Any:
        return _common.build_parser(benchmark).parse_args(list(argv))

    bench = longmemeval_bench.BENCHMARK
    assert (
        _common.run(
            bench, parsed(bench, "--smoke", "--selection", "on", "--packer-mode", "density")
        )
        == 2
    )
    assert "the gate needs the local embedding model" in capsys.readouterr().err
    dataset = tmp_path / "set.json"
    dataset.write_text(json.dumps(longmemeval_bench.smoke_entries()), encoding="utf-8")
    os.environ["MEMORY_EMBEDDING_PROVIDER"] = "none"
    assert (
        _common.run(
            bench,
            parsed(
                bench, "--dataset", str(dataset), "--selection", "on", "--packer-mode", "density"
            ),
        )
        == 2
    )
    assert (
        _common.run(
            locomo_bench.BENCHMARK,
            parsed(
                locomo_bench.BENCHMARK, "--smoke", "--selection", "on", "--packer-mode", "density"
            ),
        )
        == 2
    )


def test_the_command_line_refuses_the_gate_where_no_embedder_runs(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    for bench in (longmemeval_bench, locomo_bench):
        assert bench.main(["--smoke", "--selection", "on", "--packer-mode", "density"]) == 2
        assert "refused:" in capsys.readouterr().err


def test_a_run_without_the_selection_option_leaves_the_gate_to_the_environment(
    isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", "off")
    reset_settings_caches()
    seen = _capture_settings(monkeypatch)
    _retrieval_run.main(longmemeval_bench.BENCHMARK, ["--smoke"], with_out=False)
    assert seen["gate"] == "off"


def test_the_smoke_json_keeps_its_keys() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "memtrunk_benchmarks.longmemeval_bench", "--smoke", "--json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    report = json.loads(done.stdout)
    assert list(report) == ["benchmark", "dataset", "overall", "by_question_type"]
    assert list(report["overall"]) == SMOKE_OVERALL_KEYS
    assert report["overall"]["recall_any@5"] == 1.0


def test_the_local_provider_has_a_pinned_model_hash() -> None:
    assert _common.pinned_encoder("local") == {
        "name": ENCODER_NAME,
        "onnx_sha256": ENCODER_ONNX_SHA256,
    }
    assert _common.pinned_encoder("none") is None
    assert _common.pinned_encoder("remote") is None


def test_the_qa_manifest_names_the_model_file_hash_for_the_local_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    block = qa_bench._memory_settings(False, None)
    assert block["embedding_model"]["onnx_sha256"] == ENCODER_ONNX_SHA256
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "remote")
    assert "embedding_model" not in qa_bench._memory_settings(False, None)
    assert "embedding_model" not in qa_bench._memory_settings(True, None)


def _arguments(dataset: Path | None, **extra: Any) -> argparse.Namespace:
    values = {
        "smoke": dataset is None,
        "dataset": dataset,
        "consolidate": False,
        "selection": None,
        "packer_mode": "density",
        "artifact_sha256": None,
        "summarizer_env": "absent",
    }
    return SimpleNamespace(**(values | extra))


def test_the_retrieval_manifest_names_both_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "set.json"
    dataset.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    gate_hash = "ab" * 32
    manifest = _retrieval_run.build_manifest(
        longmemeval_bench.BENCHMARK,
        _arguments(dataset, selection="on", artifact_sha256=gate_hash),
        [],
    )
    assert manifest["memory"]["embedding_model"] == {
        "name": ENCODER_NAME,
        "onnx_sha256": ENCODER_ONNX_SHA256,
    }
    assert manifest["settings"]["selection"] == {"mode": "on", "artifactSha256": gate_hash}
    assert manifest["dataset"]["name"] == "set.json" and len(manifest["dataset"]["sha256"]) == 64


def test_a_gate_off_manifest_names_no_gate_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "set.json"
    dataset.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    off = _retrieval_run.build_manifest(
        longmemeval_bench.BENCHMARK, _arguments(dataset, selection="off"), []
    )
    assert off["settings"]["selection"] == {"mode": "off"}


def test_the_retrieval_manifest_names_the_packer_mode_only_with_the_gate_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "set.json"
    dataset.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")

    def settings(**extra: object) -> dict[str, object]:
        manifest = _retrieval_run.build_manifest(
            longmemeval_bench.BENCHMARK, _arguments(dataset, **extra), []
        )
        return manifest["settings"]

    gate = {"selection": "on", "artifact_sha256": "ab" * 32}
    assert settings(**gate, packer_mode="score")["packerMode"] == "score"
    assert settings(**gate, packer_mode="density")["packerMode"] == "density"
    assert "packerMode" not in settings(selection="off", packer_mode=None)
    assert "packerMode" not in settings(selection=None, packer_mode=None)


def test_the_retrieval_run_needs_the_packer_mode_with_the_gate_and_refuses_it_without(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert _bench("--smoke", "--out", out, "--selection", "on") == 2
    assert "--selection on needs --packer-mode" in capsys.readouterr().err
    assert _bench("--smoke", "--out", out, "--packer-mode", "score") == 2
    assert "--packer-mode needs --selection on" in capsys.readouterr().err
    assert _bench("--smoke", "--out", out, "--selection", "off", "--packer-mode", "score") == 2
    assert "--packer-mode needs --selection on" in capsys.readouterr().err
    assert not out.exists()


def test_the_retrieval_manifest_names_the_keep_floor_only_with_the_gate_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "set.json"
    dataset.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.delenv("MEMORY_SELECTION_KEEP_FLOOR", raising=False)
    reset_settings_caches()

    def settings(**extra: object) -> dict[str, object]:
        manifest = _retrieval_run.build_manifest(
            longmemeval_bench.BENCHMARK, _arguments(dataset, **extra), []
        )
        return manifest["settings"]

    assert "selectionKeepFloor" not in settings(selection="on", artifact_sha256="ab" * 32)
    monkeypatch.setenv("MEMORY_SELECTION_KEEP_FLOOR", "30")
    reset_settings_caches()
    assert settings(selection="on", artifact_sha256="ab" * 32)["selectionKeepFloor"] == 30
    assert "selectionKeepFloor" not in settings(selection="off")
    assert "selectionKeepFloor" not in settings(selection=None)
    monkeypatch.setenv("MEMORY_SELECTION_KEEP_FLOOR", "0")
    reset_settings_caches()
    assert "selectionKeepFloor" not in settings(selection="on", artifact_sha256="ab" * 32)
    monkeypatch.setenv("MEMORY_SELECTION_KEEP_FLOOR", "60")
    reset_settings_caches()
    assert settings(selection="on", artifact_sha256="ab" * 32)["selectionKeepFloor"] == 60


def _bench(*arguments: str | Path) -> int:
    return longmemeval_bench.main([str(a) for a in arguments])


def test_a_smoke_run_writes_the_evidence_files_without_dataset_text(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert _bench("--smoke", "--out", out) == 0
    assert {path.name for path in out.iterdir()} - {".lock"} == EVIDENCE_FILES
    rows = [json.loads(line) for line in (out / "retrieval.jsonl").read_text().splitlines()]
    assert len(rows) == 7
    scored = [r for r in rows if not r["abstain"]]
    assert len(scored) == 6 and all(r["hit5"] and r["all5"] and r["rr"] > 0 for r in scored)
    (held,) = (r for r in rows if r["abstain"])
    assert held["bucket"] == "abstention" and held["unsupported"] is True and "hit5" not in held
    summary = json.loads((out / "summary.json").read_text())
    assert summary["complete"] and summary["overall"] == {
        "questions": 6,
        "correct": 6,
        "accuracy": 1.0,
    }
    assert summary["abstention"] == {"questions": 1, "unsupported": 1}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["questions"] == 7 and manifest["timing"]["finished_at"]
    assert manifest["settings"]["injectionMaxChars"] == 24000
    everything = "".join(p.read_text() for p in out.iterdir() if p.name != ".lock")
    assert not [phrase for phrase in PHRASES if phrase.lower() in everything.lower()]
    assert capsys.readouterr().err.count("cases done") >= 1


def _entry(question_id: str, session_id: str, user_text: str) -> dict[str, Any]:
    return {
        "question_id": question_id,
        "question_type": "single-session-user",
        "question": "Where did the walk go?",
        "answer": "on",
        "haystack_session_ids": [session_id],
        "haystack_dates": ["2023/05/20 (Sat) 02:21"],
        "haystack_sessions": [
            [
                {"role": "user", "content": user_text, "has_answer": True},
                {"role": "assistant", "content": "That was a long walk, and I am glad."},
            ]
        ],
        "answer_session_ids": [session_id],
    }


def test_a_retrieval_run_labels_a_turn_above_the_memory_cap(tmp_path: Path, isolated: None) -> None:
    dataset = tmp_path / "longmemeval.json"
    big = "The walk went on. " * 3_888
    dataset.write_text(
        json.dumps([_entry("one", "long", big), _entry("two", "plain", "A short walk.")]),
        encoding="utf-8",
    )
    out = tmp_path / "run"
    assert _bench("--dataset", dataset, "--out", out) == 0
    rows = {r["id"]: r for r in _lines(out / "ingest.jsonl")}
    assert rows["longmemeval-one"]["corpus"]["truncated_turns"]["refs"] == ["long:0"]
    assert rows["longmemeval-one"]["corpus"]["truncated_turns"]["count"] == 1
    assert "corpus" not in rows["longmemeval-two"]
    assert "The walk went on" not in (out / "ingest.jsonl").read_text()


def test_the_recall_rows_carry_the_stage_timers(tmp_path: Path, isolated: None) -> None:
    out = tmp_path / "run"
    assert _bench("--smoke", "--out", out) == 0
    recall = [json.loads(line) for line in (out / "recall.jsonl").read_text().splitlines()]
    assert len(recall) == 7
    assert all(r["recallMs"] > 0 and "total" in r["timings"] for r in recall)
    ingest = [json.loads(line) for line in (out / "ingest.jsonl").read_text().splitlines()]
    assert len(ingest) == 7 and all(r["summarizer_calls"] == 0 for r in ingest)
    assert not (out / "summarizer_calls.jsonl").exists()


def test_a_second_start_needs_resume_and_then_skips_the_finished_cases(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert _bench("--smoke", "--out", out) == 0
    before = (out / "retrieval.jsonl").read_text()
    assert _bench("--smoke", "--out", out) == 2
    assert "pass --resume" in capsys.readouterr().err
    assert _bench("--smoke", "--out", out, "--resume") == 0
    assert (out / "retrieval.jsonl").read_text() == before
    assert (out / "DONE").exists()


def test_a_resume_with_another_setting_is_refused(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert _bench("--smoke", "--out", out) == 0
    capsys.readouterr()
    assert _bench("--smoke", "--out", out, "--resume", "--selection", "off") == 2
    assert "'settings' differs" in capsys.readouterr().err


def test_the_gate_cannot_start_a_smoke_run_without_the_embedder(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    assert (
        _bench(
            "--smoke", "--out", tmp_path / "run", "--selection", "on", "--packer-mode", "density"
        )
        == 2
    )
    assert "refused" in capsys.readouterr().err


def test_a_raw_run_stops_when_a_summarizer_variable_is_set(
    tmp_path: Path,
    isolated: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", "not-a-key")
    out = tmp_path / "run"
    assert _bench("--smoke", "--out", out) == 2
    error = capsys.readouterr().err
    assert "MEMORY_SUMMARIZER_API_KEY" in error and "not-a-key" not in error
    assert not (out / "manifest.json").exists()
    assert _bench("--smoke", "--out", out, "--allow-summarizer-env") == 0
    write_path = json.loads((out / "manifest.json").read_text())["write_path"]
    assert write_path == {"mode": "raw", "summarizerCalls": 0, "summarizerEnv": "allowed"}


def test_a_clean_raw_run_records_that_no_summarizer_variable_was_set(
    tmp_path: Path, isolated: None
) -> None:
    out = tmp_path / "run"
    assert _bench("--smoke", "--out", out) == 0
    write_path = json.loads((out / "manifest.json").read_text())["write_path"]
    assert write_path == {"mode": "raw", "summarizerCalls": 0, "summarizerEnv": "absent"}


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_resume_drops_the_rows_of_a_case_that_did_not_finish(
    tmp_path: Path, isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    assert _bench("--smoke", "--out", out) == 0
    ingest = _lines(out / "ingest.jsonl")
    unfinished = ingest[-1]["id"]
    kept_before = {name: _lines(out / f"{name}.jsonl") for name in ("recall", "retrieval")}
    (out / "ingest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in ingest[:-1]), encoding="utf-8"
    )
    stray = {"id": f"{unfinished}~ab:0", "case": unfinished}
    other = {"id": "other~cd:0", "case": ingest[0]["id"]}
    (out / "summarizer_calls.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (stray, other)), encoding="utf-8"
    )
    (out / "DONE").unlink()
    capsys.readouterr()
    assert _bench("--smoke", "--out", out, "--resume") == 0
    assert "dropped 3 rows of cases that did not finish" in capsys.readouterr().err
    for name, before in kept_before.items():
        again = _lines(out / f"{name}.jsonl")
        assert sorted(r["id"] for r in again) == sorted(r["id"] for r in before)
    assert _lines(out / "summarizer_calls.jsonl") == [other]
    assert len(_lines(out / "ingest.jsonl")) == len(ingest)
    assert json.loads((out / "manifest.json").read_text())["write_path"]["summarizerCalls"] == 1
    assert (out / "DONE").exists()
