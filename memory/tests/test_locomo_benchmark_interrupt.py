"""A stopped stage leaves an open entry in stages.json, so the bundle cannot trust its write-path data.

The runner stops with SIGTERM when you call ``run.sh --stop``, and a crash can send SIGKILL. Neither
runs a ``finally`` block. The recorder writes the entry when the stage starts and replaces it when the
stage ends.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from memtrunk_benchmarks import _qa_stages, _qa_store
from tests import locomo_benchmark_support as support

support.require_folder()
build = support.load_script("metrics_build")
schema = support.load_script("metrics_schema")

CHILD = """
import sys, time
from pathlib import Path
from memtrunk_benchmarks import _qa_stages, _qa_store

with _qa_store.RunDir(Path(sys.argv[1])) as run:
    recorder = _qa_stages.Recorder(run, enabled=True)
    with recorder.stage("ingest"):
        Path(sys.argv[2]).write_text("ready")
        time.sleep(300)
"""


def start_child(run_dir: Path, ready: Path) -> subprocess.Popen[bytes]:
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(run_dir), str(ready)], stdin=subprocess.DEVNULL
    )
    deadline = time.monotonic() + 120
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ready.exists(), "the child did not start its stage"
    return child


def stages_of(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "stages.json").read_text("utf-8"))["stages"]


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGKILL])
def test_a_killed_stage_stays_open_and_the_bundle_gives_null(tmp_path: Path, stop: int) -> None:
    run_dir = tmp_path / "killed"
    child = start_child(run_dir, tmp_path / "ready")
    child.send_signal(stop)
    child.wait(timeout=120)
    [entry] = stages_of(run_dir)["ingest"]["runs"]
    assert entry["completed"] is False and entry["startUtc"] and "endUtc" not in entry
    dataset = support.mini_dataset(tmp_path / "locomo10.json")
    source = support.instrument_run(support.synthetic_run(tmp_path / "run", dataset), mode="llm")
    (source / "stages.json").write_text(
        (run_dir / "stages.json").read_text("utf-8"), encoding="utf-8"
    )
    rows = [
        {"id": json.loads(line)["id"], "category": "multi-hop", "split": support.load_script("bench_profile").locomo_split(json.loads(line)["id"]), "correct": True}
        for line in (source / "judge.jsonl").read_text("utf-8").splitlines()
    ]  # fmt: skip
    metrics = build.build_metrics(
        source, rows, run_id="20261123-abc1234-d2v3-llm", benchmark="locomo", mode="llm",
        preset="d2v3-llm", env={}, prices={"reader": [1.0, 5.0], "judge": [1.0, 5.0]}, abstention_reason="x",
    )  # fmt: skip
    assert schema.metrics_problems(metrics) == []
    assert metrics["calls"]["writePathLlmCalls"]["value"] is None
    stage = metrics["cost"]["stages"]["ingestSummarizer"]
    for node in (
        stage["promptTokens"],
        stage["completionTokens"],
        stage["usd"],
        metrics["cost"]["totalUsd"],
    ):
        assert node["value"] is None and "did not complete" in node["nullReason"]


def run_stage(run_dir: Path, name: str, *, fail: bool = False) -> None:
    with _qa_store.RunDir(run_dir) as run:
        recorder = _qa_stages.Recorder(run, enabled=True)
        try:
            with recorder.stage(name):
                if fail:
                    raise RuntimeError("stop")
        except RuntimeError:
            pass


def test_a_finished_stage_has_one_closed_entry(tmp_path: Path) -> None:
    run_stage(tmp_path, "ingest")
    [entry] = stages_of(tmp_path)["ingest"]["runs"]
    assert entry["completed"] is True and entry["endUtc"] and entry["peakRssBytes"]
    assert stages_of(tmp_path)["ingest"]["wallSeconds"] == entry["wallSeconds"]


def test_a_failed_stage_is_closed_as_not_completed(tmp_path: Path) -> None:
    run_stage(tmp_path, "ingest", fail=True)
    [entry] = stages_of(tmp_path)["ingest"]["runs"]
    assert entry["completed"] is False and entry["endUtc"]


def test_a_resume_keeps_the_interrupted_run_and_adds_its_own(tmp_path: Path) -> None:
    child = start_child(tmp_path / "r", tmp_path / "ready")
    child.send_signal(signal.SIGKILL)
    child.wait(timeout=120)
    run_stage(tmp_path / "r", "ingest")
    first, second = stages_of(tmp_path / "r")["ingest"]["runs"]
    assert first["completed"] is False and second["completed"] is True
    reason = build.write_path_reason(
        {"write_path": {"mode": "llm", "summarizerCalls": 0}},
        [],
        {"stages": stages_of(tmp_path / "r")},
    )
    assert reason and "did not complete" in reason


def test_a_recorder_that_cannot_write_keeps_the_run_going(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _qa_store.RunDir(tmp_path) as run:

        def refuse(*_: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(run, "write_json", refuse)
        recorder = _qa_stages.Recorder(run, enabled=True)
        with recorder.stage("ingest"):
            pass


def append_open_ingest_entry(run_dir: Path) -> None:
    data = json.loads((run_dir / "stages.json").read_text("utf-8"))
    open_entry = {"startUtc": "2026-11-23T10:00:00.000Z", "wallSeconds": 0.0, "completed": False}
    data["stages"]["ingest"]["runs"].append(open_entry)
    (run_dir / "stages.json").write_text(json.dumps(data), encoding="utf-8")


def bundle_of(run_dir: Path, mode: str) -> dict[str, Any]:
    rows = [
        {"id": json.loads(line)["id"], "category": "multi-hop", "split": support.load_script("bench_profile").locomo_split(json.loads(line)["id"]), "correct": True}
        for line in (run_dir / "judge.jsonl").read_text("utf-8").splitlines()
    ]  # fmt: skip
    return build.build_metrics(
        run_dir, rows, run_id=f"20261123-abc1234-d2v3-{mode}", benchmark="locomo", mode=mode,
        preset=f"d2v3-{mode}", env={}, prices={"reader": [1.0, 5.0], "judge": [1.0, 5.0]}, abstention_reason="x",
    )  # fmt: skip


def test_a_stopped_raw_run_keeps_its_zero_calls(tmp_path: Path) -> None:
    dataset = support.mini_dataset(tmp_path / "locomo10.json")
    raw = support.instrument_run(support.synthetic_run(tmp_path / "raw", dataset), mode="raw")
    append_open_ingest_entry(raw)
    metrics = bundle_of(raw, "raw")
    assert schema.metrics_problems(metrics) == []
    assert metrics["calls"]["writePathLlmCalls"]["value"] == 0
    assert metrics["cost"]["stages"]["ingestSummarizer"]["usd"]["value"] == 0.0
    assert metrics["cost"]["totalUsd"]["value"] is not None


def test_a_raw_run_still_needs_the_manifest_and_the_file_to_agree(tmp_path: Path) -> None:
    dataset = support.mini_dataset(tmp_path / "locomo10.json")
    raw = support.instrument_run(support.synthetic_run(tmp_path / "raw", dataset), mode="raw")
    append_open_ingest_entry(raw)
    manifest = json.loads((raw / "manifest.json").read_text("utf-8"))
    manifest["write_path"]["summarizerCalls"] = 2
    (raw / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert bundle_of(raw, "raw")["calls"]["writePathLlmCalls"]["value"] is None


def test_a_stopped_llm_run_still_gives_null(tmp_path: Path) -> None:
    dataset = support.mini_dataset(tmp_path / "locomo10.json")
    full = support.instrument_run(support.synthetic_run(tmp_path / "full", dataset), mode="llm")
    append_open_ingest_entry(full)
    metrics = bundle_of(full, "llm")
    assert metrics["calls"]["writePathLlmCalls"]["value"] is None
    assert "did not complete" in metrics["calls"]["writePathLlmCalls"]["nullReason"]
